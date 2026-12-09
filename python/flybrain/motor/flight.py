"""Phase 10 simplified flight: shared airborne dynamics for fake env / tests."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from flybrain.phase9 import MOTOR_GOAL_DIM

# Mirror Unity FlyMotorController defaults (tiny-fly scale).
JUMP_IMPULSE_HEIGHT = 0.01  # meters (~1 cm) per jump press
JUMP_GRAVITY = 5.5
JUMP_TRIGGER = 0.5
JUMP_SPEED = float(np.sqrt(max(1e-6, 2.0 * JUMP_GRAVITY * JUMP_IMPULSE_HEIGHT)))
AIR_SPEED_MUL = 1.35
FLIGHT_LIFT_ACCEL = 6.0
FLIGHT_CLIMB_ACCEL = 3.0
LAND_LIFT_THRESHOLD = 0.55
FLIGHT_FREQ_ACTIVE = 0.7
# Meters of altitude per +0.5 on the height channel (no hard ceiling).
MAX_ALTITUDE_ABOVE_STAND = 0.18
AIRBORNE_FLAP_JUMP_BOOST_HEIGHT = 0.05
FLIGHT_PLANE_SEEK = 18.0
FLIGHT_PLANE_DAMP = 12.0
# Height may exceed 1.0 while teaching unbounded climb planes.
MAX_HEIGHT_COMMAND = 50.0


@dataclass
class FlightState:
    altitude: float = 0.0
    vertical_vel: float = 0.0
    airborne: bool = False
    jump_cooldown: float = 0.0


def clip_motor_goal(goal: np.ndarray | list[float]) -> np.ndarray:
    g = np.zeros(MOTOR_GOAL_DIM, dtype=np.float32)
    raw = np.asarray(goal, dtype=np.float32).reshape(-1)
    n = min(MOTOR_GOAL_DIM, raw.size)
    g[:n] = raw[:n]
    g[0] = float(np.clip(g[0], -1.0, 1.0))
    g[1] = float(np.clip(g[1], -1.0, 1.0))
    if g.size > 2:
        g[2] = float(np.clip(g[2], 0.0, MAX_HEIGHT_COMMAND))
    if g.size > 3:
        g[3:] = np.clip(g[3:], 0.0, 1.0)
    return g


def integrate_flight_step(
    state: FlightState,
    *,
    goal: np.ndarray,
    stand_altitude: float = 0.0,
    planar_speed: float = 0.04,
    dt: float = 1.0,
) -> tuple[FlightState, float, float]:
    """Advance one tick of simplified flight.

    Returns ``(new_state, forward_displacement_scale, yaw_delta_scale)`` where the
    caller multiplies scales by its loco step/turn constants. Forward scale already
    includes air-speed boost while airborne.
    """
    g = clip_motor_goal(goal)
    forward = float(g[0])
    turn = float(g[1])
    height = float(g[2])
    frequency = float(g[3])
    jump = float(g[5]) if g.size > 5 else 0.0

    st = FlightState(
        altitude=float(state.altitude),
        vertical_vel=float(state.vertical_vel),
        airborne=bool(state.airborne),
        jump_cooldown=max(0.0, float(state.jump_cooldown) - float(dt)),
    )

    if not st.airborne and jump >= JUMP_TRIGGER and st.jump_cooldown <= 0.0:
        st.airborne = True
        st.vertical_vel = JUMP_SPEED * jump
        st.jump_cooldown = 0.2
    elif st.airborne and jump >= JUMP_TRIGGER and st.jump_cooldown <= 0.0:
        boost_height = JUMP_IMPULSE_HEIGHT
        if frequency >= LAND_LIFT_THRESHOLD:
            boost_height = max(JUMP_IMPULSE_HEIGHT, AIRBORNE_FLAP_JUMP_BOOST_HEIGHT)
        boost = float(np.sqrt(max(1e-6, 2.0 * JUMP_GRAVITY * boost_height))) * jump
        st.vertical_vel = max(st.vertical_vel, 0.0) + boost
        st.jump_cooldown = 0.2

    speed_mul = AIR_SPEED_MUL if st.airborne else 1.0
    forward_scale = forward * speed_mul
    yaw_scale = turn

    if st.airborne:
        lift = frequency
        # Walk/jump height (≤0.5): ballistic hop — no per-tick upward plane-seek after J.
        intentional_flight = height > 0.5 + 1e-4
        lift_thrust = lift if intentional_flight else min(lift, LAND_LIFT_THRESHOLD * 0.85)
        climb = float(np.clip((height - 0.5) * 2.0, -1.0, 1.0))
        # Climb bias scales with flap only — zero lift ⇒ gravity (no phantom ascent).
        accel = (
            lift_thrust * FLIGHT_LIFT_ACCEL
            - JUMP_GRAVITY
            + climb * FLIGHT_CLIMB_ACCEL * lift_thrust
        )
        plane_t = max(0.0, (height - 0.5) / 0.5)
        low_plane = max(JUMP_IMPULSE_HEIGHT * 2.0, 0.025)
        target_above = low_plane + plane_t * max(0.01, MAX_ALTITUDE_ABOVE_STAND)
        target_alt = stand_altitude + target_above
        err = target_alt - st.altitude
        if lift >= LAND_LIFT_THRESHOLD:
            flap = max(lift, 0.35)
            if intentional_flight or err < 0.0:
                accel += err * FLIGHT_PLANE_SEEK * flap
            accel -= st.vertical_vel * FLIGHT_PLANE_DAMP * flap
        st.vertical_vel += accel * float(dt)
        climb_intent = min(plane_t, 1.0) if intentional_flight else 0.0
        max_up = JUMP_SPEED * float(np.interp(climb_intent, [0.0, 1.0], [4.0, 14.0]))
        if intentional_flight and plane_t > 1.0:
            max_up = JUMP_SPEED * 14.0
        # Allow a faster drop when commanding a low height plane (channels 2/3 descend).
        max_down = JUMP_GRAVITY * (1.6 if height < 0.4 else 1.0)
        st.vertical_vel = float(np.clip(st.vertical_vel, -max_down, max_up))
        if (
            intentional_flight
            and lift >= LAND_LIFT_THRESHOLD
            and abs(err) < 0.008
            and abs(st.vertical_vel) < 0.12
        ):
            st.vertical_vel *= 0.35
            if abs(st.vertical_vel) < 0.02:
                st.vertical_vel = 0.0
                st.altitude = target_alt
        st.altitude += st.vertical_vel * float(dt)

        if st.altitude <= stand_altitude:
            weak = lift < LAND_LIFT_THRESHOLD and height <= 0.55
            descend_land = height < 0.4 and st.vertical_vel <= 0.15
            # Walk/jump height: always land on contact — high walk flap must not skim forever.
            hop_land = height <= 0.5 + 1e-4
            if weak or descend_land or hop_land or (st.vertical_vel <= 0.0 and lift < 0.35):
                st.altitude = stand_altitude
                st.vertical_vel = 0.0
                st.airborne = False
            else:
                st.altitude = stand_altitude + 0.002
                if st.vertical_vel < 0.0:
                    st.vertical_vel = 0.0
    else:
        st.altitude = stand_altitude
        st.vertical_vel = 0.0

    return st, float(forward_scale), float(yaw_scale)


def goal_suggests_flight(goal: np.ndarray | list[float]) -> bool:
    """True when a motor goal is a takeoff or sustained flap/hover."""
    g = clip_motor_goal(goal)
    jump = float(g[5]) if g.size > 5 else 0.0
    freq = float(g[3]) if g.size > 3 else 0.0
    # float32 goals can undershoot 0.7 by ~1e-8 after clip.
    return jump >= JUMP_TRIGGER or freq >= (FLIGHT_FREQ_ACTIVE - 1e-5)
