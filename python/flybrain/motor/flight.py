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
FLIGHT_LIFT_ACCEL = 7.0
FLIGHT_CLIMB_ACCEL = 2.0
LAND_LIFT_THRESHOLD = 0.55
FLIGHT_FREQ_ACTIVE = 0.7
MAX_ALTITUDE_ABOVE_STAND = 0.06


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
    g[2:] = np.clip(g[2:], 0.0, 1.0)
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
        st.vertical_vel += JUMP_SPEED * jump
        st.jump_cooldown = 0.2

    speed_mul = AIR_SPEED_MUL if st.airborne else 1.0
    forward_scale = forward * speed_mul
    yaw_scale = turn

    if st.airborne:
        lift = frequency
        climb = (height - 0.5) * 2.0
        accel = (
            lift * FLIGHT_LIFT_ACCEL - JUMP_GRAVITY + climb * FLIGHT_CLIMB_ACCEL * max(lift, 0.15)
        )
        st.vertical_vel += accel * float(dt)
        max_up = JUMP_SPEED * 3.0
        st.vertical_vel = float(np.clip(st.vertical_vel, -JUMP_GRAVITY, max_up))
        st.altitude += st.vertical_vel * float(dt)
        ceiling = stand_altitude + MAX_ALTITUDE_ABOVE_STAND
        if st.altitude > ceiling:
            st.altitude = ceiling
            if st.vertical_vel > 0.0:
                st.vertical_vel = 0.0

        if st.altitude <= stand_altitude:
            weak = lift < LAND_LIFT_THRESHOLD and height <= 0.55
            if weak or (st.vertical_vel <= 0.0 and lift < 0.35):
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
