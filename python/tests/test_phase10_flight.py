"""Phase 10 simplified flight: fake env dynamics + shared flight helper."""

from __future__ import annotations

import numpy as np

from flybrain.env_locomotion import FakeLocomotionConfig, FakeLocomotionEnv
from flybrain.motor.flight import (
    FLIGHT_FREQ_ACTIVE,
    FlightState,
    goal_suggests_flight,
    integrate_flight_step,
)


def test_integrate_takeoff_hover_land() -> None:
    from flybrain.motor.flight import JUMP_IMPULSE_HEIGHT

    st = FlightState()
    # Ballistic takeoff only (no flap) — ~1 cm peak, then falls.
    takeoff = np.asarray([0.0, 0.0, 0.5, 0.2, 0.0, 1.0], dtype=np.float32)
    st, _, _ = integrate_flight_step(st, goal=takeoff, dt=0.02)
    assert st.airborne
    assert st.altitude > 0.0
    assert st.altitude <= JUMP_IMPULSE_HEIGHT * 1.5

    # Flap to sustain / climb after the hop.
    hover = np.asarray([0.0, 0.0, 0.65, 0.9, 0.0, 0.0], dtype=np.float32)
    for _ in range(40):
        st, _, _ = integrate_flight_step(st, goal=hover, dt=0.05)
    assert st.airborne
    assert st.altitude > 0.01

    land = np.asarray([0.0, 0.0, 0.4, 0.2, 0.0, 0.0], dtype=np.float32)
    for _ in range(40):
        st, _, _ = integrate_flight_step(st, goal=land, dt=1.0)
        if not st.airborne:
            break
    assert not st.airborne
    assert st.altitude == 0.0


def test_airborne_thrust_scale() -> None:
    st = FlightState(airborne=True, altitude=0.05, vertical_vel=0.0)
    goal = np.asarray([1.0, 0.0, 0.65, 0.9, 0.0, 0.0], dtype=np.float32)
    st2, fwd, _ = integrate_flight_step(st, goal=goal, dt=1.0)
    assert st2.airborne
    assert fwd > 1.0  # air-speed multiplier


def test_hover_stabilizes_without_bounce() -> None:
    """Shift hold should settle on-plane with near-zero vertical velocity."""
    st = FlightState()
    takeoff = np.asarray([0.0, 0.0, 0.55, 0.9, 0.0, 1.0], dtype=np.float32)
    st, _, _ = integrate_flight_step(st, goal=takeoff, dt=0.02)
    # Impulse like repeated J, then hold flap.
    for _ in range(2):
        boost = np.asarray([0.0, 0.0, 0.75, 0.9, 0.0, 1.0], dtype=np.float32)
        st, _, _ = integrate_flight_step(st, goal=boost, dt=0.02)
    hold = np.asarray([0.0, 0.0, 0.75, 0.9, 0.0, 0.0], dtype=np.float32)
    for _ in range(80):
        st, _, _ = integrate_flight_step(st, goal=hold, dt=0.02)
    assert st.airborne
    assert abs(st.vertical_vel) < 0.05
    samples = []
    for _ in range(40):
        st, _, _ = integrate_flight_step(st, goal=hold, dt=0.02)
        samples.append(st.altitude)
    assert max(samples) - min(samples) < 0.01, "hover should stay level, not bounce"


def test_airborne_flap_jump_raises_altitude_plane() -> None:
    """Shift+J teach path: raise height channel and pulse jump while flapping."""
    st = FlightState()
    takeoff = np.asarray([0.0, 0.0, 0.55, 0.9, 0.0, 1.0], dtype=np.float32)
    st, _, _ = integrate_flight_step(st, goal=takeoff, dt=0.02)
    assert st.airborne

    hover = np.asarray([0.0, 0.0, 0.55, 0.9, 0.0, 0.0], dtype=np.float32)
    for _ in range(60):
        st, _, _ = integrate_flight_step(st, goal=hover, dt=0.02)
    mid = st.altitude
    assert mid < 0.08, "default Shift hover must settle on a low plane, not the ceiling"

    for pulse in range(3):
        height = min(1.0, 0.55 + 0.2 * (pulse + 1))
        boost = np.asarray([0.0, 0.0, height, 0.9, 0.0, 1.0], dtype=np.float32)
        st, _, _ = integrate_flight_step(st, goal=boost, dt=0.02)
        hold = np.asarray([0.0, 0.0, height, 0.9, 0.0, 0.0], dtype=np.float32)
        for _ in range(25):
            st, _, _ = integrate_flight_step(st, goal=hold, dt=0.02)

    assert st.airborne
    assert st.altitude > mid + 0.05
    assert st.altitude > 0.08

    # No hard ceiling: height > 1.0 keeps raising the flight plane.
    hold_high = np.asarray([0.0, 0.0, 2.5, 0.9, 0.0, 0.0], dtype=np.float32)
    for _ in range(40):
        st, _, _ = integrate_flight_step(st, goal=hold_high, dt=0.02)
    assert st.altitude > 0.25


def test_zero_lift_falls_even_with_high_height_command() -> None:
    """Idle wings must not phantom-climb from the height channel alone."""
    st = FlightState(airborne=True, altitude=0.12, vertical_vel=0.0)
    goal = np.asarray([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    st2, _, _ = integrate_flight_step(st, goal=goal, dt=0.05)
    assert st2.vertical_vel < 0.0
    assert st2.altitude < st.altitude


def test_jump_with_walk_flap_does_not_keep_climbing() -> None:
    """After J, walk height (0.5) + high flap must not plane-seek upward every tick."""
    from flybrain.motor.flight import JUMP_IMPULSE_HEIGHT

    st = FlightState()
    takeoff = np.asarray([0.8, 0.0, 0.5, 0.85, 0.0, 1.0], dtype=np.float32)
    st, _, _ = integrate_flight_step(st, goal=takeoff, dt=0.02)
    assert st.airborne
    walk = np.asarray([0.8, 0.0, 0.5, 0.85, 0.0, 0.0], dtype=np.float32)
    peak = st.altitude
    for _ in range(90):
        st, _, _ = integrate_flight_step(st, goal=walk, dt=0.02)
        peak = max(peak, st.altitude)
        if not st.airborne:
            break
    assert peak <= JUMP_IMPULSE_HEIGHT * 3.0
    assert not st.airborne


def test_low_height_plane_seek_descends() -> None:
    """Route descend uses height+frequency only (no dive): plane-seek to low plane."""
    st = FlightState(airborne=True, altitude=2.0, vertical_vel=0.0)
    goal = np.asarray([0.4, 0.0, 0.25, 0.6, 0.0, 0.0], dtype=np.float32)
    for _ in range(40):
        st, _, _ = integrate_flight_step(st, goal=goal, dt=0.02)
    assert st.altitude < 1.5


def test_goal_suggests_flight() -> None:
    assert goal_suggests_flight([0, 0, 0.5, 0.5, 0, 1.0])
    assert goal_suggests_flight([0, 0, 0.55, FLIGHT_FREQ_ACTIVE, 0, 0])
    assert not goal_suggests_flight([0, 0, 0.55, 0.45, 0, 0])


def test_fake_locomotion_flight_info() -> None:
    env = FakeLocomotionEnv(FakeLocomotionConfig(seed=0, max_steps=80))
    env.reset(seed=0)
    takeoff = np.asarray([0.0, 0.0, 0.7, 0.9, 0.0, 1.0], dtype=np.float32)
    _, _, _, _, info = env.step(takeoff)
    assert info["airborne"] is True
    assert float(info["altitude"]) > 0.0

    hover = np.asarray([0.8, 0.0, 0.65, 0.9, 0.0, 0.0], dtype=np.float32)
    start = env.agent_position().copy()
    for _ in range(10):
        _, _, _, _, info = env.step(hover)
    assert info["airborne"] is True
    assert float(np.linalg.norm(env.agent_position() - start)) > 0.01
