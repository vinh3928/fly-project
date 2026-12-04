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
