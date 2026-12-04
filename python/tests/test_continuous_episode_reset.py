"""--continuous should survive Unity/env episode ends by resetting."""

from __future__ import annotations

from flybrain.env import FakeFlyConfig, FakeFlyEnv
from flybrain.memory.place_graph import PlaceGraphConfig
from flybrain.pipeline.live_mind import LiveMindConfig, LiveMindPipeline


def test_continuous_resets_past_env_truncation() -> None:
    # Truncate every 5 env steps; continuous should keep going past that.
    env = FakeFlyEnv(FakeFlyConfig(seed=0, max_steps=5))
    cfg = LiveMindConfig(
        backend="in_memory",
        llm_mock=True,
        max_steps=50,
        mind_interval=50,
        console_log=False,
        seed=0,
        enable_motor_layer=False,
        async_mind=False,
        place_graph=PlaceGraphConfig(enabled=False, backend="in_memory"),
    )
    pipe = LiveMindPipeline(env, config=cfg)
    try:
        result = pipe.run(continuous=True, max_steps=18)
    finally:
        pipe.close()

    assert result["steps"] == 18
    # Truncation would have stopped at 5 without continuous reset.
    assert result["terminated"] is False
    assert result["truncated"] is False
    # At least one env episode rolled over (5-step FakeFlyEnv truncate).
    assert pipe.experience.episodes >= 2


def test_non_continuous_still_stops_on_truncate() -> None:
    env = FakeFlyEnv(FakeFlyConfig(seed=1, max_steps=5))
    cfg = LiveMindConfig(
        backend="in_memory",
        llm_mock=True,
        max_steps=50,
        mind_interval=50,
        console_log=False,
        seed=1,
        enable_motor_layer=False,
        async_mind=False,
        place_graph=PlaceGraphConfig(enabled=False, backend="in_memory"),
    )
    pipe = LiveMindPipeline(env, config=cfg)
    try:
        result = pipe.run(continuous=False, max_steps=50)
    finally:
        pipe.close()

    assert result["steps"] == 5
    assert result["truncated"] is True
