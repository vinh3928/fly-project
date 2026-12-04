"""Father teleop → distill → auto-promote demo skills."""

from __future__ import annotations

import numpy as np
import pytest

from flybrain.debug.skill_promote_channel import (
    DEMO_GOAL_DIM,
    KIND_DEMO_START,
    KIND_DEMO_STOP,
    PROTOCOL_VERSION,
    SkillPromoteChannel,
    pack_demo_ack_message,
    pack_demo_start_message,
    pack_demo_stop_message,
    parse_demo_stop_message,
)
from flybrain.env import FakeFlyConfig, FakeFlyEnv
from flybrain.memory.place_graph import PlaceGraphConfig
from flybrain.memory.skill_cortex import (
    SkillBabbleConfig,
    SkillCortexConfig,
    SkillDemoConfig,
    SkillStep,
)
from flybrain.motor.skill_demo import (
    build_demo_skill,
    distill_trajectory_to_steps,
    goal_has_locomotion,
    goals_from_flat_samples,
    trim_leading_idle_steps,
)
from flybrain.motor.skill_executor import SkillExecutor
from flybrain.pipeline.live_mind import LiveMindConfig, LiveMindPipeline
from flybrain.thinking.father_advocate import FatherAdvocateConfig
from flybrain.thinking.stimulus_interrupt import StimulusInterruptConfig
from flybrain.thinking.two_layer_future import score_candidate
from flybrain.world_model.outcomes import LifeExperience


def test_distill_merges_plateaus() -> None:
    goals = [
        np.asarray([0.8, 0.0, 0.5, 0.8, 0.0], dtype=np.float32),
        np.asarray([0.81, 0.01, 0.5, 0.8, 0.0], dtype=np.float32),
        np.asarray([0.79, -0.01, 0.5, 0.8, 0.0], dtype=np.float32),
        np.asarray([0.0, 0.9, 0.5, 0.8, 0.0], dtype=np.float32),
        np.asarray([0.01, 0.88, 0.5, 0.8, 0.0], dtype=np.float32),
        np.asarray([0.0, 0.91, 0.5, 0.8, 0.0], dtype=np.float32),
    ]
    steps = distill_trajectory_to_steps(
        goals, merge_eps=0.12, min_hold_steps=2, min_samples=4, max_steps=24
    )
    assert len(steps) == 2
    assert steps[0].duration_steps >= 2
    assert float(steps[0].goal[0]) > 0.5
    assert float(steps[1].goal[1]) > 0.5


def test_distill_rejects_short_trajectory() -> None:
    with pytest.raises(ValueError, match="too short"):
        distill_trajectory_to_steps(
            [np.zeros(5, dtype=np.float32)],
            min_samples=4,
        )


def test_distill_trims_leading_standstill() -> None:
    """Record pressed before moving must not freeze Neo4j replay on idle."""
    goals = [
        [0.0, 0.0, 0.55, 0.45, 0.0, 0.0],
        [0.0, 0.0, 0.55, 0.45, 0.0, 0.0],
        [0.0, 0.0, 0.55, 0.45, 0.0, 0.0],
        [0.0, 0.0, 0.55, 0.45, 0.0, 0.0],
        [0.2, 0.0, 0.55, 0.7, 0.0, 1.0],
        [0.1, 0.0, 0.55, 0.5, 0.0, 0.0],
    ]
    steps = distill_trajectory_to_steps(goals, min_samples=4, min_hold_steps=1)
    assert goal_has_locomotion(steps[0].goal)
    assert float(np.asarray(steps[0].goal).reshape(-1)[5]) >= 0.5


def test_trim_leading_idle_keeps_last_if_all_idle() -> None:
    idle = SkillStep(goal=[0.0, 0.0, 0.5, 0.5, 0.0, 0.0], duration_steps=5)
    trimmed = trim_leading_idle_steps([idle, idle])
    assert len(trimmed) == 1
    assert not goal_has_locomotion(trimmed[0].goal)


def test_build_demo_skill_tags_and_source() -> None:
    steps = distill_trajectory_to_steps(
        [
            [0.5, 0.0, 0.5, 0.7, 0.0],
            [0.5, 0.0, 0.5, 0.7, 0.0],
            [0.0, 0.6, 0.5, 0.7, 0.0],
            [0.0, 0.6, 0.5, 0.7, 0.0],
        ],
        min_samples=4,
    )
    prog = build_demo_skill(fly_id="fly_demo", steps=steps)
    assert prog.source == "demo"
    assert prog.name.startswith("demo_move_")
    assert "demo" in prog.tags and "teleop" in prog.tags
    assert prog.status == "candidate"


def test_demo_stop_pack_unpack_roundtrip() -> None:
    # Two samples × 6 (includes jump).
    samples = [
        0.5,
        0.1,
        0.5,
        0.8,
        0.0,
        0.0,
        0.0,
        -0.4,
        0.5,
        0.7,
        1.0,
        1.0,
    ]
    raw = pack_demo_stop_message(request_id=9, samples=samples)
    parsed = parse_demo_stop_message(raw)
    assert parsed["version"] == PROTOCOL_VERSION
    assert parsed["kind"] == KIND_DEMO_STOP
    assert parsed["request_id"] == 9
    assert parsed["n_samples"] == 2
    assert len(parsed["samples"]) == 12
    assert abs(parsed["samples"][0] - 0.5) < 1e-5
    assert abs(parsed["samples"][11] - 1.0) < 1e-5

    start = pack_demo_start_message(request_id=9)
    import struct

    version, kind, request_id = struct.unpack_from("<iii", start, 0)
    assert version == PROTOCOL_VERSION
    assert kind == KIND_DEMO_START
    assert request_id == 9

    ack = pack_demo_ack_message(request_id=9, ok=True, name="demo_move_ab12")
    assert b"demo_move_ab12" in ack


def test_goals_from_flat_samples_dim() -> None:
    flat = [0.2, 0.0, 0.5, 0.6, 0.0, 0.0] * 3
    goals = goals_from_flat_samples(flat)
    assert len(goals) == 3
    assert goals[0].shape == (DEMO_GOAL_DIM,)


def test_distill_preserves_jump_pulse() -> None:
    goals = [
        [0.0, 0.0, 0.25, 0.4, 0.0, 0.0],
        [0.0, 0.0, 0.22, 0.4, 0.0, 0.0],
        [0.2, 0.0, 0.55, 0.7, 0.0, 1.0],
        [0.1, 0.0, 0.55, 0.5, 0.0, 0.0],
        [0.0, 0.0, 0.55, 0.4, 0.0, 0.0],
    ]
    steps = distill_trajectory_to_steps(goals, merge_eps=0.12, min_samples=4, min_hold_steps=1)
    assert any(float(s.goal[5]) >= 0.5 for s in steps)
    prog = build_demo_skill(fly_id="fly_jump", steps=steps)
    assert "jump" in prog.tags


def test_pipeline_demo_auto_promotes_and_plays() -> None:
    ch = SkillPromoteChannel()

    class _Env(FakeFlyEnv):
        @property
        def skill_promote_channel(self):
            return ch

    cfg = LiveMindConfig(
        backend="in_memory",
        llm_mock=True,
        console_log=False,
        async_mind=False,
        mind_interval=4,
        enable_motor_layer=True,
        fly_id="fly_demo_pipe",
        stimulus_interrupt=StimulusInterruptConfig(enabled=False),
        father_advocate=FatherAdvocateConfig(enabled=False),
        place_graph=PlaceGraphConfig(enabled=False, backend="in_memory"),
        skill_cortex=SkillCortexConfig(
            enabled=True,
            backend="in_memory",
            promote_min_score=0.3,
            babble={"enabled": False},
            demo=SkillDemoConfig(
                enabled=True,
                auto_promote=True,
                playback_once=True,
                min_samples=4,
                merge_eps=0.12,
            ),
        ),
    )
    pipe = LiveMindPipeline(_Env(FakeFlyConfig(seed=2)), config=cfg)
    try:
        # Plateau forward then turn so distill yields non-zero goals (6-d).
        samples: list[float] = []
        for _ in range(6):
            samples.extend([0.7, 0.0, 0.55, 0.85, 0.0, 0.0])
        for _ in range(6):
            samples.extend([0.1, 0.8, 0.55, 0.85, 0.0, 0.0])

        ch.inject_demo_start_for_tests(request_id=11)
        assert ch.demo_recording is True
        obs = pipe.env.reset()
        action, info = pipe.process_observation(obs)
        assert info.get("skill_demo_recording") is True
        assert float(action[0]) == 0.0

        ch.inject_demo_stop_for_tests(request_id=11, samples=samples)
        pipe._poll_skill_demo()

        promoted = pipe.skill_cortex.list_skills(fly_id="fly_demo_pipe", status="promoted")
        assert len(promoted) >= 1
        demo = promoted[0]
        assert demo.name.startswith("demo_move_")
        assert "demo" in demo.tags
        assert "auto" in demo.tags
        by_name = pipe.skill_cortex.get_by_name(
            demo.name, fly_id="fly_demo_pipe", status="promoted"
        )
        assert by_name is not None

        # playback_once should have started the pipeline executor.
        assert pipe.skill_executor.active
        frame = pipe.skill_executor.tick()
        assert frame.active
        assert float(np.max(np.abs(frame.goal))) > 0.05

        # Standalone executor also plays non-zero goals from the stored program.
        ex = SkillExecutor()
        ex.start(by_name)
        solo = ex.tick()
        assert solo.active
        assert float(np.max(np.abs(solo.goal))) > 0.05
    finally:
        pipe.close()


def test_l1_goal_prefers_jump_step() -> None:
    steps = [
        SkillStep(goal=[0.0, 0.0, 0.25, 0.4, 0.0, 0.0], duration_steps=2),
        SkillStep(goal=[0.2, 0.0, 0.55, 0.7, 0.0, 1.0], duration_steps=2),
    ]
    prog = build_demo_skill(fly_id="fly_j", steps=steps)
    g = prog.l1_goal()
    assert float(g[5]) >= 0.5
    assert prog.name.startswith("demo_fly_")
    assert "flight" in prog.tags and "jump" in prog.tags


def test_flight_lesson_keeps_hover_plateau() -> None:
    goals = [
        [0.0, 0.0, 0.55, 0.45, 0.0, 0.0],
        [0.0, 0.0, 0.55, 0.45, 0.0, 0.0],
        [0.0, 0.0, 0.7, 0.5, 0.0, 1.0],
        [0.0, 0.0, 0.65, 0.9, 0.0, 0.0],
        [0.0, 0.0, 0.65, 0.9, 0.0, 0.0],
        [0.0, 0.0, 0.65, 0.9, 0.0, 0.0],
    ]
    steps = distill_trajectory_to_steps(goals, min_samples=4, min_hold_steps=1)
    assert any(goal_has_locomotion(s.goal) for s in steps)
    # Hover (high frequency, no forward) must survive idle trim.
    assert any(float(np.asarray(s.goal).reshape(-1)[3]) >= 0.7 for s in steps)
    prog = build_demo_skill(fly_id="fly_f", steps=steps)
    assert prog.name.startswith("demo_fly_")
    assert "flight" in prog.tags


def test_score_candidate_boosts_demo_jump() -> None:
    from flybrain.phase9 import MOTOR_GOAL_DIM

    exp = LifeExperience()
    weights = exp.priority_weights(survival_risk=0.1)
    jump = np.zeros(MOTOR_GOAL_DIM, dtype=np.float32)
    jump[2], jump[3], jump[5] = 0.5, 0.5, 1.0
    signals = {"visual_novelty": 0.4, "curiosity_drive": 0.2}
    affect = {"survival_risk": 0.1, "novelty": 0.4, "exploration": 0.4}
    walk = score_candidate(
        name="forward",
        action=np.asarray([0.8, 0.0, 0.5, 0.7, 0.0, 0.0], dtype=np.float32),
        signals=signals,
        affect=affect,
        weights=weights,
    )
    demo = score_candidate(
        name="demo_move_ab12",
        action=jump,
        signals=signals,
        affect=affect,
        weights=weights,
    )
    assert demo.value > walk.value


def test_babble_replays_promoted_neo4j_jump() -> None:
    ch = SkillPromoteChannel()

    class _Env(FakeFlyEnv):
        @property
        def skill_promote_channel(self):
            return ch

    cfg = LiveMindConfig(
        backend="in_memory",
        llm_mock=True,
        console_log=False,
        async_mind=False,
        mind_interval=4,
        enable_motor_layer=True,
        fly_id="fly_replay",
        stimulus_interrupt=StimulusInterruptConfig(enabled=False),
        father_advocate=FatherAdvocateConfig(enabled=False),
        place_graph=PlaceGraphConfig(enabled=False, backend="in_memory"),
        skill_cortex=SkillCortexConfig(
            enabled=True,
            backend="in_memory",
            babble=SkillBabbleConfig(
                enabled=True,
                min_novelty=0.0,
                max_survival_risk=1.0,
                max_hunger=1.0,
                cooldown_steps=0,
                replay_promoted_prob=1.0,
            ),
            demo=SkillDemoConfig(enabled=False),
        ),
    )
    pipe = LiveMindPipeline(_Env(FakeFlyConfig(seed=3)), config=cfg)
    try:
        steps = distill_trajectory_to_steps(
            [
                [0.0, 0.0, 0.25, 0.4, 0.0, 0.0],
                [0.0, 0.0, 0.22, 0.4, 0.0, 0.0],
                [0.2, 0.0, 0.55, 0.7, 0.0, 1.0],
                [0.1, 0.0, 0.55, 0.5, 0.0, 0.0],
            ],
            min_samples=4,
            min_hold_steps=1,
        )
        demo = build_demo_skill(fly_id="fly_replay", steps=steps)
        assert demo.name.startswith("demo_fly_")
        stored = pipe.skill_cortex.upsert_skill(demo)
        promoted = pipe.skill_cortex.promote_skill(
            stored.skill_id, tags=["demo", "auto", "jump", "flight"]
        )
        assert promoted is not None
        pipe._refresh_skill_candidates()
        names = [n for n, _ in pipe.thinking.extra_action_candidates]
        assert promoted.name in names
        # L1 vector should carry the jump channel.
        goal = dict(pipe.thinking.extra_action_candidates)[promoted.name]
        assert float(np.asarray(goal).reshape(-1)[5]) >= 0.5

        pipe._last_babble_step = -10_000
        ok = pipe._maybe_babble_skill(
            {"novelty": 0.9, "visual_novelty": 0.5},
            {"survival_risk": 0.1, "hunger": 0.1, "novelty": 0.5},
        )
        assert ok is True
        assert pipe.skill_executor.active
        assert pipe.skill_executor.program is not None
        assert pipe.skill_executor.program.name == promoted.name
        assert pipe.skill_executor.program.status == "promoted"
        assert "flight" in (pipe.skill_executor.program.tags or [])
    finally:
        pipe.close()


def test_babble_prefers_flight_lesson_over_walk_demo() -> None:
    ch = SkillPromoteChannel()

    class _Env(FakeFlyEnv):
        @property
        def skill_promote_channel(self):
            return ch

    cfg = LiveMindConfig(
        backend="in_memory",
        llm_mock=True,
        console_log=False,
        async_mind=False,
        mind_interval=4,
        enable_motor_layer=True,
        fly_id="fly_prefer_fly",
        stimulus_interrupt=StimulusInterruptConfig(enabled=False),
        father_advocate=FatherAdvocateConfig(enabled=False),
        place_graph=PlaceGraphConfig(enabled=False, backend="in_memory"),
        skill_cortex=SkillCortexConfig(
            enabled=True,
            backend="in_memory",
            babble=SkillBabbleConfig(
                enabled=True,
                min_novelty=0.0,
                max_survival_risk=1.0,
                max_hunger=1.0,
                cooldown_steps=0,
                replay_promoted_prob=1.0,
            ),
            demo=SkillDemoConfig(enabled=False),
        ),
    )
    pipe = LiveMindPipeline(_Env(FakeFlyConfig(seed=4)), config=cfg)
    try:
        walk = build_demo_skill(
            fly_id="fly_prefer_fly",
            steps=[
                SkillStep(goal=[0.8, 0.0, 0.5, 0.8, 0.0, 0.0], duration_steps=4),
                SkillStep(goal=[0.6, 0.2, 0.5, 0.8, 0.0, 0.0], duration_steps=4),
            ],
        )
        fly = build_demo_skill(
            fly_id="fly_prefer_fly",
            steps=[
                SkillStep(goal=[0.0, 0.0, 0.7, 0.5, 0.0, 1.0], duration_steps=2),
                SkillStep(goal=[0.0, 0.0, 0.65, 0.9, 0.0, 0.0], duration_steps=6),
            ],
        )
        assert fly.name.startswith("demo_fly_")
        for prog in (walk, fly):
            stored = pipe.skill_cortex.upsert_skill(prog)
            pipe.skill_cortex.promote_skill(stored.skill_id, tags=list(stored.tags) + ["auto"])

        picked = pipe._pick_promoted_library_skill(np.random.default_rng(0))
        assert picked is not None
        assert picked.name.startswith("demo_fly_") or "flight" in (picked.tags or [])
    finally:
        pipe.close()
