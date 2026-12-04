"""Motor layer package (Phase 9 architecture B)."""

from .act_state import (
    ActMode,
    MotorActController,
    MotorDirective,
    make_directive,
    mode_for_plan,
)
from .layer import (
    HeuristicMotorTracker,
    LearnedMotorTracker,
    MotorLayer,
    MotorLayerConfig,
    MotorPolicyNet,
    clip_goal,
    ensure_locomotion_floor,
    goal_from_intent,
    orient_goal,
)
from .rewards import compute_locomotion_reward
from .skill_babble import (
    PRIMITIVES,
    babble_gate,
    build_candidate_skill,
    sample_babble_program,
    sample_combo_program,
    score_babble_episode,
)
from .skill_demo import build_demo_skill, distill_trajectory_to_steps, goals_from_flat_samples
from .skill_executor import SkillExecutor, SkillPlaybackFrame

__all__ = [
    "ActMode",
    "HeuristicMotorTracker",
    "LearnedMotorTracker",
    "MotorActController",
    "MotorDirective",
    "MotorLayer",
    "MotorLayerConfig",
    "MotorPolicyNet",
    "SkillExecutor",
    "SkillPlaybackFrame",
    "PRIMITIVES",
    "babble_gate",
    "build_candidate_skill",
    "build_demo_skill",
    "clip_goal",
    "compute_locomotion_reward",
    "distill_trajectory_to_steps",
    "ensure_locomotion_floor",
    "goal_from_intent",
    "goals_from_flat_samples",
    "make_directive",
    "mode_for_plan",
    "orient_goal",
    "sample_babble_program",
    "sample_combo_program",
    "score_babble_episode",
]
