"""One-shot skill from Father teleop: distill a trajectory into SkillSteps."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import uuid4

import numpy as np

from flybrain.memory.skill_cortex import SkillContext, SkillProgram, SkillStep
from flybrain.motor.flight import FLIGHT_FREQ_ACTIVE
from flybrain.motor.layer import clip_goal
from flybrain.phase9 import MOTOR_GOAL_DIM

# Forward / turn / jump below this look like a standstill hold (teleop lead-in).
_IDLE_LOCO_EPS = 0.08


def goal_has_locomotion(goal: np.ndarray | Sequence[float], *, eps: float = _IDLE_LOCO_EPS) -> bool:
    """True when the goal drives walk/turn/jump/flight flap (not a pure standstill)."""
    g = np.asarray(goal, dtype=np.float32).reshape(-1)
    fwd = abs(float(g[0])) if g.size > 0 else 0.0
    turn = abs(float(g[1])) if g.size > 1 else 0.0
    freq = float(g[3]) if g.size > 3 else 0.0
    jump = float(g[5]) if g.size > 5 else 0.0
    return (
        fwd > float(eps)
        or turn > float(eps)
        or jump >= 0.5
        or freq >= float(FLIGHT_FREQ_ACTIVE) - 1e-5
    )


def trajectory_has_jump(goals: Sequence[np.ndarray | Sequence[float]] | list[SkillStep]) -> bool:
    for raw in goals:
        g = np.asarray(raw.goal if isinstance(raw, SkillStep) else raw, dtype=np.float32).reshape(
            -1
        )
        if g.size > 5 and float(g[5]) >= 0.5:
            return True
    return False


def trajectory_has_flight(goals: Sequence[np.ndarray | Sequence[float]] | list[SkillStep]) -> bool:
    """Takeoff (jump) and/or sustained flap in a jump trajectory → flying lesson."""
    samples: list[np.ndarray] = []
    for raw in goals:
        g = np.asarray(raw.goal if isinstance(raw, SkillStep) else raw, dtype=np.float32).reshape(
            -1
        )
        samples.append(g)
    if not samples:
        return False
    has_jump = any((float(g[5]) if g.size > 5 else 0.0) >= 0.5 for g in samples)
    has_flap = any(
        (float(g[3]) if g.size > 3 else 0.0) >= float(FLIGHT_FREQ_ACTIVE) - 1e-5 for g in samples
    )
    # Jump takeoff alone is a flight lesson; flap+jump is sustained flight.
    return bool(has_jump or (has_flap and has_jump))


def trim_leading_idle_steps(
    steps: list[SkillStep], *, eps: float = _IDLE_LOCO_EPS
) -> list[SkillStep]:
    """Drop leading standstill plateaus so playback does not freeze on teleop lead-in."""
    if not steps:
        return []
    idx = 0
    last = len(steps) - 1
    while idx < last and not goal_has_locomotion(steps[idx].goal, eps=eps):
        idx += 1
    return list(steps[idx:])


def distill_trajectory_to_steps(
    goals: Sequence[np.ndarray | Sequence[float]],
    *,
    merge_eps: float = 0.12,
    max_steps: int = 24,
    min_hold_steps: int = 2,
    min_samples: int = 4,
) -> list[SkillStep]:
    """Merge consecutive similar goals into timed SkillSteps.

    Raises ``ValueError`` when the trajectory is empty/too short after clipping.
    Leading standstill plateaus (Record pressed before moving) are trimmed so
    Neo4j replay does not hold the body still before the real motion. Hover /
    flap plateaus (high frequency) are kept.
    """
    samples: list[np.ndarray] = []
    for raw in goals:
        g = clip_goal(np.asarray(raw, dtype=np.float32))
        samples.append(g)
    if len(samples) < max(1, int(min_samples)):
        raise ValueError(f"demo trajectory too short ({len(samples)} < {min_samples})")

    eps = max(0.0, float(merge_eps))
    min_hold = max(1, int(min_hold_steps))
    cap = max(1, int(max_steps))

    plateaus: list[tuple[np.ndarray, int]] = []
    cur = samples[0].copy()
    hold = 1
    for sample in samples[1:]:
        if float(np.max(np.abs(sample - cur))) <= eps:
            hold += 1
            # Running mean keeps the plateau representative.
            cur = (cur * (hold - 1) + sample) / float(hold)
            continue
        plateaus.append((clip_goal(cur), max(min_hold, hold)))
        cur = sample.copy()
        hold = 1
    plateaus.append((clip_goal(cur), max(min_hold, hold)))

    if len(plateaus) > cap:
        # Keep first/last and evenly sample the middle so long demos still fit.
        keep = [0]
        mid = len(plateaus) - 2
        need = cap - 2
        if mid > 0 and need > 0:
            idxs = np.linspace(1, mid, num=need, dtype=np.int32)
            keep.extend(int(i) for i in idxs.tolist())
        keep.append(len(plateaus) - 1)
        # Deduplicate while preserving order.
        seen: set[int] = set()
        ordered: list[int] = []
        for i in keep:
            if i in seen:
                continue
            seen.add(i)
            ordered.append(i)
        plateaus = [plateaus[i] for i in ordered]

    steps = [SkillStep(goal=g, duration_steps=d) for g, d in plateaus]
    return trim_leading_idle_steps(steps)


def build_demo_skill(
    *,
    fly_id: str,
    steps: list[SkillStep],
    cue: str = "",
    place_id: str | None = None,
    step: int = 0,
    skill_id: str | None = None,
    name: str | None = None,
    tags: list[str] | None = None,
) -> SkillProgram:
    """Build a candidate SkillProgram from a distilled teleop demo."""
    if not steps:
        raise ValueError("demo skill requires at least one step")
    sid = str(skill_id or uuid4())
    tag_list = list(tags) if tags else ["demo", "teleop"]
    is_flight = trajectory_has_flight(steps)
    has_jump = trajectory_has_jump(steps)
    if has_jump and "jump" not in tag_list:
        tag_list.append("jump")
    if is_flight and "flight" not in tag_list:
        tag_list.append("flight")
    if name is not None:
        skill_name = str(name)
    elif is_flight:
        skill_name = f"demo_fly_{uuid4().hex[:8]}"
    else:
        skill_name = f"demo_move_{uuid4().hex[:8]}"
    return SkillProgram(
        skill_id=sid,
        name=skill_name,
        status="candidate",
        steps=list(steps),
        tags=tag_list,
        source="demo",
        fly_id=str(fly_id),
        score=0.85,
        context=SkillContext(
            cue=str(cue or ("teleop_flight" if is_flight else "teleop_demo")),
            place_id=place_id,
            step=int(step),
        ),
    )


def goals_from_flat_samples(
    samples: Sequence[float], *, dim: int = MOTOR_GOAL_DIM
) -> list[np.ndarray]:
    """Reshape a flat float list (n*dim) into clipped goal arrays."""
    arr = np.asarray(list(samples), dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return []
    if arr.size % int(dim) != 0:
        raise ValueError(f"sample count {arr.size} not divisible by dim {dim}")
    goals = arr.reshape(-1, int(dim))
    return [clip_goal(row) for row in goals]
