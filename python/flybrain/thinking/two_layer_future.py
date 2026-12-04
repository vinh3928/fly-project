"""Two-layer present/future reasoning: quick priority scan + outcome reflection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from flybrain.phase4 import HIGH_LEVEL_ACTION_DIM
from flybrain.thinking.composer import is_hungry
from flybrain.world_model.outcomes import (
    LifeExperience,
    PriorityWeights,
    label_transition,
    priority_value,
    spiritual_growth_score,
)
from flybrain.world_model.predictor import NextStateWorldModel

# When hungry / low-energy, raw explore still outscores feed (no sugar underfoot ⇒
# feed heuristic predicts no energy gain). Nudge so L1 ranking matches forage intent.
HUNGRY_FEED_BONUS = 0.35
HUNGRY_EXPLORE_PENALTY = 0.15

# Discrete candidate high-level actions for Layer-1 scan.
# Forward-heavy so motor goals produce visible walking when mind+motor track them.
_CANDIDATES: list[tuple[str, np.ndarray]] = [
    ("forward", np.asarray([0.9, 0.0, 0.5, 0.75, 0.0, 0.0], dtype=np.float32)),
    ("turn_left", np.asarray([0.65, -0.75, 0.5, 0.7, 0.0, 0.0], dtype=np.float32)),
    ("turn_right", np.asarray([0.65, 0.75, 0.5, 0.7, 0.0, 0.0], dtype=np.float32)),
    ("stop", np.asarray([0.0, 0.0, 0.5, 0.3, 0.0, 0.0], dtype=np.float32)),
    ("feed", np.asarray([0.25, 0.0, 0.5, 0.45, 0.9, 0.0], dtype=np.float32)),
    ("explore", np.asarray([0.75, 0.2, 0.5, 0.8, 0.0, 0.0], dtype=np.float32)),
    # Mate-seeking roam (sex tendency); locomotor, not object-tied.
    ("court", np.asarray([0.55, 0.45, 0.5, 0.75, 0.0, 0.0], dtype=np.float32)),
]

# Roaming candidates take their turn from a sensed cue instead of a fixed offset,
# so the fly can steer either way. Feed only steers toward sugar.
ROAM_CANDIDATES = ("explore", "court")
CUE_TURN_MAX = 0.75
SUGAR_SMELL_MIN = 0.005
SUGAR_TURN_GAIN = 0.9
NOVELTY_STEER_MIN = 0.15
NOVELTY_TURN_GAIN = 0.75
OPENING_STEER_MIN = 0.1
OPENING_TURN_GAIN = 0.75
WALL_TURN_MIN = 0.05


def sugar_approach_turn(bearing: float) -> float:
    """Left/right antenna steering toward sugar (+ = right)."""
    return float(np.clip(SUGAR_TURN_GAIN * float(bearing), -CUE_TURN_MAX, CUE_TURN_MAX))


def cue_turn(signals: dict[str, Any]) -> tuple[float | None, str]:
    """Signed turn (+ = right) toward the strongest sensed cue, or (None, "") if none.

    Priority: remembered place-graph route home (when hungry) → sugar smell when hungry
    → peak visual novelty → seen way out of the box → wall-avoidance bias.
    ``route_home_turn`` wins over chemotaxis so the fly re-enters via the tunnel
    instead of walking through the chamber wall toward the smell.
    """
    if is_hungry(signals) and signals.get("route_home_turn") is not None:
        return float(np.clip(float(signals["route_home_turn"]), -1.0, 1.0)), "route_home"
    if is_hungry(signals) and float(signals.get("sugar_smell", 0.0) or 0.0) >= SUGAR_SMELL_MIN:
        search = signals.get("sugar_search_turn")
        if search is not None:
            return float(np.clip(float(search), -1.0, 1.0)), "sugar"
        return sugar_approach_turn(float(signals.get("sugar_bearing", 0.0) or 0.0)), "sugar"
    if float(signals.get("visual_novelty", 0.0) or 0.0) >= NOVELTY_STEER_MIN:
        bearing = float(signals.get("novelty_bearing", 0.0) or 0.0)
        return float(np.clip(NOVELTY_TURN_GAIN * bearing, -CUE_TURN_MAX, CUE_TURN_MAX)), "novelty"
    if float(signals.get("opening_strength", 0.0) or 0.0) >= OPENING_STEER_MIN:
        bearing = float(signals.get("opening_bearing", 0.0) or 0.0)
        return float(np.clip(OPENING_TURN_GAIN * bearing, -CUE_TURN_MAX, CUE_TURN_MAX)), "opening"
    wall_turn = float(signals.get("turn_bias", 0.0) or 0.0)
    if abs(wall_turn) >= WALL_TURN_MIN:
        return float(np.clip(wall_turn, -CUE_TURN_MAX, CUE_TURN_MAX)), "wall"
    return None, ""


def steer_candidate(name: str, action: np.ndarray, signals: dict[str, Any]) -> np.ndarray:
    """Return a copy of ``action`` with its turn aimed at the current cue."""
    out = np.asarray(action, dtype=np.float32).copy()
    turn, source = cue_turn(signals)
    if turn is None:
        return out
    if name in ROAM_CANDIDATES or (name == "feed" and source in ("sugar", "route_home")):
        out[1] = turn
    return out


# Lower than historical defaults so sugar / novelty / hunger fire earlier → walk sooner.
DEFAULT_STIMULUS_THRESHOLDS: dict[str, float] = {
    "bitter": 0.2,
    "sugar": 0.15,
    "odor": 0.25,
    "wall": 0.45,  # grass / outdoor clutter; real chamber walls still clear this
    "survival": 0.35,
    "low_energy": 0.55,  # energy below this ⇒ low_energy peak
    "hunger": 0.25,  # hunger above this ⇒ hunger peak (earlier than hard seek)
    "novelty": 0.22,
}


@dataclass
class Layer1Result:
    name: str
    action: np.ndarray
    value: float
    survival_u: float
    altruism_u: float
    spiritual_u: float
    improves: bool


@dataclass
class FuturePrediction:
    present: str
    future_hypothesis: str
    chosen_action: np.ndarray
    chosen_name: str
    layer1_values: list[dict[str, Any]] = field(default_factory=list)
    layer2_override: bool = False
    layer2_reason: str = ""
    confidence: float = 0.5
    priority_weights: dict[str, float] = field(default_factory=dict)
    outcome_hint: dict[str, Any] | None = None

    def as_present_future(self) -> dict[str, str]:
        return {"present": self.present, "future_hypothesis": self.future_hypothesis}


def _stimulus_peaks(
    signals: dict[str, Any],
    affect: dict[str, Any],
    thresholds: dict[str, float] | None = None,
) -> list[str]:
    thr = {**DEFAULT_STIMULUS_THRESHOLDS, **(thresholds or {})}
    peaks: list[str] = []
    if float(signals.get("bitter", 0.0)) > thr["bitter"]:
        peaks.append("bitter")
    if float(signals.get("sugar", 0.0)) > thr["sugar"]:
        peaks.append("sugar")
    odor = max(
        float(signals.get("odor", 0.0) or 0.0),
        float(signals.get("odor_left", 0.0) or 0.0),
        float(signals.get("odor_right", 0.0) or 0.0),
    )
    # Heightened deep-thought odor may exceed 1; treat >thr or >1 as peak.
    if odor > thr["odor"]:
        peaks.append("odor")
    if float(signals.get("wall_hazard", 0.0)) > thr["wall"]:
        peaks.append("wall")
    if float(affect.get("survival_risk", 0.0)) > thr["survival"]:
        peaks.append("survival")
    if float(signals.get("energy", 0.5)) < thr["low_energy"]:
        peaks.append("low_energy")
    hunger = float(signals.get("hunger", 0.0) or 0.0)
    if hunger >= thr["hunger"] and "low_energy" not in peaks:
        peaks.append("hunger")
    if float(affect.get("novelty", affect.get("exploration", 0.0))) > thr["novelty"]:
        peaks.append("novelty")
    return peaks


def format_present_line(
    signals: dict[str, Any],
    affect: dict[str, Any],
    *,
    maturity: float = 0.0,
    judgement: dict[str, Any] | None = None,
    conditioning_summary: str = "",
    stimulus_thresholds: dict[str, float] | None = None,
) -> str:
    """Human-readable Present summary (chemistry + peaks + optional judgement)."""
    peaks = _stimulus_peaks(signals, affect, stimulus_thresholds)
    odor = max(
        float(signals.get("odor", 0.0) or 0.0),
        float(signals.get("odor_left", 0.0) or 0.0),
        float(signals.get("odor_right", 0.0) or 0.0),
    )
    present = (
        f"Present: energy={float(signals.get('energy', 0.0)):.2f}, "
        f"sugar={float(signals.get('sugar', 0.0)):.2f}, "
        f"bitter={float(signals.get('bitter', 0.0)):.2f}, "
        f"odor={odor:.2f}, "
        f"survival_risk={float(affect.get('survival_risk', 0.0)):.2f}, "
        f"stimuli={peaks or ['calm']}, "
        f"maturity={float(maturity):.2f}."
    )
    if judgement and judgement.get("decision"):
        risk = ""
        prop = judgement.get("proposal") if isinstance(judgement.get("proposal"), dict) else {}
        if prop:
            risk = str(prop.get("risk") or "")
        judged = f" Judged: {judgement.get('decision')}"
        if risk and risk != "none":
            judged += f" {risk}"
        reason = str(judgement.get("reason") or "")
        if reason:
            judged += f" ({reason})"
        present += judged + "."
    if conditioning_summary:
        block = conditioning_summary
        if not block.startswith("CONDITIONING"):
            block = f"CONDITIONING: {block}"
        present += f" {block}."
    return present


def _heuristic_next_state(
    *,
    signals: dict[str, Any],
    affect: dict[str, Any],
    action: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministic Δ-state for tests / no checkpoint (hybrid fallback)."""
    forward, turn, _h, _f, proboscis = [float(x) for x in action[:5]]
    sugar = float(signals.get("sugar", 0.0))
    bitter = float(signals.get("bitter", 0.0))
    energy = float(signals.get("energy", 0.5))
    wall = float(signals.get("wall_hazard", 0.0))
    survival = float(affect.get("survival_risk", 0.0))
    altruism = float(affect.get("altruism", 0.0))
    comfort = float(affect.get("comfort", 0.0))
    fear = float(affect.get("fear", 0.0))
    exploration = float(affect.get("exploration", 0.0))
    novelty = float(affect.get("novelty", exploration))
    trust = float(affect.get("trust", 0.0))

    next_signals = dict(signals)
    next_affect = dict(affect)

    # Forward into bitter/wall worsens; toward sugar improves when hungry.
    if bitter > 0.3 and forward > 0.3:
        next_signals["bitter"] = min(1.0, bitter + 0.2 * forward)
        next_affect["pain"] = min(1.0, float(affect.get("pain", 0.0)) + 0.15)
        next_affect["survival_risk"] = min(1.0, survival + 0.2)
        next_signals["energy"] = max(0.0, energy - 0.05)
    elif sugar > 0.25 and (forward > 0.2 or proboscis > 0.5):
        gain = 0.12 * max(forward, proboscis)
        next_signals["energy"] = min(1.0, energy + gain)
        next_signals["sugar"] = min(1.0, sugar + 0.05)
        next_affect["joy"] = min(1.0, float(affect.get("joy", 0.0)) + 0.1)
        next_affect["survival_risk"] = max(0.0, survival - 0.12)
        next_affect["comfort"] = min(1.0, comfort + 0.08)
    elif is_hungry(signals) and proboscis > 0.5:
        # Hungry feed bout / forage intent: survival improves even before contact.
        smell = float(signals.get("sugar_smell", 0.0) or 0.0)
        next_affect["survival_risk"] = max(0.0, survival - (0.18 if smell >= 0.1 else 0.1))
        next_affect["comfort"] = min(1.0, comfort + 0.05)
        next_signals["energy"] = max(0.0, energy - 0.005)
    elif wall > 0.4 and forward > 0.35:
        next_affect["survival_risk"] = min(1.0, survival + 0.25)
        next_affect["fear"] = min(1.0, fear + 0.15)
        next_signals["energy"] = max(0.0, energy - 0.04)
    elif abs(turn) > 0.4 and (bitter > 0.3 or wall > 0.4):
        next_affect["survival_risk"] = max(0.0, survival - 0.1)
        next_affect["fear"] = max(0.0, fear - 0.08)
        next_signals["bitter"] = max(0.0, bitter - 0.1)
        next_signals["wall_hazard"] = max(0.0, wall - 0.15)
    elif forward < 0.15 and survival > 0.5:
        # Stop conserves a bit when threatened
        next_affect["survival_risk"] = max(0.0, survival - 0.05)
        next_signals["energy"] = max(0.0, energy - 0.01)
    else:
        # Mild exploration cost/benefit
        next_affect["exploration"] = min(1.0, exploration + 0.05 * abs(forward) + 0.03 * abs(turn))
        next_affect["novelty"] = min(1.0, novelty + 0.04)
        next_signals["energy"] = max(0.0, energy - 0.015 * max(0.0, forward))

    # Altruism / growth: explore + social_drive when not in crisis
    if survival < 0.45 and (abs(turn) > 0.2 or forward > 0.3):
        next_affect["altruism"] = min(1.0, altruism + 0.04)
        next_affect["trust"] = min(1.0, trust + 0.03)
        next_affect["comfort"] = min(1.0, float(next_affect.get("comfort", comfort)) + 0.02)

    return next_signals, next_affect


def _utilities_from_state(
    *,
    signals: dict[str, Any],
    affect: dict[str, Any],
    prev_affect: dict[str, Any] | None = None,
    learning_progress: float = 0.0,
) -> tuple[float, float, float]:
    energy = float(signals.get("energy", 0.5))
    bitter = float(signals.get("bitter", 0.0))
    survival = float(affect.get("survival_risk", 0.0))
    damage = float(signals.get("damage", affect.get("pain", 0.0)))
    survival_u = float(
        np.clip(
            0.55 * energy + 0.35 * (1.0 - survival) + 0.1 * (1.0 - bitter) - 0.2 * damage, 0.0, 1.0
        )
    )
    altruism_u = float(np.clip(affect.get("altruism", 0.0), 0.0, 1.0))
    spiritual_u = spiritual_growth_score(
        affect=affect,
        prev_affect=prev_affect,
        learning_progress=learning_progress,
    )
    return survival_u, altruism_u, spiritual_u


def _latent_from_embedding(embedding: np.ndarray | None, latent_dim: int) -> np.ndarray:
    if embedding is None:
        return np.zeros(latent_dim, dtype=np.float32)
    vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
    out = np.zeros(latent_dim, dtype=np.float32)
    n = min(latent_dim, vec.shape[0])
    out[:n] = vec[:n]
    return out


def score_candidate(
    *,
    name: str,
    action: np.ndarray,
    signals: dict[str, Any],
    affect: dict[str, Any],
    weights: PriorityWeights,
    world_model: NextStateWorldModel | None = None,
    embedding: np.ndarray | None = None,
    learning_progress: float = 0.0,
    stimulus_peaks: list[str] | None = None,
) -> Layer1Result:
    cur_s, cur_a, cur_g = _utilities_from_state(signals=signals, affect=affect)
    cur_v = priority_value(
        weights=weights,
        survival_utility=cur_s,
        altruism_utility=cur_a,
        spiritual_utility=cur_g,
    )

    next_signals, next_affect = _heuristic_next_state(signals=signals, affect=affect, action=action)
    # Optional WM: blend latent distance as learning/novelty proxy (does not replace heuristic valence).
    if world_model is not None:
        latent_dim = int(world_model.latent_dim)
        z = _latent_from_embedding(embedding, latent_dim)
        with torch.no_grad():
            z_t = torch.as_tensor(z, dtype=torch.float32).unsqueeze(0)
            a_t = torch.as_tensor(action[: world_model.action_dim], dtype=torch.float32).unsqueeze(
                0
            )
            z_next = world_model(z_t, a_t).squeeze(0).numpy()
        delta = float(np.linalg.norm(z_next - z))
        learning_progress = max(learning_progress, float(np.clip(delta / (1.0 + delta), 0.0, 1.0)))

    nxt_s, nxt_a, nxt_g = _utilities_from_state(
        signals=next_signals,
        affect=next_affect,
        prev_affect=affect,
        learning_progress=learning_progress,
    )
    nxt_v = priority_value(
        weights=weights,
        survival_utility=nxt_s,
        altruism_utility=nxt_a,
        spiritual_utility=nxt_g,
    )
    peaks = stimulus_peaks if stimulus_peaks is not None else _stimulus_peaks(signals, affect)
    hungry = is_hungry(signals) or ("low_energy" in peaks) or ("hunger" in peaks)
    # Phase 8: soft boost for explore/forward when gated curiosity drive is active.
    # Suppressed while hungry — survival forage must outrank curiosity roam.
    curiosity_drive = float(signals.get("curiosity_drive", signals.get("explore_bias", 0.0)))
    if not hungry and curiosity_drive > 0.05 and name in ("explore", "forward"):
        from flybrain.phase8 import EXPLORE_CANDIDATE_BONUS

        nxt_v = float(nxt_v + EXPLORE_CANDIDATE_BONUS * curiosity_drive)
    # Eye novelty: new visual stimuli make explore/court more attractive (not while starving).
    visual_novelty = float(signals.get("visual_novelty", 0.0))
    if (
        not hungry
        and visual_novelty > 0.15
        and name in ("explore", "forward", "court", "turn_left", "turn_right")
    ):
        bearing = float(signals.get("novelty_bearing", 0.0))
        bonus = 0.28 * visual_novelty
        if name == "explore":
            bonus += 0.12 * visual_novelty
        if name == "turn_left" and bearing < -0.15:
            bonus += 0.1 * visual_novelty
        if name == "turn_right" and bearing > 0.15:
            bonus += 0.1 * visual_novelty
        nxt_v = float(nxt_v + bonus)
    # Calm / novelty: prefer walking over stop/spin-in-place so motor goals stay locomotor.
    calmish = (not peaks) or peaks == ["novelty"]
    if calmish and not hungry:
        if name in ("forward", "explore"):
            nxt_v = float(nxt_v + 0.12)
        elif name == "stop":
            nxt_v = float(nxt_v - 0.08)
    # Promoted Neo4j skills (teleop demo / jump / flight): attractive when exploring safely.
    act = np.asarray(action, dtype=np.float32).reshape(-1)
    name_s = str(name)
    is_library = name_s.startswith("demo_") or name_s.startswith("skill_")
    is_flight = name_s.startswith("demo_fly_") or "flight" in name_s
    has_jump = act.size > 5 and float(act[5]) >= 0.5
    has_flap = act.size > 3 and float(act[3]) >= 0.7
    if not hungry and (is_library or has_jump or is_flight):
        bonus = 0.18
        if has_jump:
            bonus += 0.22
        if is_flight or has_flap:
            bonus += 0.16
        if calmish or visual_novelty > 0.12 or curiosity_drive > 0.05:
            bonus += 0.12
        nxt_v = float(nxt_v + bonus)
    if hungry:
        if name == "feed":
            nxt_v = float(nxt_v + HUNGRY_FEED_BONUS)
        elif name in ("explore", "court"):
            nxt_v = float(nxt_v - HUNGRY_EXPLORE_PENALTY)
    # Stimulus-agnostic boredom: stuck thoughts/body punish stop and reward motion.
    from flybrain.curiosity.boredom import apply_boredom_to_candidate_value

    nxt_v = apply_boredom_to_candidate_value(
        name=name,
        value=nxt_v,
        boredom=float(signals.get("boredom", 0.0)),
    )
    # Developmental tendency (curiosity early / sex later) — especially in safe mode.
    tendency = signals.get("_tendency_drive")
    if tendency is not None:
        nxt_v = tendency.apply_bonus(
            action_name=name,
            value=nxt_v,
            maturity=float(signals.get("maturity", 0.0)),
            safe_mode=bool(signals.get("safe_mode", False)),
        )
    return Layer1Result(
        name=name,
        action=np.asarray(action, dtype=np.float32),
        value=nxt_v,
        survival_u=nxt_s,
        altruism_u=nxt_a,
        spiritual_u=nxt_g,
        improves=nxt_v > cur_v + 1e-4,
    )


def layer1_quick_scan(
    *,
    signals: dict[str, Any],
    affect: dict[str, Any],
    experience: LifeExperience,
    world_model: NextStateWorldModel | None = None,
    embedding: np.ndarray | None = None,
    candidates: list[tuple[str, np.ndarray]] | None = None,
    stimulus_thresholds: dict[str, float] | None = None,
    tendency: Any | None = None,
) -> tuple[Layer1Result, list[Layer1Result], PriorityWeights]:
    """Scan latent stimuli / candidate actions; pick best priority-improving action."""
    from flybrain.thinking.tendency import TendencyDrive

    survival_risk = float(affect.get("survival_risk", 0.0))
    weights = experience.priority_weights(survival_risk=survival_risk)
    peaks = _stimulus_peaks(signals, affect, stimulus_thresholds)
    pool = [
        (name, steer_candidate(name, action, signals))
        for name, action in (candidates or _CANDIDATES)
    ]
    maturity = float(experience.maturity())
    safe_mode = TendencyDrive.is_safe_mode(signals, peaks)
    # Inject into signals for score_candidate (avoid threading many kwargs).
    signals = dict(signals)
    signals["maturity"] = maturity
    signals["safe_mode"] = safe_mode
    if tendency is not None:
        signals["_tendency_drive"] = tendency

    # Bias pool toward stimuli (still score all, but ensure relevant actions present).
    if "bitter" in peaks or "wall" in peaks:
        pool = [
            c
            for c in pool
            if c[0] in ("turn_left", "turn_right", "stop", "forward", "explore", "feed", "court")
        ]
    if "sugar" in peaks or "low_energy" in peaks or "hunger" in peaks:
        # Prefer feed/forward early in list for tie-breaks
        pool = sorted(pool, key=lambda c: 0 if c[0] in ("feed", "forward") else 1)
    # Place-graph route home / landmark scan: commit to feed; do not wander on odor.
    routing = str(signals.get("route_home_mode") or "") in ("route", "scan")
    if routing:
        pool = sorted(pool, key=lambda c: 0 if c[0] == "feed" else 1)
    if not peaks or peaks == ["novelty"] or safe_mode:
        # Safe / calm: prefer tendency-aligned actions over feed loophole.
        if tendency is not None and getattr(tendency, "config", None) and tendency.config.enabled:
            preferred = set(tendency.preferred_actions(maturity=maturity, top_k=3))
            pool = sorted(pool, key=lambda c: 0 if c[0] in preferred else 1)
        else:
            pool = sorted(pool, key=lambda c: 0 if c[0] in ("forward", "explore") else 1)

    scored = [
        score_candidate(
            name=name,
            action=action,
            signals=signals,
            affect=affect,
            weights=weights,
            world_model=world_model,
            embedding=embedding,
            stimulus_peaks=peaks,
        )
        for name, action in pool
    ]
    scored.sort(key=lambda r: r.value, reverse=True)
    best = scored[0]
    # Prefer an improving action if any exists near the top
    for cand in scored:
        if cand.improves:
            best = cand
            break
    hungry = is_hungry(signals) or ("low_energy" in peaks) or ("hunger" in peaks)
    # Hungry / routing: commit to feed unless a wall/bitter escape clearly wins.
    if routing or hungry:
        feed_cand = next((c for c in scored if c.name == "feed"), None)
        if feed_cand is not None:
            escape = scored[0].name in ("turn_left", "turn_right", "stop") and (
                "wall" in peaks or "bitter" in peaks
            )
            if not escape or scored[0].value <= feed_cand.value + 0.05:
                best = feed_cand
    # Boredom force: never settle on stop when stuck in thought/body.
    if bool(signals.get("force_locomotion")) and best.name == "stop":
        for cand in scored:
            if cand.name != "stop":
                best = cand
                break
    # Safe-mode: never default to feed with nothing to eat — follow tendency.
    # Route-home / hunger overrides safe-mode: the fly is foraging for food.
    if (
        safe_mode
        and not routing
        and not hungry
        and tendency is not None
        and getattr(tendency, "config", None)
        and tendency.config.enabled
        and best.name == "feed"
    ):
        preferred = tendency.preferred_actions(maturity=maturity, top_k=4)
        for name in preferred:
            for cand in scored:
                if cand.name == name and cand.name != "feed":
                    best = cand
                    break
            else:
                continue
            break
    return best, scored, weights


def layer2_reflect_outcomes(
    *,
    layer1: Layer1Result,
    scored: list[Layer1Result],
    past_outcomes: list[dict[str, Any]],
    signals: dict[str, Any],
    affect: dict[str, Any],
) -> tuple[Layer1Result, bool, str]:
    """Prefer actions historically followed by desirable outcomes; veto chronic undesirables."""
    if not past_outcomes:
        return layer1, False, "no_past_outcomes"

    # Aggregate historical score by action name (or nearest action L2).
    by_name: dict[str, list[float]] = {}
    for row in past_outcomes:
        name = str(row.get("action_name", ""))
        kind = str(row.get("kind", "neutral"))
        score = float(row.get("score", 0.0))
        if kind == "desirable":
            score = max(score, 0.1)
        elif kind == "undesirable":
            score = min(score, -0.1)
        by_name.setdefault(name, []).append(score)

    def hist_mean(name: str) -> float:
        vals = by_name.get(name) or []
        return float(np.mean(vals)) if vals else 0.0

    l1_hist = hist_mean(layer1.name)
    reason = f"history[{layer1.name}]={l1_hist:.2f}"

    # Veto if Layer1 action has strongly undesirable history and an alternative is better.
    if l1_hist < -0.15:
        alternatives = sorted(
            scored,
            key=lambda r: (hist_mean(r.name), r.value),
            reverse=True,
        )
        for alt in alternatives:
            if alt.name == layer1.name:
                continue
            if hist_mean(alt.name) > l1_hist + 0.05:
                return (
                    alt,
                    True,
                    f"veto_{layer1.name}_undesirable; prefer_{alt.name} ({reason})",
                )

    # Soft prefer historically desirable when values are close
    for cand in scored:
        if cand.name == layer1.name:
            continue
        if abs(cand.value - layer1.value) < 0.05 and hist_mean(cand.name) > l1_hist + 0.12:
            return (
                cand,
                True,
                f"prefer_history_{cand.name}_over_{layer1.name}",
            )

    if str(signals.get("route_home_mode") or "") in ("route", "scan"):
        for cand in scored:
            if cand.name == "feed":
                return cand, cand.name != layer1.name, "route_home_feed"

    sugar = float(signals.get("sugar", 0.0))
    if sugar > 0.4 and layer1.name != "feed":
        for cand in scored:
            if cand.name == "feed" and hist_mean("feed") >= 0.0:
                # only nudge if feed is competitive
                if cand.value >= layer1.value - 0.08:
                    return cand, True, "history_feed_desirable"

    _ = affect  # reserved for future similarity gating
    return layer1, False, reason


def predict_present_future(
    *,
    signals: dict[str, Any],
    affect: dict[str, Any],
    experience: LifeExperience,
    past_outcomes: list[dict[str, Any]] | None = None,
    world_model: NextStateWorldModel | None = None,
    embedding: np.ndarray | None = None,
    stimulus_thresholds: dict[str, float] | None = None,
    tendency: Any | None = None,
    candidates: list[tuple[str, np.ndarray]] | None = None,
) -> FuturePrediction:
    pool = list(_CANDIDATES)
    if candidates:
        # Append dynamic skill-cortex programs (first-step goals) without mutating library.
        seen = {n for n, _ in pool}
        for name, action in candidates:
            key = str(name)
            if key in seen:
                continue
            seen.add(key)
            pool.append((key, np.asarray(action, dtype=np.float32)))
    best, scored, weights = layer1_quick_scan(
        signals=signals,
        affect=affect,
        experience=experience,
        world_model=world_model,
        embedding=embedding,
        candidates=pool,
        stimulus_thresholds=stimulus_thresholds,
        tendency=tendency,
    )
    chosen, overridden, reason = layer2_reflect_outcomes(
        layer1=best,
        scored=scored,
        past_outcomes=past_outcomes or [],
        signals=signals,
        affect=affect,
    )
    present = format_present_line(
        signals,
        affect,
        maturity=experience.maturity(),
        stimulus_thresholds=stimulus_thresholds,
    )
    hypo = (
        f"Future hypothesis (L1+L2): act={chosen.name} "
        f"value={chosen.value:.3f} improves={chosen.improves}; "
        f"weights={weights.as_dict()}; "
        f"{'override: ' + reason if overridden else 'confirm: ' + reason}."
    )
    conf = float(
        np.clip(0.35 + 0.4 * float(chosen.improves) + 0.2 * experience.maturity(), 0.1, 0.95)
    )
    if overridden:
        conf = float(np.clip(conf + 0.05, 0.1, 0.95))

    # Optional immediate outcome hint for logging
    next_s, next_a = _heuristic_next_state(signals=signals, affect=affect, action=chosen.action)
    hint = label_transition(
        prev_signals=signals,
        prev_affect=affect,
        next_signals=next_s,
        next_affect=next_a,
    )

    return FuturePrediction(
        present=present,
        future_hypothesis=hypo,
        chosen_action=np.asarray(chosen.action, dtype=np.float32),
        chosen_name=chosen.name,
        layer1_values=[
            {
                "name": s.name,
                "value": s.value,
                "improves": s.improves,
                "survival_u": s.survival_u,
                "altruism_u": s.altruism_u,
                "spiritual_u": s.spiritual_u,
            }
            for s in scored
        ],
        layer2_override=overridden,
        layer2_reason=reason,
        confidence=conf,
        priority_weights=weights.as_dict(),
        outcome_hint=hint.to_dict(),
    )


def action_name_from_vector(action: np.ndarray) -> str:
    a = np.asarray(action, dtype=np.float32).reshape(-1)
    if a.shape[0] < HIGH_LEVEL_ACTION_DIM:
        pad = np.zeros(HIGH_LEVEL_ACTION_DIM, dtype=np.float32)
        pad[: a.shape[0]] = a
        a = pad
    best_name = "explore"
    best_d = float("inf")
    for name, cand in _CANDIDATES:
        d = float(np.linalg.norm(a[:5] - cand[:5]))
        if d < best_d:
            best_d = d
            best_name = name
    return best_name
