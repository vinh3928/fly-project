"""Compose refined thoughts and high-level motor intents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from flybrain.phase4 import HIGH_LEVEL_ACTION_DIM

# Align with Layer-1 ``low_energy`` (energy < 0.55 ⇒ hunger ≥ 0.45) so the mind
# peak, route-home, and sugar search all flip together — not only near starvation.
HUNGER_SEEK_MIN = 0.45
ENERGY_SEEK_MAX = 0.55
# Once feeding has started, food seeking continues until energy reaches this.
ENERGY_SATED = 0.9
FEEDING_UNTIL_SATED_KEY = "feeding_until_sated"
# Match stimulus_thresholds.wall — ignore mild grass/clutter wall cues.
WALL_HAZARD_REACT_MIN = 0.45


def _energy(signals: dict[str, Any], affect: dict[str, Any] | None = None) -> tuple[float, float]:
    hunger = float(signals.get("hunger", (affect or {}).get("sad", 0.0)))
    energy = float(signals.get("energy", 1.0 - hunger))
    return hunger, energy


def is_sated(signals: dict[str, Any], affect: dict[str, Any] | None = None) -> bool:
    return _energy(signals, affect)[1] >= ENERGY_SATED


def is_hungry(signals: dict[str, Any], affect: dict[str, Any] | None = None) -> bool:
    """Shared food-seeking gate for the composer and the Layer-1 planner.

    Hungry below ENERGY_SEEK_MAX (hunger ≥ HUNGER_SEEK_MIN); while a feeding session
    is flagged in the signals, stays hungry until ENERGY_SATED.
    """
    hunger, energy = _energy(signals, affect)
    if hunger >= HUNGER_SEEK_MIN or energy < ENERGY_SEEK_MAX:
        return True
    return bool(signals.get(FEEDING_UNTIL_SATED_KEY)) and energy < ENERGY_SATED


@dataclass
class ThoughtResult:
    draft: str
    reflection: str
    present_future: dict[str, str]
    devil_critique: str
    refined_thought: str
    action: np.ndarray
    intent: dict[str, Any]


def compose_thought(
    *,
    signals: dict[str, Any],
    affect: dict[str, Any],
    reflection: str,
    present_future: dict[str, str],
    devil_critique: str,
    action_clamps: dict[str, float] | None = None,
    future_action_bias: np.ndarray | None = None,
    future_confidence: float | None = None,
    future_meta: dict[str, Any] | None = None,
) -> ThoughtResult:
    clamps = {
        "forward_max": 1.0,
        "turn_max": 1.0,
        "height_default": 0.5,
        "frequency_default": 0.5,
        "survival_forward_scale": 0.25,
        **(action_clamps or {}),
    }

    sugar = float(signals.get("sugar", 0.0))
    bitter = float(signals.get("bitter", 0.0))
    survival = float(affect.get("survival_risk", 0.0))
    exploration = float(affect.get("exploration", 0.0))
    joy = float(affect.get("joy", 0.0))
    anger = float(affect.get("anger", 0.0))
    hunger = float(signals.get("hunger", affect.get("sad", 0.0)))
    energy = float(signals.get("energy", 1.0 - hunger))
    proboscis_contact = float(signals.get("proboscis_contact", 0.0))
    sugar_bearing = float(signals.get("sugar_bearing", signals.get("target_bearing", 0.0)))
    bitter_bearing = float(signals.get("bitter_bearing", 0.0))
    target_bearing = float(signals.get("target_bearing", 0.0))
    target_confidence = float(signals.get("target_confidence", 0.0))
    wall_hazard = float(signals.get("wall_hazard", 0.0))
    forward_bias = float(signals.get("forward_bias", 0.0))
    turn_bias = float(signals.get("turn_bias", 0.0))
    visual_novelty = float(signals.get("visual_novelty", 0.0))
    novelty_bearing = float(signals.get("novelty_bearing", 0.0))
    novelty_confidence = float(signals.get("novelty_confidence", 0.0))

    hungry = is_hungry(signals, affect)
    draft = (
        f"Draft: joy={joy:.2f} anger={anger:.2f} survival={survival:.2f} "
        f"hunger={hunger:.2f} energy={energy:.2f}; sugar={sugar:.2f} bitter={bitter:.2f}. "
        f"Plan to {'seek/consume sugar' if hungry and sugar >= bitter else ('avoid bitter' if bitter > sugar else 'explore')}."
    )

    # High-level action: [forward, turn, height, frequency, proboscis]
    # Baseline roam so calm high-energy flies still walk (motor goals stay locomotor).
    forward = 0.35 + exploration * 0.5 + joy * 0.35 - bitter * 0.5
    turn = anger * 0.4 - sugar * 0.2
    # Phase 5 visual nav cues
    forward = 0.55 * forward + 0.45 * forward_bias + 0.25 * target_confidence
    turn = 0.45 * turn + 0.55 * turn_bias + 0.5 * target_bearing * target_confidence
    # New eye stimuli look interesting → turn/walk toward them when not foraging.
    if visual_novelty > 0.15 and not hungry:
        pull = float(np.clip(visual_novelty * (0.45 + 0.55 * novelty_confidence), 0.0, 1.0))
        turn = float(np.clip((1.0 - 0.7 * pull) * turn + 0.7 * pull * novelty_bearing, -1.0, 1.0))
        forward = float(np.clip(forward + 0.45 * pull, -1.0, 1.0))
    # Phase 6 food-search
    if hungry:
        forward = 0.5 * forward + 0.5 * (0.55 + 0.4 * sugar - 0.5 * bitter)
        turn = 0.4 * turn + 0.6 * (0.8 * sugar_bearing - 0.55 * bitter_bearing)
        if sugar > 0.25:
            turn = float(np.clip(turn + 0.35 * sugar_bearing, -1.0, 1.0))
    else:
        forward *= 0.35
        turn *= 0.4
    if bitter > sugar:
        turn = np.sign(turn - bitter_bearing + 1e-6) * max(abs(turn), 0.45)
        turn = float(np.clip(turn - 0.4 * np.sign(bitter_bearing + 1e-6), -1.0, 1.0))
    if survival > 0.6:
        forward *= float(clamps["survival_forward_scale"])
        turn = float(np.clip(turn + 0.35 * np.sign(turn + 1e-6), -1.0, 1.0))
    if wall_hazard > WALL_HAZARD_REACT_MIN:
        scale = float(clamps.get("wall_hazard_forward_scale", 0.2))
        forward *= max(scale, 1.0 - wall_hazard)
        if abs(turn) < 0.2:
            turn = float(np.clip(turn + 0.55 * float(np.sign(turn_bias) or 1.0), -1.0, 1.0))
    height = float(clamps["height_default"])
    frequency = float(clamps["frequency_default"]) + 0.2 * exploration
    if hungry and sugar > bitter:
        proboscis = float(
            np.clip(0.35 + 0.7 * sugar + 0.4 * proboscis_contact - 0.8 * bitter, 0.0, 1.0)
        )
    else:
        proboscis = float(np.clip(sugar * 0.3 - bitter * 0.8, 0.0, 1.0))

    forward = float(np.clip(forward, -clamps["forward_max"], clamps["forward_max"]))
    turn = float(np.clip(turn, -clamps["turn_max"], clamps["turn_max"]))
    frequency = float(np.clip(frequency, 0.0, 1.0))

    # Phase 7: blend Layer-1/2 chosen action into composer intent.
    if future_action_bias is not None:
        bias = np.asarray(future_action_bias, dtype=np.float32).reshape(-1)
        blend = float(
            np.clip(future_confidence if future_confidence is not None else 0.65, 0.0, 0.95)
        )
        if bias.shape[0] >= 5:
            forward = (1.0 - blend) * forward + blend * float(bias[0])
            turn = (1.0 - blend) * turn + blend * float(bias[1])
            height = (1.0 - 0.5 * blend) * height + 0.5 * blend * float(bias[2])
            frequency = (1.0 - 0.5 * blend) * frequency + 0.5 * blend * float(bias[3])
            proboscis = (1.0 - blend) * proboscis + blend * float(bias[4])
            forward = float(np.clip(forward, -clamps["forward_max"], clamps["forward_max"]))
            turn = float(np.clip(turn, -clamps["turn_max"], clamps["turn_max"]))
            frequency = float(np.clip(frequency, 0.0, 1.0))
            proboscis = float(np.clip(proboscis, 0.0, 1.0))

    # Devil motor influence moved to judgement/blend in live_mind (structured proposals).
    # critique text is kept for reflection / logging only.

    # Phase 8: curiosity / novelty bias when homeostasis allows (signaled upstream).
    curiosity_drive = float(signals.get("curiosity_drive", signals.get("explore_bias", 0.0)))
    if curiosity_drive > 0.05 and not hungry and survival < 0.55:
        forward = float(
            np.clip(forward + 0.35 * curiosity_drive, -clamps["forward_max"], clamps["forward_max"])
        )
        if abs(turn) < 0.2:
            turn = float(
                np.clip(turn + 0.2 * curiosity_drive, -clamps["turn_max"], clamps["turn_max"])
            )
        frequency = float(np.clip(frequency + 0.15 * curiosity_drive, 0.0, 1.0))

    jump = 0.0
    action = np.asarray([forward, turn, height, frequency, proboscis, jump], dtype=np.float32)
    assert action.shape[0] == HIGH_LEVEL_ACTION_DIM

    refined = (
        f"{present_future.get('present', '')} {present_future.get('future_hypothesis', '')} "
        f"Refined after critique: forward={forward:.2f} turn={turn:.2f}. "
        f"Critique noted: {devil_critique[:180]}"
    )

    conf = float(np.clip(1.0 - 0.5 * survival, 0.1, 1.0))
    if future_confidence is not None:
        conf = float(np.clip(0.5 * conf + 0.5 * future_confidence, 0.1, 1.0))

    intent = {
        "forward": forward,
        "turn": turn,
        "height": height,
        "frequency": frequency,
        "proboscis": proboscis,
        "confidence": conf,
        "action": action.tolist(),
    }
    if future_meta:
        intent["future"] = dict(future_meta)

    return ThoughtResult(
        draft=draft,
        reflection=reflection,
        present_future=present_future,
        devil_critique=devil_critique,
        refined_thought=refined,
        action=action,
        intent=intent,
    )
