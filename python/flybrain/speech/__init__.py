"""Speech cortex: listen / babble / alphabet (no ML speech model)."""

from flybrain.speech.articulatory import (
    ARTICULATORY_DIM,
    AUDIO_BAND_DIM,
    articulatory_to_letters,
    articulatory_to_phonemes,
    clip_articulatory,
    spectral_to_letters,
    spectral_to_phonemes,
)
from flybrain.speech.babble import (
    SpeechBabbleConfig,
    babble_gate,
    sample_babble_utterance,
    speak_targets_from_phrase,
)
from flybrain.speech.executor import SpeechExecutor, SpeechPlaybackFrame

__all__ = [
    "ARTICULATORY_DIM",
    "AUDIO_BAND_DIM",
    "SpeechBabbleConfig",
    "SpeechExecutor",
    "SpeechPlaybackFrame",
    "articulatory_to_letters",
    "articulatory_to_phonemes",
    "babble_gate",
    "clip_articulatory",
    "sample_babble_utterance",
    "speak_targets_from_phrase",
    "spectral_to_letters",
    "spectral_to_phonemes",
]
