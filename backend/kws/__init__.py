"""Shared keyword-spotting code: used by BOTH training (Colab) and serving (FastAPI).

Keeping features + models in one package is what prevents the classic
"works in Colab, wrong locally" bug: the exact same code runs in both places.
"""

from .features import FeatureExtractor, SAMPLE_RATE, N_SAMPLES, fix_length, pick_loudest_window
from .model import build_model, ARCHS
from .checkpoint import save_checkpoint, load_checkpoint, parity_check

__all__ = [
    "FeatureExtractor",
    "SAMPLE_RATE",
    "N_SAMPLES",
    "fix_length",
    "pick_loudest_window",
    "build_model",
    "ARCHS",
    "save_checkpoint",
    "load_checkpoint",
    "parity_check",
]
