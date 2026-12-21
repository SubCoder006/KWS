"""One self-contained checkpoint file: weights + labels + feature settings + a parity clip.

Everything the server needs travels in a single .pt file, so there is nothing to
keep in sync by hand between Colab and your laptop.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .features import FeatureExtractor, N_SAMPLES
from .model import build_model


def save_checkpoint(path, *, arch, labels, features: FeatureExtractor, model: torch.nn.Module,
                    metrics: dict | None = None, parity_wave: torch.Tensor | None = None,
                    dummy: bool = False) -> None:
    features, model = features.eval(), model.eval()
    ckpt = {
        "arch": arch,
        "labels": list(labels),
        "feature_cfg": features.cfg,
        "feature_state": {k: v.cpu() for k, v in features.state_dict().items()},
        "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
        "metrics": metrics or {},
        "dummy": dummy,
    }
    if parity_wave is not None:
        # Saved so that, on another machine, we can prove the transfer worked:
        # same clip in -> same logits out.
        wave = parity_wave.detach().cpu().float().reshape(1, N_SAMPLES)
        with torch.no_grad():
            logits = model.cpu()(features.cpu()(wave))
        ckpt["parity"] = {"wave": wave, "logits": logits}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, path)


def load_checkpoint(path, device: str = "cpu"):
    """Returns (features, model, ckpt) ready for inference (eval mode)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    features = FeatureExtractor(**ckpt["feature_cfg"])
    features.load_state_dict(ckpt["feature_state"])
    model = build_model(ckpt["arch"], len(ckpt["labels"]), features.output_shape)
    model.load_state_dict(ckpt["model_state"])
    return features.to(device).eval(), model.to(device).eval(), ckpt


def parity_check(features, model, ckpt, atol: float = 1e-2, rtol: float = 1e-3) -> bool | None:
    """Re-run the stored clip and compare with the logits stored at training time.
    Returns None if the checkpoint has no parity clip."""
    parity = ckpt.get("parity")
    if parity is None:
        return None
    with torch.no_grad():
        logits = model(features(parity["wave"]))
    return bool(torch.allclose(logits, parity["logits"], atol=atol, rtol=rtol))
