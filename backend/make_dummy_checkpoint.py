"""Create an UNTRAINED placeholder checkpoint so you can test the server and the UI
before the real Colab training is done. Its predictions are meaningless; the UI
shows a "demo model" banner while this file is in use.

    python make_dummy_checkpoint.py            # writes models/kws_model.pt
"""

from pathlib import Path

import torch

from kws import FeatureExtractor, build_model, save_checkpoint

LABELS = ["_silence_", "_unknown_", "yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]

if __name__ == "__main__":
    torch.manual_seed(0)
    features = FeatureExtractor().eval()
    model = build_model("cnn", len(LABELS), features.output_shape).eval()
    out = Path(__file__).parent / "models" / "kws_model.pt"
    save_checkpoint(out, arch="cnn", labels=LABELS, features=features, model=model,
                    parity_wave=torch.randn(16000) * 0.1, dummy=True)
    print(f"Wrote dummy checkpoint to {out}")
