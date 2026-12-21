"""FastAPI server: POST an audio clip, get the predicted spoken word back.

    uvicorn app:app --reload --port 8000

Put the checkpoint trained on Colab at models/kws_model.pt (or set KWS_MODEL_PATH).
"""

from __future__ import annotations

import io
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from kws import SAMPLE_RATE, load_checkpoint, parity_check, pick_loudest_window

MODEL_PATH = Path(os.environ.get("KWS_MODEL_PATH", Path(__file__).parent / "models" / "kws_model.pt"))
CONFIDENCE_THRESHOLD = float(os.environ.get("KWS_CONFIDENCE_THRESHOLD", "0.6"))
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ORIGINS = os.environ.get("KWS_CORS_ORIGINS", "http://localhost:3001,http://127.0.0.1:3000").split(",")

state: dict = {"loaded": False, "error": None}


def load_model() -> None:
    state.update(loaded=False, error=None)
    if not MODEL_PATH.exists():
        state["error"] = f"No model found at {MODEL_PATH}. Train one (see README) or run make_dummy_checkpoint.py."
        return
    try:
        features, model, ckpt = load_checkpoint(MODEL_PATH)
    except Exception as exc:  # corrupted file, version mismatch, ...
        state["error"] = f"Could not load {MODEL_PATH}: {exc}"
        return
    metrics = ckpt.get("metrics", {})
    state.update(
        loaded=True,
        features=features,
        model=model,
        labels=ckpt["labels"],
        info={
            "arch": ckpt["arch"],
            "labels": ckpt["labels"],
            "trained": not ckpt.get("dummy", False),
            "test_acc": metrics.get("test_acc"),
            "parity_ok": parity_check(features, model, ckpt),
        },
    )


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model()
    yield


app = FastAPI(title="Speech Command Recognition", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["*"], allow_headers=["*"])


def decode_audio(data: bytes) -> torch.Tensor:
    """Bytes of any common audio file -> mono float32 waveform at 16 kHz, shape (T,)."""
    try:
        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)  # (T, channels)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the audio. Send a WAV (or FLAC/OGG) file.")
    wave = torch.from_numpy(np.ascontiguousarray(audio.mean(axis=1)))  # stereo -> mono
    if sr != SAMPLE_RATE:
        wave = torchaudio.functional.resample(wave, sr, SAMPLE_RATE)
    return wave


@app.get("/health")
def health():
    if not state["loaded"]:
        return {"status": "no_model", "model_loaded": False, "detail": state["error"]}
    return {"status": "ok", "model_loaded": True, **state["info"]}


@app.post("/reload")
def reload_model():
    """Pick up a freshly copied checkpoint without restarting the server."""
    load_model()
    return health()


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not state["loaded"]:
        raise HTTPException(status_code=503, detail=state["error"])
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio file too large (max 5 MB).")
    wave = decode_audio(data)
    if wave.numel() < SAMPLE_RATE // 10:
        raise HTTPException(status_code=400, detail="Audio is too short (under 0.1 s).")

    # Clip to exactly 1 s (the loudest 1 s window if the recording is longer).
    clip = pick_loudest_window(wave)

    start = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(state["model"](state["features"](clip[None])), dim=1)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    labels = state["labels"]
    order = probs.argsort(descending=True).tolist()
    best = order[0]
    return {
        "label": labels[best],
        "confidence": float(probs[best]),
        "is_confident": bool(probs[best] >= CONFIDENCE_THRESHOLD),
        "probs": [{"label": labels[i], "prob": float(probs[i])} for i in order],
        "inference_ms": round(elapsed_ms, 2),
        "trained": state["info"]["trained"],
    }


# ----------------------------------------------------------------------------
# Your own voice: clips recorded in the web UI are saved as 1 s / 16 kHz WAV files
# in my_voice/<label>/ and can be added to the training data (training/train.py
# --my-voice-dir).
# ----------------------------------------------------------------------------
SAMPLES_DIR = Path(os.environ.get("KWS_SAMPLES_DIR", Path(__file__).parent / "my_voice"))
SAMPLE_LABELS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go", "_unknown_", "_silence_"]
MIN_PEAK = 0.03  # clips quieter than this are almost certainly a missed recording


def _label_dir(label: str) -> Path:
    if label not in SAMPLE_LABELS:  # whitelist: also keeps the label out of the file path
        raise HTTPException(status_code=400, detail=f"Unknown label '{label}'.")
    return SAMPLES_DIR / label


def _count(folder: Path) -> int:
    return len(list(folder.glob("*.wav"))) if folder.exists() else 0


@app.get("/samples")
def sample_counts():
    return {"counts": {label: _count(SAMPLES_DIR / label) for label in SAMPLE_LABELS}, "folder": str(SAMPLES_DIR)}


@app.post("/samples")
async def add_sample(label: str = Form(...), file: UploadFile = File(...)):
    folder = _label_dir(label)
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio file too large (max 5 MB).")
    wave = decode_audio(data)
    if wave.numel() < SAMPLE_RATE // 2:
        raise HTTPException(status_code=400, detail="Recording is too short.")
    clip = pick_loudest_window(wave)  # same cropping as prediction, so training sees what the model sees
    if label != "_silence_" and float(clip.abs().max()) < MIN_PEAK:
        raise HTTPException(status_code=422, detail="Too quiet. Speak a little louder or closer to the mic.")
    folder.mkdir(parents=True, exist_ok=True)
    sf.write(folder / f"{time.time_ns()}.wav", clip.numpy(), SAMPLE_RATE, subtype="PCM_16")
    return {"label": label, "count": _count(folder)}


@app.delete("/samples/{label}")
def delete_samples(label: str, last: bool = False):
    """Remove the newest clip of a label (last=true) or all clips of that label."""
    folder = _label_dir(label)
    files = sorted(folder.glob("*.wav")) if folder.exists() else []
    for f in files[-1:] if last else files:
        f.unlink()
    return {"label": label, "count": _count(folder)}
