"""Train the keyword spotter on Google Speech Commands v0.02.

Run it on Colab (free GPU) or locally:

    python training/train.py --arch cnn --data-dir ./data --out backend/models/kws_model.pt

It downloads the dataset (~2.3 GB) the first time, trains, evaluates on the
official test split, and writes ONE checkpoint file plus plots and metrics.

Classes (12): _silence_, _unknown_, yes, no, up, down, left, right, on, off, stop, go
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import tarfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np 
import soundfile as sf
import torch
import torch.nn as nn

# Make the shared package importable (training/ and backend/ are siblings).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from kws import FeatureExtractor, N_SAMPLES, SAMPLE_RATE, build_model, save_checkpoint  # type: ignore

TARGETS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
SILENCE, UNKNOWN = "_silence_", "_unknown_"
LABELS = [SILENCE, UNKNOWN] + TARGETS  # index 0 = silence, 1 = unknown, 2.. = words
# Plain http on purpose: the https certificate of this host has been seen failing hostname
# verification (e.g. on Colab). Integrity is guaranteed by the SHA-256 check instead, the same
# URL and checksum torchaudio's own SPEECHCOMMANDS dataset uses.
DATA_URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
DATA_SHA256 = "af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58"
NOISE_SPLIT = {"train": (0.0, 0.8), "val": (0.8, 0.9), "test": (0.9, 1.0)}  # no noise leakage


# --------------------------------------------------------------------------- data

def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ensure_dataset(data_dir: Path) -> Path:
    root = data_dir / "speech_commands_v0.02"
    if (root / "testing_list.txt").exists():
        return root
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "speech_commands_v0.02.tar.gz"
    if not archive.exists():
        print(f"Downloading dataset to {archive} (~2.3 GB)...")
        last = [0.0]

        def hook(blocks, block_size, total):
            done = blocks * block_size
            if time.time() - last[0] > 5 and total > 0:
                last[0] = time.time()
                print(f"  {done / 1e6:7.0f} / {total / 1e6:.0f} MB", flush=True)

        partial = archive.with_name(archive.name + ".part")  # so an interrupted download is never mistaken for a finished one
        urllib.request.urlretrieve(DATA_URL, partial, hook)
        partial.rename(archive)
    print("Verifying checksum...")
    if sha256_of(archive) != DATA_SHA256:
        archive.unlink()
        raise RuntimeError("Downloaded archive is corrupted (checksum mismatch). It was deleted; run the command again.")
    print("Extracting...")
    root.mkdir(exist_ok=True)
    with tarfile.open(archive) as tar:
        try:
            tar.extractall(root, filter="data")  # safe extraction (Python >= 3.12 / backports)
        except TypeError:
            tar.extractall(root)
    return root


def list_files(root: Path) -> dict[str, list[tuple[Path, str]]]:
    """Official speaker-independent split: validation_list.txt / testing_list.txt."""
    val = set((root / "validation_list.txt").read_text().split())
    test = set((root / "testing_list.txt").read_text().split())
    splits: dict[str, list[tuple[Path, str]]] = {"train": [], "val": [], "test": []}
    for word_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for f in sorted(word_dir.glob("*.wav")):
            rel = f"{word_dir.name}/{f.name}"
            split = "val" if rel in val else "test" if rel in test else "train"
            splits[split].append((f, word_dir.name))
    return splits


def read_wave(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="int16")
    assert sr == SAMPLE_RATE, f"{path} has sample rate {sr}"
    out = np.zeros(N_SAMPLES, np.int16)
    out[: min(len(x), N_SAMPLES)] = x[:N_SAMPLES]
    return out


def load_waves(paths: list[Path]) -> np.ndarray:
    with ThreadPoolExecutor(8) as pool:
        return np.stack(list(pool.map(read_wave, paths)))


def load_noise(root: Path, rng: np.random.Generator) -> list[np.ndarray]:
    files = sorted((root / "_background_noise_").glob("*.wav"))
    waves = [sf.read(str(f), dtype="float32")[0] for f in files]
    waves = [w if w.ndim == 1 else w.mean(1) for w in waves]
    if not waves:
        print("WARNING: no _background_noise_ folder found; using synthetic white noise.")
        waves = [(0.1 * rng.standard_normal(SAMPLE_RATE * 30)).astype(np.float32)]
    return waves


def crop_noise(waves: list[np.ndarray], split: str, n: int, rng: np.random.Generator) -> np.ndarray:
    lo, hi = NOISE_SPLIT[split]
    out = np.empty((n, N_SAMPLES), np.float32)
    for i in range(n):
        w = waves[rng.integers(len(waves))]
        a, b = int(len(w) * lo), int(len(w) * hi) - N_SAMPLES
        start = int(rng.integers(a, max(a + 1, b)))
        out[i] = w[start : start + N_SAMPLES]
    return out


def build_split(split, items, noise_waves, rng, unknown_ratio):
    """Balance classes: all clips of the 10 words + a subsample of 'unknown' words
    + generated 'silence' clips (random crops of background noise)."""
    targets = [(p, TARGETS.index(w) + 2) for p, w in items if w in TARGETS]
    unknown = [(p, 1) for p, w in items if w not in TARGETS]
    per_class = len(targets) / len(TARGETS)
    n_extra = int(per_class * unknown_ratio)
    rng.shuffle(unknown)
    chosen = targets + unknown[:n_extra]
    print(f"[{split}] loading {len(chosen)} clips + {n_extra} silence clips...", flush=True)
    waves = load_waves([p for p, _ in chosen])
    gain = rng.uniform(0.01, 1.0, size=(n_extra, 1)).astype(np.float32)
    silence = (crop_noise(noise_waves, split, n_extra, rng) * gain * 32767).astype(np.int16)
    x = np.concatenate([waves, silence])
    y = np.array([lab for _, lab in chosen] + [0] * n_extra)
    return torch.from_numpy(x), torch.from_numpy(y).long()


# ----------------------------------------------------------------------- training

def load_my_voice(folder: Path, repeat: int):
    """Your own recordings (made on the app's Record page): folder/<label>/*.wav.

    Every 5th clip of a label (when it has 10+) is held out to measure accuracy on
    your voice; the rest are added to the training set `repeat` times, so a few
    hundred clips are not drowned out by ~30k dataset clips (augmentation makes
    each repeat slightly different).
    Returns ((train_x, train_y), (holdout_x, holdout_y)) as int16 / long tensors.
    """
    if not folder.exists():
        raise SystemExit(f"--my-voice-dir {folder} does not exist.")
    tr_x, tr_y, ho_x, ho_y = [], [], [], []
    for label_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
        if label_dir.name not in LABELS:
            print(f"  skipping '{label_dir.name}' (not one of {LABELS})")
            continue
        files = sorted(label_dir.glob("*.wav"))
        if not files:
            continue
        held = set(files[4::5]) if len(files) >= 10 else set()
        keep = [f for f in files if f not in held]
        y = LABELS.index(label_dir.name)
        tr_x.append(load_waves(keep)); tr_y += [y] * len(keep)
        if held:
            ho_x.append(load_waves(sorted(held))); ho_y += [y] * len(held)
        print(f"  my voice '{label_dir.name}': {len(keep)} train, {len(held)} held out")

    def cat(xs, ys):
        if not xs:
            return torch.zeros(0, N_SAMPLES, dtype=torch.int16), torch.zeros(0, dtype=torch.long)
        return torch.from_numpy(np.concatenate(xs)), torch.tensor(ys, dtype=torch.long)

    train_x, train_y = cat(tr_x, tr_y)
    return (train_x.repeat(repeat, 1), train_y.repeat(repeat)), cat(ho_x, ho_y)


def mix_noise(x: torch.Tensor, noise: torch.Tensor, snr_db) -> torch.Tensor:
    """Add `noise` to `x` so the per-clip signal-to-noise ratio equals snr_db."""
    sig = x.pow(2).mean(1, keepdim=True).clamp_min(1e-10)
    noi = noise.pow(2).mean(1, keepdim=True).clamp_min(1e-10)
    snr = torch.as_tensor(snr_db, dtype=x.dtype, device=x.device)
    return x + torch.sqrt(sig / (noi * 10 ** (snr / 10))) * noise


def augment(x: torch.Tensor, noise_bank: torch.Tensor) -> torch.Tensor:
    """Random time shift (+-100 ms) and background noise at 0-25 dB SNR (80% of clips)."""
    b, dev = x.shape[0], x.device
    shift = torch.randint(-1600, 1601, (b, 1), device=dev)
    idx = torch.arange(N_SAMPLES, device=dev)[None, :] + shift
    valid = (idx >= 0) & (idx < N_SAMPLES)
    x = torch.gather(x, 1, idx.clamp(0, N_SAMPLES - 1)) * valid
    noise = noise_bank[torch.randint(0, len(noise_bank), (b,), device=dev)]
    snr = torch.empty(b, 1, device=dev).uniform_(0, 25)
    noisy = mix_noise(x, noise, snr)
    use = (torch.rand(b, 1, device=dev) < 0.8)
    return torch.where(use, noisy, x)


def time_mask(feats: torch.Tensor, max_width: int = 12) -> torch.Tensor:
    """SpecAugment-style: zero a random block of frames in every clip."""
    b, _, t = feats.shape
    width = torch.randint(0, max_width + 1, (b, 1), device=feats.device)
    start = torch.randint(0, t, (b, 1), device=feats.device)
    pos = torch.arange(t, device=feats.device)[None, :]
    mask = (pos >= start) & (pos < start + width)
    return feats.masked_fill(mask[:, None, :], 0.0)


@torch.no_grad()
def predict(features, model, x_int16, batch_size=1024, noise=None, snr_db=None) -> torch.Tensor:
    model.eval()
    outs = []
    for i in range(0, len(x_int16), batch_size):
        x = x_int16[i : i + batch_size].float() / 32768
        if noise is not None:
            x = mix_noise(x, noise[torch.randint(0, len(noise), (len(x),), device=x.device)], snr_db)
        outs.append(model(features(x)))
    return torch.cat(outs)


def fit(features, model, train_x, train_y, val_x, val_y, noise_bank, *,
        epochs=30, batch_size=256, lr=2e-3, patience=8, log=print):
    """Train and return the model loaded with its best-validation weights."""
    steps = (len(train_x) + batch_size - 1) // batch_size
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    best_acc, best_state, bad = 0.0, None, 0
    history = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(train_x), device=train_x.device)
        total_loss = 0.0
        for i in range(0, len(perm), batch_size):
            idx = perm[i : i + batch_size]
            x = augment(train_x[idx].float() / 32768, noise_bank)
            with torch.no_grad():
                feats = time_mask(features(x))
            loss = loss_fn(model(feats), train_y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total_loss += loss.item() * len(idx)
        val_acc = (predict(features, model, val_x).argmax(1) == val_y).float().mean().item()
        history.append({"epoch": epoch, "loss": total_loss / len(perm), "val_acc": val_acc})
        log(f"epoch {epoch:2d}/{epochs}  loss {total_loss / len(perm):.4f}  "
            f"val_acc {val_acc * 100:5.2f}%  ({time.time() - t0:.1f}s)")
        if val_acc > best_acc:
            best_acc, bad = val_acc, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                log(f"early stopping (no improvement for {patience} epochs)")
                break
    model.load_state_dict(best_state)
    return model, best_acc, history


def evaluate_all(features, model, test_x, test_y, test_noise, labels=LABELS) -> dict:
    """Test accuracy, per-class precision/recall, confusion matrix, accuracy-vs-SNR."""
    k = len(labels)
    pred = predict(features, model, test_x).argmax(1)
    cm = torch.bincount(test_y * k + pred, minlength=k * k).view(k, k)
    diag = cm.diag().float()
    precision = (diag / cm.sum(0).clamp_min(1)).tolist()
    recall = (diag / cm.sum(1).clamp_min(1)).tolist()

    # Noise robustness on real-speech clips only (SNR is meaningless for silence).
    speech = test_y != 0
    sx, sy = test_x[speech], test_y[speech]
    white = torch.randn(2000, N_SAMPLES, device=test_x.device)
    snrs = [-5, 0, 5, 10, 15, 20, 30]
    sweep = {"snr_db": snrs, "white": [], "background": []}
    for snr in snrs:
        for name, bank in (("white", white), ("background", test_noise)):
            acc = (predict(features, model, sx, noise=bank, snr_db=snr).argmax(1) == sy).float().mean().item()
            sweep[name].append(acc)
    return {
        "test_acc": (pred == test_y).float().mean().item(),
        "labels": list(labels),
        "per_class": {lab: {"precision": precision[i], "recall": recall[i]} for i, lab in enumerate(labels)},
        "confusion": cm.tolist(),
        "snr_sweep": sweep,
    }


def save_plots(metrics: dict, stem: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots.")
        return
    labels, cm = metrics["labels"], np.array(metrics["confusion"])
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm / cm.sum(1, keepdims=True).clip(1), cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Confusion matrix (row-normalised)")
    fig.tight_layout(); fig.savefig(f"{stem}_confusion.png", dpi=150); plt.close(fig)

    sw = metrics["snr_sweep"]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sw["snr_db"], [a * 100 for a in sw["white"]], "o-", label="white noise")
    ax.plot(sw["snr_db"], [a * 100 for a in sw["background"]], "s-", label="background noise")
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("accuracy on words (%)"); ax.grid(alpha=0.3)
    ax.set_title("Noise robustness"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{stem}_snr.png", dpi=150); plt.close(fig)


# --------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--arch", choices=["mlp", "cnn"], default="cnn")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--unknown-ratio", type=float, default=1.0,
                    help="size of the _unknown_ and _silence_ classes relative to an average word class")
    ap.add_argument("--my-voice-dir", default=None,
                    help="folder with your own recordings (backend/my_voice, one sub-folder per word)")
    ap.add_argument("--my-voice-repeat", type=int, default=8,
                    help="how many times each of your clips is repeated in the training set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="backend/models/kws_model.pt")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}   arch: {args.arch}")

    root = ensure_dataset(Path(args.data_dir))
    files = list_files(root)
    noise_waves = load_noise(root, rng)
    data = {s: build_split(s, files[s], noise_waves, rng, args.unknown_ratio) for s in ("train", "val", "test")}
    my_holdout = None
    if args.my_voice_dir:
        print(f"Loading your own voice clips from {args.my_voice_dir}")
        (mx, my), my_holdout = load_my_voice(Path(args.my_voice_dir), args.my_voice_repeat)
        if len(mx):
            data["train"] = (torch.cat([data["train"][0], mx]), torch.cat([data["train"][1], my]))
            print(f"added {len(mx)} training clips from your voice")
    train_x, train_y = (t.to(device) for t in data["train"])
    val_x, val_y = (t.to(device) for t in data["val"])
    test_x, test_y = (t.to(device) for t in data["test"])
    noise_train = torch.from_numpy(crop_noise(noise_waves, "train", 3000, rng)).to(device)
    noise_test = torch.from_numpy(crop_noise(noise_waves, "test", 2000, rng)).to(device)
    print(f"train {len(train_x)}  val {len(val_x)}  test {len(test_x)}")

    features = FeatureExtractor().to(device)
    features.fit_stats(train_x.float() / 32768)
    features.eval()
    model = build_model(args.arch, len(LABELS), features.output_shape).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    model, best_val, history = fit(features, model, train_x, train_y, val_x, val_y, noise_train,
                                   epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    metrics = evaluate_all(features, model, test_x, test_y, noise_test)
    metrics.update(best_val_acc=best_val, history=history, arch=args.arch)
    print(f"\nTEST ACCURACY: {metrics['test_acc'] * 100:.2f}%")
    for lab, m in metrics["per_class"].items():
        print(f"  {lab:10s} precision {m['precision'] * 100:5.1f}%  recall {m['recall'] * 100:5.1f}%")

    if my_holdout is not None and len(my_holdout[0]):
        hx, hy = (t.to(device) for t in my_holdout)
        hp = predict(features, model, hx).argmax(1)
        per_word = {}
        for idx in hy.unique().tolist():
            m = hy == idx
            per_word[LABELS[idx]] = {"recall": (hp[m] == idx).float().mean().item(), "n": int(m.sum())}
        metrics["my_voice"] = {"acc": (hp == hy).float().mean().item(), "n": len(hy), "per_word": per_word}
        print(f"\nYOUR VOICE (held-out clips): {metrics['my_voice']['acc'] * 100:.1f}% on {len(hy)} clips")
        for w, m in per_word.items():
            print(f"  {w:10s} recall {m['recall'] * 100:5.1f}%  (n={m['n']})")
        print("  (held-out clips come from the same sessions as your training clips, so this is a bit optimistic; test live too)")

    out = Path(args.out)
    parity_idx = int((test_y != 0).nonzero()[0])
    save_checkpoint(out, arch=args.arch, labels=LABELS, features=features, model=model,
                    metrics=metrics, parity_wave=test_x[parity_idx].float() / 32768)
    out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    save_plots(metrics, out.with_suffix(""))
    print(f"\nSaved checkpoint -> {out}  (plus .metrics.json and plots next to it)")


if __name__ == "__main__":
    main()
    