"""Waveform -> normalised MFCC features.

Pipeline (a nice ECE recap): framing + Hann window -> FFT -> power spectrum ->
mel filterbank -> log -> DCT -> per-coefficient normalisation.

The mel/log/DCT steps are written out explicitly instead of using
torchaudio.transforms.MFCC. torchaudio's version applies a "top_db" clamp that
can depend on the *batch*, so a clip could get slightly different features at
batch size 1 (serving) than at batch size 128 (training).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchaudio

SAMPLE_RATE = 16_000
N_SAMPLES = 16_000  # every clip is exactly 1 second


def fix_length(wave: torch.Tensor, n: int = N_SAMPLES) -> torch.Tensor:
    """Pad with zeros or trim the last dimension to exactly n samples."""
    length = wave.shape[-1]
    if length == n:
        return wave
    if length > n:
        return wave[..., :n]
    return nn.functional.pad(wave, (0, n - length))


def pick_loudest_window(wave: torch.Tensor, n: int = N_SAMPLES, hop: int = 800) -> torch.Tensor:
    """For a 1-D waveform longer than n samples, return the n-sample window with
    the most energy (so a 2 s recording that contains one spoken word is cropped
    around the word). Shorter clips are padded."""
    if wave.shape[-1] <= n:
        return fix_length(wave, n)
    energy = wave.pow(2)
    csum = torch.cat([torch.zeros(1, dtype=energy.dtype), energy.cumsum(0)])
    starts = torch.arange(0, wave.shape[-1] - n + 1, hop)
    window_energy = csum[starts + n] - csum[starts]
    best = int(starts[window_energy.argmax()])
    return wave[best : best + n]


class FeatureExtractor(nn.Module):
    """(B, 16000) float waveform in [-1, 1] -> (B, n_mfcc, frames) features.

    Normalisation statistics are buffers, so they are saved in (and restored
    from) the checkpoint together with everything else.
    """

    def __init__(self, n_mfcc: int = 40, n_mels: int = 64, n_fft: int = 512,
                 win_length: int = 400, hop_length: int = 160):
        super().__init__()
        self.cfg = dict(n_mfcc=n_mfcc, n_mels=n_mels, n_fft=n_fft,
                        win_length=win_length, hop_length=hop_length)
        self.n_mfcc = n_mfcc
        self.frames = 1 + N_SAMPLES // hop_length  # 101 with the defaults
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=n_fft, win_length=win_length,
            hop_length=hop_length, f_min=20.0, f_max=7600.0, n_mels=n_mels, power=2.0,
        )
        self.register_buffer("dct", torchaudio.functional.create_dct(n_mfcc, n_mels, norm="ortho"))
        self.register_buffer("mean", torch.zeros(n_mfcc, 1))
        self.register_buffer("std", torch.ones(n_mfcc, 1))

    @property
    def output_shape(self) -> tuple[int, int]:
        return (self.n_mfcc, self.frames)

    def raw(self, wave: torch.Tensor) -> torch.Tensor:
        """MFCCs before normalisation (used once to compute mean/std)."""
        # Peak-normalise each clip so microphone gain does not matter.
        peak = wave.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
        wave = wave / peak
        mel = self.mel(wave)                              # (B, n_mels, T)
        logmel = torch.log(mel + 1e-6)
        return torch.matmul(logmel.transpose(1, 2), self.dct).transpose(1, 2)  # (B, n_mfcc, T)

    @torch.no_grad()
    def fit_stats(self, waves: torch.Tensor, batch_size: int = 512) -> None:
        """Compute per-coefficient mean/std over a (N, 16000) float tensor."""
        total = torch.zeros(self.n_mfcc, device=waves.device)
        total_sq = torch.zeros_like(total)
        count = 0
        for i in range(0, waves.shape[0], batch_size):
            feats = self.raw(waves[i : i + batch_size])   # (b, C, T)
            total += feats.sum(dim=(0, 2))
            total_sq += feats.pow(2).sum(dim=(0, 2))
            count += feats.shape[0] * feats.shape[2]
        mean = total / count
        std = (total_sq / count - mean.pow(2)).clamp_min(1e-8).sqrt()
        self.mean.copy_(mean.view(-1, 1))
        self.std.copy_(std.view(-1, 1))

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        return (self.raw(wave) - self.mean) / self.std
