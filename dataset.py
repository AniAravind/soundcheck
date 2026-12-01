"""MUSDB18(-HQ) dataset: mixture spectrogram patches -> stem patches.

Expected layout (the decoded WAV form described in the README):
    <root>/train/<track>/mixture.wav
    <root>/train/<track>/vocals.wav   drums.wav   bass.wav   other.wav
    <root>/test/<track>/...           (same)

Each item is one time-patch of a track:
    mixture magnitude  (1, freq, patch_frames)
    target magnitudes  (4, freq, patch_frames)   in model.STEMS order
"""
from pathlib import Path

import librosa
import numpy as np
import torch
from torch.utils.data import Dataset

from model import STEMS

N_FFT, HOP = 2048, 512


def magnitude(path, n_fft=N_FFT, hop_length=HOP):
    audio, _ = librosa.load(path, sr=44100, mono=True)
    return np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)).astype(np.float32)


class MUSDBDataset(Dataset):
    def __init__(self, root, split="train", patch_frames=256, patches_per_track=8):
        self.tracks = sorted(p for p in (Path(root) / split).glob("*")
                             if (p / "mixture.wav").is_file())
        if not self.tracks:
            raise FileNotFoundError(
                f"No tracks under {Path(root) / split} - expected "
                "<track>/mixture.wav plus one .wav per stem. See README.")
        self.patch, self.per_track = patch_frames, patches_per_track
        self.training = split == "train"
        self._cache = {}

    def __len__(self):
        return len(self.tracks) * self.per_track

    def _load(self, track):
        if track not in self._cache:
            mix = magnitude(track / "mixture.wav")
            tgt = np.stack([magnitude(track / f"{s}.wav") for s in STEMS])
            self._cache[track] = (mix, tgt)
        return self._cache[track]

    def __getitem__(self, idx):
        track = self.tracks[idx % len(self.tracks)]
        mix, tgt = self._load(track)
        frames = mix.shape[1]
        if frames <= self.patch:
            start = 0
            pad = self.patch - frames
            mix = np.pad(mix, ((0, 0), (0, pad)))
            tgt = np.pad(tgt, ((0, 0), (0, 0), (0, pad)))
        elif self.training:
            start = int(np.random.randint(0, frames - self.patch))
        else:  # deterministic centre crop for validation
            start = (frames - self.patch) // 2
        sl = slice(start, start + self.patch)
        return (torch.from_numpy(mix[None, :, sl]),
                torch.from_numpy(tgt[:, :, sl]))
