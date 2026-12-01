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
import soundfile as sf
from torch.utils.data import Dataset

from model import STEMS

N_FFT, HOP = 2048, 512


def magnitude(path, n_fft=N_FFT, hop_length=HOP):
    audio, _ = librosa.load(path, sr=44100, mono=True)
    return np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)).astype(np.float32)


class MUSDBDataset(Dataset):
    def __init__(self, root, split="train", patch_frames=256, patches_per_track=8,
                 tracks=None, training=None):
        self.tracks = (list(tracks) if tracks is not None else
                       sorted(p for p in (Path(root) / split).glob("*")
                              if (p / "mixture.wav").is_file()))
        if not self.tracks:
            raise FileNotFoundError(
                f"No tracks under {Path(root) / split} - expected "
                "<track>/mixture.wav plus one .wav per stem. See README.")
        self.patch, self.per_track = patch_frames, patches_per_track
        self.training = split == "train" if training is None else training
        self._metadata = {}

    def __len__(self):
        return len(self.tracks) * self.per_track

    def _info(self, track):
        if track not in self._metadata:
            infos = [sf.info(track / f"{name}.wav") for name in ("mixture", *STEMS)]
            if any(i.samplerate != 44100 or i.frames != infos[0].frames for i in infos):
                raise ValueError(f"Expected aligned 44.1 kHz WAVs: {track}")
            if infos[0].frames == 0:
                raise ValueError(f"Empty audio: {track}")
            self._metadata[track] = infos[0].frames
        return self._metadata[track]

    def __getitem__(self, idx):
        track = self.tracks[idx % len(self.tracks)]
        frames = self._info(track)
        samples = self.patch * HOP
        last = max(0, frames - samples)
        if self.training:
            start = int(np.random.randint(0, last + 1))
        else:
            # Fixed, evenly spaced validation clips rather than repeated centre crops.
            slot = idx // len(self.tracks)
            start = round(last * (slot + 1) / (self.per_track + 1))

        def read_patch(name):
            audio, _ = sf.read(track / f"{name}.wav", start=start,
                               frames=samples, dtype="float32", always_2d=True)
            audio = audio.mean(axis=1)
            audio = np.pad(audio, (0, max(0, samples - len(audio))))
            return np.abs(librosa.stft(audio, n_fft=N_FFT, hop_length=HOP))[:, :self.patch]

        mix = read_patch("mixture")
        tgt = np.stack([read_patch(stem) for stem in STEMS])
        return torch.from_numpy(mix[None]), torch.from_numpy(tgt)
