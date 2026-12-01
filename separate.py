"""Separate one song into vocals / drums / bass / other.

Two backends:
  demucs  (default) Pretrained htdemucs model. No training needed, so
                    this is what makes the app work tonight.
  custom            Our U-Net from model.py + a checkpoint from train.py.
                    Mono, patch-by-patch, mixture phase for rebuild.

  python separate.py song.wav --output-dir outputs/song
  python separate.py song.wav --backend custom --checkpoint checkpoints/best.pt
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

STEMS = ("vocals", "drums", "bass", "other")


def patch_starts(frames, patch=256, hop=128):
    """Cover all frames, adding a final end-aligned patch when necessary."""
    if frames < 1 or patch < 1 or not 1 <= hop <= patch:
        raise ValueError("Require positive frames/patch and 1 <= hop <= patch")
    last = max(frames - patch, 0)
    starts = list(range(0, last + 1, hop))
    if starts[-1] != last:
        starts.append(last)
    return starts


def separate_demucs(song: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp = output_dir / "_demucs"
    # --segment 6: process 6s chunks, far less RAM than whole-song on CPU
    subprocess.run([sys.executable, "-m", "demucs", "--out", str(tmp),
                    "--name", "htdemucs", "--segment", "6", str(song)],
                   check=True, capture_output=True, text=True)
    found = {}
    for stem in STEMS:
        src = next(tmp.rglob(f"{stem}.wav"), None)
        if src is None:
            raise RuntimeError(f"Demucs did not produce {stem}.wav")
        dst = output_dir / f"{stem}.wav"
        shutil.copyfile(src, dst)
        found[stem] = dst
    shutil.rmtree(tmp, ignore_errors=True)
    return found


def separate_custom(song: Path, output_dir: Path, checkpoint: Path) -> dict:
    import librosa
    import soundfile as sf
    import torch

    from model import StemSeparatorUNet

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = StemSeparatorUNet().to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model.eval()

    audio, sr = librosa.load(song, sr=44100, mono=True)
    stft = librosa.stft(audio, n_fft=2048, hop_length=512)
    mag, phase = np.abs(stft), np.exp(1j * np.angle(stft))
    patch, hop_patch = 256, 128
    masks = np.zeros((len(STEMS),) + mag.shape, dtype=np.float32)
    weight = np.zeros(mag.shape, dtype=np.float32)
    with torch.no_grad():
        for start in patch_starts(mag.shape[1], patch, hop_patch):
            chunk = mag[:, start:start + patch]
            if chunk.shape[1] < patch:
                chunk = np.pad(chunk, ((0, 0), (0, patch - chunk.shape[1])))
            x = torch.from_numpy(chunk[None, None]).to(device)
            m = model(x).cpu().numpy()[0]
            masks[:, :, start:start + patch] += m[:, :, :mag.shape[1] - start]
            weight[:, start:start + patch] += 1
    masks /= np.maximum(weight, 1)[None]
    output_dir.mkdir(parents=True, exist_ok=True)
    found = {}
    for i, stem in enumerate(STEMS):
        est = librosa.istft(masks[i] * mag * phase, hop_length=512, length=len(audio))
        dst = output_dir / f"{stem}.wav"
        sf.write(dst, est, sr)
        found[stem] = dst
    return found


def separate(song, output_dir, backend="demucs", checkpoint=None):
    song, output_dir = Path(song), Path(output_dir)
    if backend == "custom":
        if not checkpoint:
            raise ValueError("--checkpoint is required for the custom backend")
        return separate_custom(song, output_dir, Path(checkpoint))
    return separate_demucs(song, output_dir)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("song", type=Path)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/separated"))
    p.add_argument("--backend", choices=["demucs", "custom"], default="demucs")
    p.add_argument("--checkpoint", type=Path)
    args = p.parse_args()
    found = separate(args.song, args.output_dir, args.backend, args.checkpoint)
    for stem, path in found.items():
        print(f"{stem}: {path}")


if __name__ == "__main__":
    main()
