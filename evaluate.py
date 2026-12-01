"""Score separated stems against ground-truth stems with SDR.

  python evaluate.py --truth-dir track/ --est-dir outputs/track/
SDR (dB) = 10*log10( ||truth||^2 / ||truth - estimate||^2 ). Higher is
better; a copy of the mixture and silence are both useful baselines to
beat. Lengths are trimmed to the shorter file, mono, per stem.
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

STEMS = ("vocals", "drums", "bass", "other")


def load(path):
    audio, _ = sf.read(path, always_2d=False)
    return audio.mean(axis=1) if audio.ndim > 1 else audio


def sdr(truth, est):
    n = min(len(truth), len(est))
    truth, est = truth[:n], est[:n]
    noise = np.sum((truth - est) ** 2)
    return float(10 * np.log10(np.sum(truth ** 2) / noise)) if noise > 0 else float("inf")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--truth-dir", type=Path, required=True)
    p.add_argument("--est-dir", type=Path, required=True)
    args = p.parse_args()
    scores = {}
    for stem in STEMS:
        scores[stem] = sdr(load(args.truth_dir / f"{stem}.wav"),
                           load(args.est_dir / f"{stem}.wav"))
        print(f"{stem:8s} SDR {scores[stem]:6.2f} dB")
    print(f"{'mean':8s} SDR {np.mean(list(scores.values())):6.2f} dB")


if __name__ == "__main__":
    main()
