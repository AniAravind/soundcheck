"""Decode regular MUSDB18 .stem.mp4 files into WAV files for training."""

import argparse
from pathlib import Path

import numpy as np
import stempeg
import soundfile as sf


STEM_NAMES = ("mixture", "drums", "bass", "other", "vocals")


def prepare_musdb(source: Path, output: Path, subset: str = "train,test") -> int:
    source, output = source.resolve(), output.resolve()
    converted = 0

    for split in (item.strip() for item in subset.split(",")):
        if split not in ("train", "test"):
            raise ValueError("subset must contain only train and/or test")
        split_dir = source / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing MUSDB split folder: {split_dir}")

        stem_files = sorted(split_dir.glob("*.stem.mp4"))
        if not stem_files:
            raise FileNotFoundError(f"No .stem.mp4 files found in {split_dir}")

        for stem_file in stem_files:
            stems, sample_rate = stempeg.read_stems(
                str(stem_file), always_3d=True, dtype=np.float32
            )
            if stems.ndim != 3 or stems.shape[0] != 5:
                raise RuntimeError(
                    f"Unexpected stem layout in {stem_file}: {stems.shape}"
                )

            track_dir = output / split / stem_file.name.removesuffix(".stem.mp4")
            track_dir.mkdir(parents=True, exist_ok=True)
            for stem_index, stem_name in enumerate(STEM_NAMES):
                sf.write(
                    track_dir / f"{stem_name}.wav",
                    stems[stem_index],
                    sample_rate,
                    subtype="PCM_24",
                )
            converted += 1
            print(f"Decoded {stem_file.name}")

    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Extracted regular MUSDB18 root")
    parser.add_argument("--output", type=Path, default=Path("musdb18-wav"))
    parser.add_argument("--subset", default="train,test")
    args = parser.parse_args()

    count = prepare_musdb(args.source, args.output, args.subset)
    print(f"Done. Decoded {count} tracks into {args.output.resolve()}")


if __name__ == "__main__":
    main()
