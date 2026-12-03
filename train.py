"""Train the U-Net mask model on MUSDB18(-HQ).

Examples:
  python train.py --data /path/to/musdb18hq --epochs 30
  python train.py --data /path/to/musdb18hq --epochs 1 --limit 2   # smoke run
  python train.py --data /path/to/musdb18hq --overfit-one          # sanity: memorise 1 track
Loss: L1 between masked mixture magnitude and true stem magnitudes.
Checkpoints go to checkpoints/best.pt (lowest val loss) and last.pt.
"""
import argparse
import json
import random
import time
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import MUSDBDataset
from model import StemSeparatorUNet


def split_training_tracks(root, val_fraction=0.2, seed=42):
    """Hold out whole songs from train; never inspect the official test set."""
    if not 0 < val_fraction < 1:
        raise ValueError("val-fraction must be between 0 and 1")
    tracks = sorted(p for p in (Path(root) / "train").glob("*")
                    if (p / "mixture.wav").is_file())
    if len(tracks) < 2:
        raise ValueError("At least two training songs are required for disjoint validation")
    random.Random(seed).shuffle(tracks)
    count = min(len(tracks) - 1, max(1, round(len(tracks) * val_fraction)))
    return sorted(tracks[count:]), sorted(tracks[:count])


def run_epoch(model, loader, device, opt=None, deadline=float("inf")):
    train = opt is not None
    model.train(train)
    total, n = 0.0, 0
    loss_fn = nn.L1Loss()
    for mix, tgt in loader:
        if time.monotonic() >= deadline:
            break
        mix, tgt = mix.to(device), tgt.to(device)
        with torch.set_grad_enabled(train):
            loss = loss_fn(model.separate_magnitudes(mix), tgt)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
        total += float(loss.detach()) * mix.size(0); n += mix.size(0)
    if n == 0 or (not train and n < len(loader.dataset)):
        return None
    return total / n


def restore_training_state(model, optimizer, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        val = checkpoint.get("val")
    else:
        model.load_state_dict(checkpoint)
        start_epoch, val = 1, None
    best = float(val) if val is not None else float("inf")
    return start_epoch, best, checkpoint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patch-frames", type=int, default=256)
    p.add_argument("--limit", type=int, help="Use only N tracks (smoke runs)")
    p.add_argument("--overfit-one", action="store_true")
    p.add_argument("--out", type=Path, default=Path("checkpoints"))
    p.add_argument("--resume", type=Path, help="Resume model and optimizer from a checkpoint")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-seconds", type=float, default=0, help="Training wall-time budget; 0 is unlimited")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = ("cuda" if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")
    try:
        train_tracks, val_tracks = split_training_tracks(args.data, args.val_fraction, args.seed)
    except ValueError as exc:
        p.error(str(exc))
    if args.limit is not None and args.limit < 1:
        p.error("limit must be positive")
    if args.overfit_one:
        train_tracks = train_tracks[:1]
    elif args.limit:
        train_tracks = train_tracks[:args.limit]
    train_ds = MUSDBDataset(args.data, patch_frames=args.patch_frames, tracks=train_tracks)
    val_ds = MUSDBDataset(args.data, patch_frames=args.patch_frames, patches_per_track=2,
                         tracks=val_tracks, training=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size)

    model = StemSeparatorUNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "split.json").write_text(json.dumps({
        "seed": args.seed, "val_fraction": args.val_fraction,
        "train": [p.name for p in train_tracks],
        "validation": [p.name for p in val_tracks],
    }, indent=2) + "\n")
    print(f"Songs: {len(train_tracks)} training, {len(val_tracks)} validation (test untouched)")
    deadline = time.monotonic() + args.max_seconds if args.max_seconds > 0 else float("inf")
    best = float("inf")
    start_epoch = 1
    if args.resume:
        start_epoch, best, resumed = restore_training_state(
            model, opt, args.resume, device
        )
        previous_config = resumed.get("config", {}) if isinstance(resumed, dict) else {}
        if previous_config:
            previous_data = Path(previous_config["data"]).resolve()
            if previous_data != args.data.resolve():
                p.error("resume checkpoint was trained with a different dataset path")
            if (previous_config.get("seed", args.seed) != args.seed or
                    previous_config.get("val_fraction", args.val_fraction) != args.val_fraction):
                p.error("resume checkpoint uses a different validation split")
        print(f"Resuming at epoch {start_epoch}; previous best val L1 {best:.4f}")
        torch.save({
            "model": model.state_dict(), "optimizer": opt.state_dict(),
            "epoch": start_epoch - 1, "val": best,
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        }, args.out / "best.pt")
    for epoch in range(start_epoch, args.epochs + 1):
        if time.monotonic() >= deadline:
            break
        tr = run_epoch(model, train_dl, device, opt, deadline=deadline - 10)
        va = run_epoch(model, val_dl, device, deadline=deadline)
        print(f"epoch {epoch:3d}  train L1 {tr}  val L1 {va}", flush=True)
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "val": va,
                    "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}},
                   args.out / "last.pt")
        if va is not None and va < best:
            best = va
            torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": epoch, "val": va,
                    "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}},
                       args.out / "best.pt")
    print(f"Done. Best val L1 {best:.4f} -> {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
