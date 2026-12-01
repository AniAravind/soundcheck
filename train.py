"""Train the U-Net mask model on MUSDB18(-HQ).

Examples:
  python train.py --data /path/to/musdb18hq --epochs 30
  python train.py --data /path/to/musdb18hq --epochs 1 --limit 2   # smoke run
  python train.py --data /path/to/musdb18hq --overfit-one          # sanity: memorise 1 track
Loss: L1 between masked mixture magnitude and true stem magnitudes.
Checkpoints go to checkpoints/best.pt (lowest val loss) and last.pt.
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from dataset import MUSDBDataset
from model import StemSeparatorUNet


def run_epoch(model, loader, device, opt=None):
    train = opt is not None
    model.train(train)
    total, n = 0.0, 0
    loss_fn = nn.L1Loss()
    for mix, tgt in loader:
        mix, tgt = mix.to(device), tgt.to(device)
        with torch.set_grad_enabled(train):
            loss = loss_fn(model.separate_magnitudes(mix), tgt)
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
        total += float(loss) * mix.size(0); n += mix.size(0)
    return total / max(n, 1)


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
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    train_ds = MUSDBDataset(args.data, "train", args.patch_frames)
    val_ds = MUSDBDataset(args.data, "test", args.patch_frames, patches_per_track=2)
    if args.overfit_one:
        train_ds = Subset(train_ds, range(len(train_ds.tracks[0:1]) * train_ds.per_track))
    elif args.limit:
        train_ds = Subset(train_ds, range(args.limit * 8))
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size)

    model = StemSeparatorUNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    args.out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_dl, device, opt)
        va = run_epoch(model, val_dl, device)
        print(f"epoch {epoch:3d}  train L1 {tr:.4f}  val L1 {va:.4f}", flush=True)
        torch.save({"model": model.state_dict(), "epoch": epoch, "val": va},
                   args.out / "last.pt")
        if va < best:
            best = va
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": va},
                       args.out / "best.pt")
    print(f"Done. Best val L1 {best:.4f} -> {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
