import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from data.dataset import IN_STEPS, OUT_STEPS, chronological_splits, load_context_archive
from .jepa import TrafficJEPA

OUT_DIR = Path("checkpoints")

BATCH_SIZE = 64
EPOCHS = 100
LR = 1e-3
EMA_START, EMA_END = 0.996, 0.999
SEED = 0
SPAN = IN_STEPS + OUT_STEPS


def training_parser(epochs):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--adj", type=Path, default=Path("data/metr_la_adjacency.npz"))
    parser.add_argument("--output", type=Path, default=OUT_DIR)
    parser.add_argument("--epochs", type=int, default=epochs)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--limit-windows", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def window_starts(split, limit=None):
    return range(split.start, split.stop - SPAN + 1)[:limit]


def compute_stats(speeds_tr, dyn_tr, static):
    return {
        "sp_mean": np.nanmean(speeds_tr),
        "sp_std": max(np.nanstd(speeds_tr), 1e-6),
        "dy_mean": dyn_tr.mean(0),
        "dy_std": np.maximum(dyn_tr.std(0), 1e-6),
        "st_mean": static.mean(0),
        "st_std": np.maximum(static.std(0), 1e-6),
    }


class WindowDataset(Dataset):
    def __init__(self, speeds, dynamic, static, starts, stats):
        self.speeds, self.dynamic, self.static = speeds, dynamic, static
        self.starts, self.s = starts, stats

    def _features(self, a, b):
        L, N = b - a, self.speeds.shape[1]
        sp = (self.speeds[a:b] - self.s["sp_mean"]) / self.s["sp_std"]
        sp = np.nan_to_num(sp, nan=0.0)[..., None]
        dy = (self.dynamic[a:b] - self.s["dy_mean"]) / self.s["dy_std"]
        dy = np.broadcast_to(dy[:, None, :], (L, N, self.dynamic.shape[1]))
        st = (self.static - self.s["st_mean"]) / self.s["st_std"]
        st = np.broadcast_to(st[None], (L, N, self.static.shape[1]))
        return np.concatenate([sp, dy, st], axis=-1).astype(np.float32)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = self.starts[i]
        x_ctx = self._features(s, s + IN_STEPS)
        x_fut = self._features(s + IN_STEPS, s + SPAN)
        return torch.from_numpy(x_ctx), torch.from_numpy(x_fut)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    losses, stds = [], []
    for x_ctx, x_fut in loader:
        x_ctx, x_fut = x_ctx.to(device), x_fut.to(device)
        losses.append(model.latent_loss(x_ctx, x_fut).item())
        z = model.context_encoder(x_ctx)
        stds.append(z.std(dim=1).mean().item())
    return float(np.mean(losses)), float(np.mean(stds))


def main(args):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    speeds, dynamic, static, adj, order = load_context_archive(args.data, args.adj)
    static = static.astype(np.float32)
    train, val, _ = chronological_splits(len(speeds))
    train_starts = window_starts(train, args.limit_windows)
    val_starts = window_starts(val, args.limit_windows)
    stats = compute_stats(speeds[train], dynamic[train], static)

    train_ds = WindowDataset(speeds, dynamic, static, train_starts, stats)
    val_ds = WindowDataset(speeds, dynamic, static, val_starts, stats)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size)
    print(f"Windows: train {len(train_ds)}, val {len(val_ds)}")

    model = TrafficJEPA(torch.from_numpy(adj), in_dim=1 + dynamic.shape[1] + static.shape[1], d=64).to(device)
    trainable = list(model.context_encoder.parameters()) + list(model.predictor.parameters())
    opt = torch.optim.AdamW(trainable, lr=LR)

    total_steps = args.epochs * len(train_dl)
    step, best_val = 0, float("inf")
    log = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running, n_batches = time.time(), 0.0, 0
        for x_ctx, x_fut in train_dl:
            x_ctx, x_fut = x_ctx.to(device), x_fut.to(device)
            loss = model.latent_loss(x_ctx, x_fut)
            opt.zero_grad()
            loss.backward()
            opt.step()

            momentum = EMA_START + (EMA_END - EMA_START) * step / total_steps
            model.ema_update(momentum)
            step += 1
            running += loss.item()
            n_batches += 1

        train_loss = running / n_batches
        val_loss, embed_std = evaluate(model, val_dl, device)
        log.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                    "embed_std": embed_std, "ema_momentum": momentum,
                    "seconds": round(time.time() - t0, 1)})
        print(f"Epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f} | "
              f"embed std {embed_std:.4f} | {log[-1]['seconds']}s")
        if embed_std < 1e-2:
            print("  Warning: embedding spread is near zero, so the encoder may be collapsing.")

        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model": model.state_dict(), "epoch": epoch,
                        "val_loss": val_loss, "stats": {k: torch.as_tensor(v) for k, v in stats.items()},
                        "sensor_order": order.tolist()}, args.output / "pretrain_best.pt")

    pd.DataFrame(log).to_csv(args.output / "pretrain_log.csv", index=False)
    print(f"Best validation latent loss: {best_val:.4f}. Saved to {args.output / 'pretrain_best.pt'}")


if __name__ == "__main__":
    main(training_parser(EPOCHS).parse_args())
