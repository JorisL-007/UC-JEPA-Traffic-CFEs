import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from dataset import (
    IN_STEPS, MPH_TO_KMH, OUT_STEPS,
    build_dynamic_features, build_static_features, read_metr_la_h5,
)
from jepa import TrafficJEPA

SPEEDS_H5 = "data/METR-LA.h5"
ADJ_PKL = "data/adj_mx.pkl"
LOCS_CSV = "data/graph_sensor_locations.csv"
WEATHER_CSV = "data/weather_la_hourly.csv"
OUT_DIR = Path("checkpoints")

BATCH_SIZE = 64
EPOCHS = 100
LR = 1e-3
EMA_START, EMA_END = 0.996, 0.999
SEED = 0
SPAN = IN_STEPS + OUT_STEPS
N_DYNAMIC, N_STATIC = 13, 6


def load_adjacency(path, keep):
    with open(path, "rb") as f:
        sensor_ids, _, adj = pickle.load(f, encoding="latin1")
    sensor_ids = [str(s) for s in sensor_ids]
    pos = {s: i for i, s in enumerate(sensor_ids)}
    order = [s for s in sensor_ids if s in keep]
    idx = [pos[s] for s in order]
    return order, np.asarray(adj, dtype=np.float32)[np.ix_(idx, idx)]


def prepare():
    speeds_mph = read_metr_la_h5(SPEEDS_H5)
    speeds_mph.columns = speeds_mph.columns.astype(str)

    locs = pd.read_csv(LOCS_CSV)
    locs["sensor_id"] = locs["sensor_id"].astype(str)
    locs = locs.set_index("sensor_id", drop=False)

    static_df, _ = build_static_features(locs)
    keep = {c for c in speeds_mph.columns if c in static_df.index}
    order, adj = load_adjacency(ADJ_PKL, keep)

    speeds = speeds_mph[order].replace(0, np.nan).to_numpy() * MPH_TO_KMH
    static = static_df.loc[order].to_numpy(dtype=np.float32)
    dynamic = build_dynamic_features(speeds_mph.index, WEATHER_CSV)

    assert dynamic.shape[1] == N_DYNAMIC, dynamic.shape
    assert static.shape[1] == N_STATIC, static.shape
    print(f"Sensors used: {len(order)} of {speeds_mph.shape[1]}")
    return speeds, dynamic, static, adj, order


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
        dy = np.broadcast_to(dy[:, None, :], (L, N, N_DYNAMIC))
        st = (self.static - self.s["st_mean"]) / self.s["st_std"]
        st = np.broadcast_to(st[None], (L, N, N_STATIC))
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


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUT_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    speeds, dynamic, static, adj, _ = prepare()
    T, N = speeds.shape
    tr_end, va_end = int(0.7 * T), int(0.8 * T)

    def window_starts(a, b):
        return list(range(a, b - SPAN + 1))

    train_starts = window_starts(0, tr_end)
    val_starts = window_starts(tr_end, va_end)
    stats = compute_stats(speeds[:tr_end], dynamic[:tr_end], static)

    train_ds = WindowDataset(speeds, dynamic, static, train_starts, stats)
    val_ds = WindowDataset(speeds, dynamic, static, val_starts, stats)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH_SIZE)
    print(f"Windows: train {len(train_ds)}, val {len(val_ds)}")

    model = TrafficJEPA(torch.from_numpy(adj), in_dim=1 + N_DYNAMIC + N_STATIC, d=64).to(device)
    trainable = list(model.context_encoder.parameters()) + list(model.predictor.parameters())
    opt = torch.optim.AdamW(trainable, lr=LR)

    total_steps = EPOCHS * len(train_dl)
    step, best_val = 0, float("inf")
    log = []

    for epoch in range(1, EPOCHS + 1):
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
                        "val_loss": val_loss, "stats": stats, "sensor_order": None},
                       OUT_DIR / "pretrain_best.pt")

    pd.DataFrame(log).to_csv(OUT_DIR / "pretrain_log.csv", index=False)
    print(f"Best validation latent loss: {best_val:.4f}. Saved to {OUT_DIR / 'pretrain_best.pt'}")


if __name__ == "__main__":
    main()