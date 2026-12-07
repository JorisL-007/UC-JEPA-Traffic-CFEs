from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .jepa import TrafficJEPA
from .train_encoder import IN_STEPS, N_DYNAMIC, N_STATIC, SPAN, WindowDataset, prepare

CKPT_IN = Path("checkpoints/pretrain_best.pt")
OUT_DIR = Path("checkpoints")

BATCH_SIZE = 64
EPOCHS = 50
LR_HEAD = 1e-3
UNFREEZE_ENCODER = True
LR_ENCODER = 1e-4
RUN_TEST = True
SEED = 0


class HeadDataset(Dataset):
    def __init__(self, speeds, dynamic, static, starts, stats):
        self.base = WindowDataset(speeds, dynamic, static, starts, stats)
        self.speeds, self.starts = speeds, starts

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = self.starts[i]
        x_ctx, _ = self.base[i]
        y = self.speeds[s + IN_STEPS : s + SPAN].astype(np.float32)
        return x_ctx, torch.from_numpy(y)


def predict_kmh(model, x_ctx, stats, grad_encoder):
    if grad_encoder:
        z = model.predictor(model.context_encoder(x_ctx))
    else:
        with torch.no_grad():
            z = model.predictor(model.context_encoder(x_ctx))
    pred_norm = model.speed_head(z).transpose(1, 2)
    return pred_norm * float(stats["sp_std"]) + float(stats["sp_mean"])


def masked_mae(pred, y):
    mask = ~torch.isnan(y)
    err = (pred - torch.nan_to_num(y)).abs() * mask
    return err.sum() / mask.sum().clamp(min=1)


@torch.no_grad()
def collect(model, loader, stats, device):
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        p = predict_kmh(model, x.to(device), stats, grad_encoder=False)
        preds.append(p.cpu().numpy())
        targets.append(y.numpy())
    return np.concatenate(preds), np.concatenate(targets)


def metrics(pred, true):
    m = ~np.isnan(true)
    p, t = pred[m], true[m]
    e = t - p
    return {
        "RMSE": float(np.sqrt(np.mean(e ** 2))),
        "MAE": float(np.mean(np.abs(e))),
        "Accuracy": float(1 - np.linalg.norm(e) / np.linalg.norm(t)),
        "R2": float(1 - np.sum(e ** 2) / np.sum((t - t.mean()) ** 2)),
        "VAR": float(1 - np.var(e) / np.var(t)),
    }


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUT_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    speeds, dynamic, static, adj, order = prepare()
    T, N = speeds.shape
    tr_end, va_end = int(0.7 * T), int(0.8 * T)

    ckpt = torch.load(CKPT_IN, map_location=device, weights_only=False)
    stats = ckpt["stats"]
    if ckpt.get("sensor_order") is not None and list(ckpt["sensor_order"]) != list(order):
        raise ValueError("Sensor order in the checkpoint does not match the current data.")

    def starts(a, b):
        return list(range(a, b - SPAN + 1))

    train_dl = DataLoader(
        HeadDataset(speeds, dynamic, static, starts(0, tr_end), stats),
        batch_size=BATCH_SIZE, shuffle=True, drop_last=True,
    )
    val_dl = DataLoader(
        HeadDataset(speeds, dynamic, static, starts(tr_end, va_end), stats),
        batch_size=BATCH_SIZE,
    )
    test_dl = DataLoader(
        HeadDataset(speeds, dynamic, static, starts(va_end, T), stats),
        batch_size=BATCH_SIZE,
    ) if RUN_TEST else None

    model = TrafficJEPA(torch.from_numpy(adj), in_dim=1 + N_DYNAMIC + N_STATIC, d=64)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    for p in model.parameters():
        p.requires_grad_(False)
    head_params = list(model.speed_head.parameters())
    for p in head_params:
        p.requires_grad_(True)

    groups = [{"params": head_params, "lr": LR_HEAD}]
    if UNFREEZE_ENCODER:
        enc_params = list(model.context_encoder.parameters()) + list(model.predictor.parameters())
        for p in enc_params:
            p.requires_grad_(True)
        groups.append({"params": enc_params, "lr": LR_ENCODER})
    opt = torch.optim.AdamW(groups)

    best_val, log = float("inf"), []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running, n_batches = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            pred = predict_kmh(model, x, stats, grad_encoder=UNFREEZE_ENCODER)
            loss = masked_mae(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()
            n_batches += 1

        pv, tv = collect(model, val_dl, stats, device)
        val_mae = metrics(pv, tv)["MAE"]
        train_mae = running / n_batches
        log.append({"epoch": epoch, "train_mae_kmh": train_mae, "val_mae_kmh": val_mae})
        print(f"Epoch {epoch:3d} | train MAE {train_mae:.3f} km/h | val MAE {val_mae:.3f} km/h")

        if val_mae < best_val:
            best_val = val_mae
            torch.save({"model": model.state_dict(), "stats": stats, "sensor_order": order,
                        "epoch": epoch, "val_mae": val_mae}, OUT_DIR / "head_best.pt")

    pd.DataFrame(log).to_csv(OUT_DIR / "head_log.csv", index=False)
    print(f"Best validation MAE: {best_val:.3f} km/h. Saved to {OUT_DIR / 'head_best.pt'}")

    if RUN_TEST:
        best = torch.load(OUT_DIR / "head_best.pt", map_location=device, weights_only=False)
        model.load_state_dict(best["model"])
        pt, tt = collect(model, test_dl, stats, device)

        rows = {"all steps": metrics(pt, tt)}
        for h in range(OUT_STEPS_FOR_TABLE := pt.shape[1]):
            rows[f"step {h + 1} ({5 * (h + 1)} min)"] = metrics(pt[:, h], tt[:, h])
        table = pd.DataFrame(rows).T
        table.to_csv(OUT_DIR / "test_metrics.csv")
        print("\nTest metrics (km/h, observed entries only):")
        print(table.round(4).to_string())


if __name__ == "__main__":
    main()