from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from data.dataset import chronological_splits, load_context_archive
from .jepa import TrafficJEPA
from .train_encoder import IN_STEPS, SPAN, WindowDataset, training_parser, window_starts

CKPT_IN = Path("checkpoints/pretrain_best.pt")
EPOCHS = 50
LR_HEAD = 1e-3
UNFREEZE_ENCODER = True
LR_ENCODER = 1e-4
SEED = 0


class HeadDataset(Dataset):
    def __init__(self, speeds, dynamic, static, starts, stats):
        self.base = WindowDataset(speeds, dynamic, static, starts, stats)
        self.speeds, self.starts = speeds, starts

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = self.starts[i]
        x_ctx = self.base._features(s, s + IN_STEPS)
        y = self.speeds[s + IN_STEPS : s + SPAN].astype(np.float32)
        return torch.from_numpy(x_ctx), torch.from_numpy(y)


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


def load_jepa_model(checkpoint, dynamic, static, adj, order):
    if checkpoint["sensor_order"] != order.tolist():
        raise ValueError("Sensor order in the checkpoint does not match the current data.")
    state = checkpoint["model"]
    out_steps, width = state["speed_head.weight"].shape
    model = TrafficJEPA(torch.from_numpy(adj), in_dim=1 + dynamic.shape[1] + static.shape[1],
                        d=width, out_steps=out_steps)
    if not torch.equal(state["context_encoder.gcn.a_hat"], model.context_encoder.gcn.a_hat):
        raise ValueError("The checkpoint graph must match the dataset sensor graph")
    model.load_state_dict(state)
    stats = {k: v.numpy() for k, v in checkpoint["stats"].items()}
    return model, stats


def main(args):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    speeds, dynamic, static, adj, order = load_context_archive(args.data, args.adj)
    static = static.astype(np.float32)
    train, val, test = chronological_splits(len(speeds))

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model, stats = load_jepa_model(ckpt, dynamic, static, adj, order)

    train_dl = DataLoader(
        HeadDataset(speeds, dynamic, static, window_starts(train, args.limit_windows), stats),
        batch_size=args.batch_size, shuffle=True, drop_last=True,
    )
    val_dl = DataLoader(
        HeadDataset(speeds, dynamic, static, window_starts(val, args.limit_windows), stats),
        batch_size=args.batch_size,
    )
    test_dl = DataLoader(
        HeadDataset(speeds, dynamic, static, window_starts(test, args.limit_windows), stats),
        batch_size=args.batch_size,
    ) if not args.skip_test else None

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
    for epoch in range(1, args.epochs + 1):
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
        validation = metrics(pv, tv)
        val_mae = validation["MAE"]
        train_mae = running / n_batches
        log.append({"epoch": epoch, "train_mae_kmh": train_mae, "val_mae_kmh": val_mae,
                    "val_rmse_kmh": validation["RMSE"], "val_accuracy": validation["Accuracy"]})
        print(f"Epoch {epoch:3d} | train MAE {train_mae:.3f} km/h | val MAE {val_mae:.3f} km/h")

        if val_mae < best_val:
            best_val = val_mae
            torch.save({"model": model.state_dict(), "stats": ckpt["stats"], "sensor_order": order.tolist(),
                        "epoch": epoch, "val_mae": val_mae, "val_rmse": validation["RMSE"],
                        "val_accuracy": validation["Accuracy"]}, args.output / "head_best.pt")

    pd.DataFrame(log).to_csv(args.output / "head_log.csv", index=False)
    print(f"Best validation MAE: {best_val:.3f} km/h. Saved to {args.output / 'head_best.pt'}")

    if test_dl is not None:
        best = torch.load(args.output / "head_best.pt", map_location=device, weights_only=True)
        model.load_state_dict(best["model"])
        pt, tt = collect(model, test_dl, stats, device)

        rows = {"all steps": metrics(pt, tt)}
        for h in range(pt.shape[1]):
            rows[f"step {h + 1} ({5 * (h + 1)} min)"] = metrics(pt[:, h], tt[:, h])
        table = pd.DataFrame(rows).T
        table.to_csv(args.output / "test_metrics.csv")
        print("\nTest metrics (km/h, observed entries only):")
        print(table.round(4).to_string())


if __name__ == "__main__":
    parser = training_parser(EPOCHS)
    parser.add_argument("--checkpoint", type=Path, default=CKPT_IN)
    parser.add_argument("--skip-test", action="store_true", help="Save the best validation checkpoint without testing")
    main(parser.parse_args())
