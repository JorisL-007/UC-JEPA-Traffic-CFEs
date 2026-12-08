import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from deap import algorithms, base, creator, tools

import models
import tasks
from main import ROOT
from utils.data.metr_la_data import METRLADataModule
from data.dataset import IN_STEPS, OUT_STEPS, STATIC_FEATURE_NAMES, chronological_splits, load_context_archive
from jepa.train_encoder import window_starts
from jepa.train_head import HeadDataset, load_jepa_model


OBJECTIVES = ("validity", "proximity", "sparsity", "plausibility")
WEIGHTS = (1.0, 0.2, 0.2, 0.6)

creator.create("CounterfactualFitness", base.Fitness, weights=(-1.0, -1.0, -1.0, -1.0))
creator.create("Counterfactual", list, fitness=creator.CounterfactualFitness)


def calculate_plausibility(cf_profiles, original_samples, k=3):
    distances = np.linalg.norm(cf_profiles[..., None, :] - original_samples, axis=-1)
    closest = np.partition(distances, k - 1, axis=-1)[..., :k]
    return closest.mean(axis=(-1, -2))


def objective_function(predicted, target, delta, plausibility, increase, decrease, preserve, penalty):
    proximity = np.abs(delta).sum(axis=(1, 2))
    violations = np.maximum(-delta[..., increase], 0).sum(axis=(1, 2))
    violations += np.maximum(delta[..., decrease], 0).sum(axis=(1, 2))
    violations += np.abs(delta[..., preserve]).sum(axis=(1, 2))
    sparsity = np.count_nonzero(delta, axis=(1, 2))
    return list(zip(abs(predicted - target), proximity + penalty * violations, sparsity, plausibility))


def apply_static_edits(x, profiles, sensors, channels, scales, centers=0.0):
    modified = x.expand(len(profiles), -1, -1, -1).clone()
    values = torch.as_tensor((profiles.astype(np.float32) - centers) / scales, dtype=x.dtype, device=x.device)
    modified[:, :, sensors[:, None], channels] = values[:, None]
    return modified


def mutate(individual, lower, upper, sigma, integer):
    for i in range(len(individual)):
        if np.random.random() < 0.1:
            value = individual[i] + np.random.normal(0, sigma[i])
            if integer[i]:
                value = round(value)
            individual[i] = float(np.clip(value, lower[i], upper[i]))
    return individual,


def mate(ind1, ind2):
    for i in range(len(ind1)):
        if np.random.random() < 0.5:
            ind1[i], ind2[i] = ind2[i], ind1[i]
    return ind1, ind2


def indices(values, labels, label):
    if len(set(values)) != len(values) or any(value not in labels for value in values):
        raise ValueError(f"Invalid or repeated {label}: {values}")
    return np.asarray([labels.index(value) for value in values], dtype=int)


def load_forecast(kind, checkpoint_path, data_path, adj_path, seq_len, device, split="test"):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if kind == "jepa":
        speeds, dynamic, static, adj, sensor_ids = load_context_archive(data_path, adj_path)
        model, stats = load_jepa_model(checkpoint, dynamic, static, adj, sensor_ids)
        pre_len = model.speed_head.out_features
        if seq_len != IN_STEPS or pre_len != OUT_STEPS:
            raise ValueError("The JEPA trainer uses 12 input and 12 forecast steps")
        train, val, test = chronological_splits(len(speeds))
        starts = window_starts({"train": train, "val": val, "test": test}[split])
        samples = HeadDataset(speeds, dynamic, static.astype(np.float32), starts, stats)
        return SimpleNamespace(samples=samples, static=static, sensor_ids=sensor_ids.tolist(), pre_len=pre_len,
                               predict=model.to(device).eval().forecast, speed_scale=float(stats["sp_std"]),
                               speed_center=float(stats["sp_mean"]), static_scale=stats["st_std"],
                               static_center=stats["st_mean"])

    state = checkpoint["state_dict"]
    pre_len, hidden_dim = state["model.linear.weight"].shape
    dm = METRLADataModule(data_path, adj_path, seq_len=seq_len, pre_len=pre_len)
    if not torch.equal(state["model.adj"], torch.from_numpy(dm.adj)):
        raise ValueError("The checkpoint graph must match the dataset sensor graph")
    checkpoint_features = state["model.tgcn_cell.graph_conv1.weights"].shape[0] - hidden_dim
    if checkpoint_features != dm.num_features:
        raise ValueError("Use a checkpoint trained with the single combined POI feature")
    model = models.TGCN(dm.adj, hidden_dim, num_features=dm.num_features, pre_len=pre_len)
    task = tasks.SupervisedForecastTask(model, **checkpoint["hyper_parameters"])
    task.load_state_dict(state)
    return SimpleNamespace(samples=getattr(dm, f"{split}_dataset"), static=dm.static,
                           sensor_ids=dm.sensor_ids.tolist(), pre_len=pre_len, predict=task.to(device).eval(),
                           speed_scale=task.feat_max_val, speed_center=0.0, static_scale=dm.static_scale,
                           static_center=np.zeros_like(dm.static_scale))


def forecast_input(sample):
    return sample["x"] if isinstance(sample, dict) else sample[0]


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    forecast = load_forecast(getattr(args, "model", "tgcn"), args.checkpoint, args.data,
                             args.adj, args.seq_len, args.device)
    if not 0 <= args.window < len(forecast.samples):
        raise ValueError(f"Window must be between 0 and {len(forecast.samples) - 1}")
    if not np.isfinite([args.target_speed, args.penalty]).all() or args.penalty < 0:
        raise ValueError("Target speed and penalty must be finite, with a nonnegative penalty")
    if args.population < 2 or args.generations < 1:
        raise ValueError("Use at least two individuals and one generation")
    x = forecast_input(forecast.samples[args.window]).unsqueeze(0).to(args.device)
    static = forecast.static
    names = list(STATIC_FEATURE_NAMES)
    with np.load(args.data, allow_pickle=False) as data:
        timestamps = data["timestamps"]
    sensor_ids = forecast.sensor_ids
    target = indices([args.sensor_id], sensor_ids, "target sensor")[0]
    editable_ids = args.mutable_sensors or [args.sensor_id]
    sensors = indices(editable_ids, sensor_ids, "mutable sensors")
    features = args.features or names
    columns = indices(features, names, "mutable features")
    increase = indices(args.increase, features, "increase preferences")
    decrease = indices(args.decrease, features, "decrease preferences")
    preserve = indices(args.prefer_preserve, features, "preservation preferences")
    if np.intersect1d(increase, decrease).size:
        raise ValueError("A feature can have one preferred direction")
    if len(static) < 3:
        raise ValueError("Plausibility requires three reference sensors")

    lower = static[:, columns].min(axis=0)
    upper = static[:, columns].max(axis=0)
    integer = np.array([name != "speed_limit_kmh" for name in features])
    for name, lo, hi in args.bounds:
        col = indices([name], features, "bounded feature")[0]
        lower[col], upper[col] = float(lo), float(hi)
    original = static[np.ix_(sensors, columns)]
    if (not np.isfinite([lower, upper]).all() or (lower < 0).any() or
            (original < lower).any() or (original > upper).any() or
            (lower[integer] != np.rint(lower[integer])).any() or
            (upper[integer] != np.rint(upper[integer])).any()):
        raise ValueError("Bounds must be finite, contain the original values and be integral for counts")
    shape = original.shape
    channels = columns + x.shape[-1] - len(names)
    sensor_tensor = torch.as_tensor(sensors, device=x.device)
    channel_tensor = torch.as_tensor(channels, device=x.device)
    scales = forecast.static_scale[columns]
    centers = forecast.static_center[columns]
    sigma = np.array([3 if name == "lanes" else 30 if name == "speed_limit_kmh" else 5 for name in features])

    def init_individual():
        values = np.random.uniform(lower, upper, size=shape)
        values[:, integer] = np.rint(values[:, integer])
        return creator.Counterfactual(values.ravel().tolist())

    @torch.inference_mode()
    def predict(candidates):
        modified = apply_static_edits(x, candidates, sensor_tensor, channel_tensor, scales, centers)
        return (forecast.predict(modified).mean(dim=1) * forecast.speed_scale + forecast.speed_center).cpu().numpy()

    def score(candidates, predictions):
        profiles = np.repeat(static[sensors][None], len(candidates), axis=0)
        profiles[:, :, columns] = candidates
        plausibility = calculate_plausibility(profiles, static)
        return objective_function(predictions[:, target], args.target_speed, candidates - original,
                                  plausibility, increase, decrease, preserve, args.penalty)

    def evaluate_population(_, individuals):
        individuals = list(individuals)
        if not individuals:
            return []
        candidates = np.asarray(individuals).reshape(-1, *shape)
        return score(candidates, predict(candidates))

    toolbox = base.Toolbox()
    toolbox.register("individual", init_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", lambda individual: evaluate_population(None, [individual])[0])
    toolbox.register("map", evaluate_population)
    toolbox.register("mate", mate)
    toolbox.register("mutate", mutate, lower=np.tile(lower, len(sensors)), upper=np.tile(upper, len(sensors)),
                     sigma=np.tile(sigma, len(sensors)), integer=np.tile(integer, len(sensors)))
    toolbox.register("select", tools.selNSGA2)

    pop = toolbox.population(n=args.population)
    pop[0] = creator.Counterfactual(original.ravel().tolist())
    pop, _ = algorithms.eaMuPlusLambda(pop, toolbox, mu=args.population, lambda_=args.population,
                                        cxpb=0.5, mutpb=0.2, ngen=args.generations, verbose=False)

    def result(candidate, predictions, fitness):
        rows, cols = np.nonzero(candidate != original)
        changes = [{"sensor_id": editable_ids[i], "feature": features[j],
                    "old": float(original[i, j]), "new": float(candidate[i, j])} for i, j in zip(rows, cols)]
        return {"mean_speed_kmh": float(predictions[target]), "changes": changes,
                "objectives": dict(zip(OBJECTIVES, map(float, fitness))),
                "raw_proximity": float(np.abs(candidate - original).sum()),
                "weighted_score": float(np.dot(WEIGHTS, fitness))}

    front = tools.sortNondominated(pop, len(pop), first_front_only=True)[0]
    candidates = np.unique(np.asarray(front), axis=0).reshape(-1, *shape)
    predictions = predict(np.concatenate((original[None], candidates)))
    factual, predictions = predictions[0], predictions[1:]
    fitness = score(candidates, predictions)
    results = [result(candidate, pred, fit) for candidate, pred, fit in zip(candidates, predictions, fitness)]

    def with_network_effect(index):
        if index is None:
            return None
        delta = predictions[index] - factual
        return {**results[index], "network_speed_change_kmh": dict(zip(sensor_ids, map(float, delta)))}

    selected = min(range(len(results)), key=lambda i: results[i]["weighted_score"])
    changed = [i for i, item in enumerate(results) if item["changes"]]
    closest = min(changed, key=lambda i: results[i]["objectives"]["validity"], default=None)
    start = timestamps[chronological_splits(len(timestamps))[-1].start + args.window]
    report = {"config": {**vars(args), "mutable_sensors": editable_ids, "features": features,
                         "bounds": dict(zip(features, np.column_stack((lower, upper)).tolist()))},
              "window_start": str(start), "forecast_start": str(start + np.timedelta64(5 * args.seq_len, "m")),
              "forecast_steps": forecast.pre_len, "factual": result(original, factual, score(original[None], factual[None])[0]),
              "weighted_selection": with_network_effect(selected), "closest_changed": with_network_effect(closest),
              "pareto_front": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, default=str, indent=2) + "\n")
    print(f"Saved {len(results)} Pareto candidates to {args.output}")


def parse_args():
    parser = argparse.ArgumentParser(description="Run the METR-LA NSGA-II counterfactual search")
    parser.add_argument("--model", choices=["tgcn", "jepa"], default="tgcn")
    parser.add_argument("--data", type=Path, default=ROOT / "data/metr_la_context.npz")
    parser.add_argument("--adj", type=Path, default=ROOT / "data/metr_la_adjacency.npz")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sensor-id", required=True)
    parser.add_argument("--window", type=int, required=True, help="Zero-based window in the final 20%")
    parser.add_argument("--target-speed", type=float, required=True, help="Mean forecast target in km/h")
    parser.add_argument("--mutable-sensors", nargs="+")
    parser.add_argument("--features", nargs="+")
    parser.add_argument("--bounds", nargs=3, action="append", default=[], metavar=("FEATURE", "MIN", "MAX"))
    parser.add_argument("--increase", nargs="+", default=[])
    parser.add_argument("--decrease", nargs="+", default=[])
    parser.add_argument("--prefer-preserve", nargs="+", default=[])
    parser.add_argument("--penalty", type=float, default=5.0)
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--seq-len", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
