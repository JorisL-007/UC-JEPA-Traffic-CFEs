import argparse
import re

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import torch
import h5py
from torch.utils.data import Dataset

SNAP_RADIUS_M = 100
POI_BUFFER_M = 100
IN_STEPS, OUT_STEPS = 12, 12
MPH_TO_KMH = 1.609344
UTM_CRS = "EPSG:32611"


DEFAULTS = {
    "motorway": (3, 105), "motorway_link": (1, 60),
    "trunk": (3, 90), "trunk_link": (1, 60),
    "primary": (2, 70), "primary_link": (1, 50),
    "secondary": (2, 60), "secondary_link": (1, 50),
    "tertiary": (1, 50), "tertiary_link": (1, 40),
    "residential": (1, 40), "unclassified": (1, 50),
    "living_street": (1, 20), "service": (1, 30),
}
FALLBACK_DEFAULT = (1, 50)

POI_AMENITIES = ["fuel", "charging_station", "parking", "restaurant"]
POI_NAMES = ["gas_station", "charging_station", "parking", "restaurant"]
STATIC_FEATURE_NAMES = ("lanes", "speed_limit_kmh", "poi")


def first(v):
    # OSMnx can return merged tags in any order.
    return min(v, key=str) if isinstance(v, list) else v


def parse_lanes(v):
    try:
        return int(float(str(first(v)).split(";")[0]))
    except ValueError:
        return None


def parse_maxspeed(v):
    v = first(v)
    m = re.match(r"(\d+(\.\d+)?)\s*(mph)?", str(v).strip())
    if not m:
        return None
    val = float(m.group(1))
    return val * MPH_TO_KMH if m.group(3) == "mph" else val


def _decode(arr):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in arr]


def read_metr_la_h5(path):
    with h5py.File(path, "r") as f:
        if "df" not in f:
            raise ValueError(f"{path}: no 'df' group, so this is not a pandas fixed-format store")
        g = f["df"]
        missing = [k for k in ("axis0", "axis1", "block0_values") if k not in g]
        if missing:
            raise ValueError(f"{path}: missing datasets {missing} in the 'df' group")

        sensors = _decode(g["axis0"][:])
        items = _decode(g["block0_items"][:]) if "block0_items" in g else sensors
        times = pd.to_datetime(g["axis1"][:], unit="ns")
        values = g["block0_values"][:]

    df = pd.DataFrame(values, index=times, columns=items)
    df = df.reindex(columns=sensors)
    print(f"Loaded {path}: {df.shape[0]} timesteps x {df.shape[1]} sensors")
    return df


def build_static_features(locs):
    lats, lons = locs["latitude"], locs["longitude"]
    west, east = lons.min() - 0.01, lons.max() + 0.01
    south, north = lats.min() - 0.01, lats.max() + 0.01
    bbox = (west, south, east, north)

    # Road segments with attributes
    G = ox.graph_from_bbox(bbox=bbox, network_type="drive")
    edges = ox.graph_to_gdfs(G, nodes=False)[["highway", "lanes", "maxspeed", "geometry"]]
    edges = edges.sort_index().reset_index(drop=True).to_crs(UTM_CRS)

    # Snap sensors to the nearest road within SNAP_RADIUS_M
    sensors = gpd.GeoDataFrame(
        locs.reset_index(drop=True), geometry=gpd.points_from_xy(lons, lats), crs="EPSG:4326"
    ).to_crs(UTM_CRS)
    snapped = gpd.sjoin_nearest(
        sensors, edges, how="left", max_distance=SNAP_RADIUS_M
    )
    snapped = snapped.dropna(subset=["index_right"]).sort_values("index_right")
    snapped = snapped.drop_duplicates("sensor_id")
    snapped = snapped.set_index("sensor_id")

    # Road features with class-based imputation
    hw = snapped["highway"].map(first).fillna("unknown")
    lanes = snapped["lanes"].map(parse_lanes)
    speed = snapped["maxspeed"].map(parse_maxspeed)
    imputed = pd.DataFrame({"lanes_imputed": lanes.isna(), "speed_imputed": speed.isna()})

    lane_default = hw.map(lambda h: DEFAULTS.get(h, FALLBACK_DEFAULT)[0])
    speed_default = hw.map(lambda h: DEFAULTS.get(h, FALLBACK_DEFAULT)[1])
    lanes = lanes.fillna(lane_default)
    speed = speed.fillna(speed_default)

    # Total POI count within a buffer around each sensor
    pois = ox.features_from_bbox(bbox=bbox, tags={"amenity": POI_AMENITIES})
    points = pois.loc[pois["amenity"].isin(POI_AMENITIES)].to_crs(UTM_CRS).geometry.centroid
    buffers = snapped.geometry.buffer(POI_BUFFER_M)

    poi = [int(points.intersects(b).sum()) for b in buffers]
    static = pd.DataFrame({"lanes": lanes, "speed_limit_kmh": speed, "poi": poi}, index=snapped.index)
    return static, imputed


def read_static_features(data):
    names = data["static_feature_names"].tolist()
    static = data["static"]
    road_columns = [names.index(name) for name in STATIC_FEATURE_NAMES[:2]]
    if "poi" in names:
        return static[:, road_columns + [names.index("poi")]]

    # Earlier archives store the four categories separately.
    poi_columns = [names.index(name) for name in POI_NAMES]
    return np.column_stack((static[:, road_columns], static[:, poi_columns].sum(axis=1)))


def load_context_archive(data_path, adj_path):
    with np.load(data_path, allow_pickle=False) as data:
        speeds = data["speeds_kmh"].astype(np.float32)
        dynamic = data["dynamic"].astype(np.float32)
        static = read_static_features(data)
        sensor_ids = data["sensor_ids"].astype(str)

    with np.load(adj_path, allow_pickle=False) as graph:
        graph_ids = {sensor: i for i, sensor in enumerate(graph["sensor_ids"].astype(str))}
        try:
            order = [graph_ids[sensor] for sensor in sensor_ids]
        except KeyError as error:
            raise ValueError(f"Missing sensor in graph: {error.args[0]}") from error
        adj = graph["adjacency"][np.ix_(order, order)].astype(np.float32)
    np.fill_diagonal(adj, 0)  # Each predictor adds its own self-loops.
    return speeds, dynamic, static, adj, sensor_ids


def chronological_splits(length):
    train_end = length * 7 // 10
    val_end = length * 8 // 10
    return slice(0, train_end), slice(train_end, val_end), slice(val_end, length)


def build_dynamic_features(time_index, weather_csv):
    t = pd.DatetimeIndex(time_index)
    dow = np.eye(7)[t.day_of_week]
    hour = t.hour + t.minute / 60.0
    hour_sin = np.sin(2 * np.pi * hour / 24)
    hour_cos = np.cos(2 * np.pi * hour / 24)

    w = pd.read_csv(weather_csv, parse_dates=["time"]).set_index("time").sort_index()
    w = w[["temperature", "wind_speed", "precipitation", "humidity"]]
    w = w.reindex(t, method="ffill")

    return np.column_stack([dow, hour_sin, hour_cos, w.to_numpy()]).astype(np.float32)


class METRLAContextDataset(Dataset):
    def __init__(self, speeds_kmh, dynamic, static, in_steps=IN_STEPS, out_steps=OUT_STEPS):
        self.mask = (~np.isnan(speeds_kmh)).astype(np.float32)
        self.speeds = np.nan_to_num(speeds_kmh, nan=0.0).astype(np.float32)
        self.dynamic = dynamic          
        self.static = static.astype(np.float32)  
        self.in_steps, self.out_steps = in_steps, out_steps
        self.T, self.N = speeds_kmh.shape
        self.D = dynamic.shape[1]
        self.S = static.shape[1]

    def __len__(self):
        return self.T - self.in_steps - self.out_steps + 1

    def __getitem__(self, i):
        a = i
        b = i + self.in_steps
        c = b + self.out_steps

        speed_in = self.speeds[a:b, :, None]
        dyn = np.broadcast_to(self.dynamic[a:b, None, :], (self.in_steps, self.N, self.D))
        stat = np.broadcast_to(self.static[None], (self.in_steps, self.N, self.S))
        x = np.concatenate([speed_in, dyn, stat], axis=-1)

        return {
            "x": torch.from_numpy(x),
            "y": torch.from_numpy(self.speeds[b:c]),
            "y_mask": torch.from_numpy(self.mask[b:c]),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", choices=["2012", "2026"], default="2012")
    parser.add_argument("--output", help="Output .npz path")
    args = parser.parse_args()

    ox.settings.log_console = True
    ox.settings.use_cache = True
    ox.settings.cache_folder = "cache"
    if args.snapshot == "2012":
        # The cached historical query uses the September 2012 OSM snapshot.
        ox.settings.overpass_settings += '[date:"2012-09-13T00:00:00Z"]'
        ox.settings.overpass_url = "https://overpass.private.coffee/api"
        ox.settings.overpass_rate_limit = False
        ox.settings.max_query_area_size = 25_000_000
        ox.settings.requests_timeout = 600
        output = args.output or "data/metr_la_context.npz"
    else:
        # The cached 2026 queries use the default OSMnx settings.
        output = args.output or "data/metr_la_context_2026.npz"

    # Inputs
    speeds_mph = read_metr_la_h5("data/METR-LA.h5")
    speeds_mph.columns = speeds_mph.columns.astype(str)

    locs = pd.read_csv("data/graph_sensor_locations.csv")
    locs["sensor_id"] = locs["sensor_id"].astype(str)
    locs = locs.set_index("sensor_id", drop=False)

    # Static features and sensor matching
    static_df, imputed = build_static_features(locs)
    keep = [c for c in speeds_mph.columns if c in static_df.index]
    print(f"Sensors kept after snapping: {len(keep)} of {speeds_mph.shape[1]}")
    print(f"Imputed lanes: {imputed.loc[keep, 'lanes_imputed'].sum()}, "
          f"imputed speed limits: {imputed.loc[keep, 'speed_imputed'].sum()}")

    # Speeds in km/h (zeros are missing readings in METR-LA)
    speeds_kmh = speeds_mph[keep].replace(0, np.nan).to_numpy() * MPH_TO_KMH
    static = static_df.loc[keep].to_numpy()

    # Dynamic features
    dynamic = build_dynamic_features(speeds_mph.index, "data/weather_la_hourly.csv")

    dataset = METRLAContextDataset(speeds_kmh, dynamic, static)
    sample = dataset[0]
    print(len(dataset), "samples")
    print({k: tuple(v.shape) for k, v in sample.items()})

    np.savez_compressed(
        output,
        speeds_kmh=speeds_kmh,
        dynamic=dynamic,
        static=static,
        sensor_ids=np.asarray(keep, dtype=str),
        timestamps=speeds_mph.index.to_numpy(),
        static_feature_names=static_df.columns.to_numpy(dtype=str),
        lanes_imputed=imputed.loc[keep, "lanes_imputed"].to_numpy(),
        speed_imputed=imputed.loc[keep, "speed_imputed"].to_numpy(),
        osm_settings=ox.settings.overpass_settings,
    )
    print(f"Saved {output}")
