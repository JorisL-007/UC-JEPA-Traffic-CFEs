# UC-JEPA-Traffic-CFEs

## Input Data

Download the METR-LA data from the following sources and store in 'data/'.
- [METR-LA.h5](https://www.kaggle.com/datasets/annnnguyen/metr-la-dataset)
- [graph_sensor_locations.csv](https://github.com/liyaguang/DCRNN/blob/master/data/sensor_graph/graph_sensor_locations.csv)

## Contextual datasets

The prepared `data/metr_la_context_*.npz` archives combine 2012 METR-LA speeds and weather with the OpenStreetMap snapshots named in each filename.

Each sensor has three static features (`lanes`, `speed_limit_kmh`, and `poi`). `poi` counts the gas stations, charging stations, parking facilities, and restaurants within the sensor's 100 m buffer. The forecaster also sums the four category counts when loading older archives.

## Reproduce the CFE search

Run from the repository root with the dependencies in `requirements.txt` installed. The demo uses the prepared November 2026 archive and the same chronological 70/10/20 split for both predictors. Each model uses 17 input channels made up of speed, 13 time and weather channels, and three static features. The JEPA training scripts are adapted from the pinned `jepa` branch. [Original JEPA trainers](https://github.com/JorisL-007/UC-JEPA-Traffic-CFEs/tree/edce93c6eb398782c5b8186c88979e1570db9133)

Train the demo checkpoints on CUDA. If you already have both checkpoints for this archive, use their paths in the search command.

```bash
archive=data/metr_la_context_25-11-2026.npz
run=runs/cfe_reproduction

python -m jepa.train_encoder --data "$archive" --output "$run/encoder" --device cuda --epochs 150
python -m jepa.train_head --data "$archive" --checkpoint "$run/encoder/pretrain_best.pt" \
  --output "$run/jepa" --epochs 150 --device cuda --skip-test
python T-GCN-PyTorch/main.py --data "$archive" --output "$run/tgcn" \
  --accelerator gpu --shuffle-train --max_epochs 160 --weight_decay 0
```

The search targets a one-hour mean of 104.60736 km/h at sensor `716953`, using test window `3255`. It can edit only the three listed sensors. Each JSON report records the original forecast, the selected edits, and the remaining gap to the target.

```bash
tgcn_checkpoint=$(find "$run/tgcn" -maxdepth 1 -name '*.ckpt' -print -quit)
for model in tgcn jepa; do
  checkpoint=$tgcn_checkpoint
  if [ "$model" = jepa ]; then checkpoint="$run/jepa/head_best.pt"; fi
  for seed in 0 1 2; do
    python T-GCN-PyTorch/generateMultiCF.py --model "$model" --data "$archive" \
      --checkpoint "$checkpoint" --sensor-id 716953 --mutable-sensors 716953 718371 716951 \
      --window 3255 --target-speed 104.60736 --population 320 --generations 2000 \
      --device cuda --seed "$seed" --output "$run/cfe/$model/seed$seed.json"
  done
done
```
