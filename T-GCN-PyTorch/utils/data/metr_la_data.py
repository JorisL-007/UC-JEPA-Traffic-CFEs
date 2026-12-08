import numpy as np
import pytorch_lightning as pl
from torch.utils.data import DataLoader

from data.dataset import METRLAContextDataset, STATIC_FEATURE_NAMES, chronological_splits, load_context_archive


class METRLADataModule(pl.LightningDataModule):
    def __init__(self, data_path, adj_path, batch_size=32, seq_len=12, pre_len=12, shuffle_train=False):
        super().__init__()
        self.batch_size = batch_size
        self.shuffle_train = shuffle_train
        speeds, dynamic, self.static, self.adj, self.sensor_ids = load_context_archive(data_path, adj_path)
        self.static_feature_names = list(STATIC_FEATURE_NAMES)
        static = self.static.astype(np.float32)

        self.num_features = 1 + dynamic.shape[1] + static.shape[1]
        splits = chronological_splits(len(speeds))
        if min(split.stop - split.start for split in splits) < seq_len + pre_len:
            raise ValueError("Every split must contain at least one full forecast window")

        self.feat_max_val = float(np.nanmax(speeds[splits[0]]))
        if not np.isfinite(self.feat_max_val) or self.feat_max_val <= 0:
            raise ValueError("The training split needs observed speeds above zero")
        self.dynamic_scale = np.abs(dynamic[splits[0]]).max(axis=0)
        self.static_scale = np.abs(static).max(axis=0)
        self.dynamic_scale[self.dynamic_scale == 0] = 1
        self.static_scale[self.static_scale == 0] = 1
        static = static / self.static_scale

        self.train_dataset, self.val_dataset, self.test_dataset = [
            METRLAContextDataset(
                speeds[split] / self.feat_max_val,
                dynamic[split] / self.dynamic_scale,
                static,
                seq_len,
                pre_len,
            )
            for split in splits
        ]

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=self.shuffle_train)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size)
