"""Attach timestamp-verified expert and simulated slow/fast goals to NAVSIM samples."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


SCHEMA = "p2-expert-slow-fast-no-spacing-v1"


class P2GoalDataset(Dataset):
    """Preserve the wrapped dataset's sampler order and optional third token field."""

    def __init__(self, dataset, archive_path):
        self.dataset = dataset
        with np.load(Path(archive_path), allow_pickle=False) as bank:
            if str(bank["schema"]) != SCHEMA:
                raise ValueError(f"Unexpected P2 target archive: {archive_path}")
            tokens = bank["tokens"].tolist()
            poses, valid, fm_valid = bank["poses"], bank["valid"], bank["fm_valid"]
        n = len(tokens)
        if (poses.shape != (n, 3, 4) or valid.shape != (n, 3) or fm_valid.shape != (n,) or
                poses.dtype != np.float32 or valid.dtype != np.bool_ or fm_valid.dtype != np.bool_ or
                len(set(tokens)) != n or not np.isfinite(poses).all() or (fm_valid & ~valid[:, 0]).any()):
            raise ValueError(f"Invalid P2 target shapes, dtype, tokens or masks in {archive_path}")
        # CacheOnlyDataset exposes tokens directly. Online Dataset indexes its SceneLoader.
        ordered = dataset.tokens if hasattr(dataset, "tokens") else dataset._scene_loader.tokens
        if len(ordered) != len(dataset):
            raise ValueError("Base dataset token order does not cover the dataset")
        lookup = {token: i for i, token in enumerate(tokens)}
        missing = [token for token in ordered if token not in lookup]
        if missing:
            raise ValueError(f"{len(missing)} samples absent from navtrain P2 bank, first: {missing[0]}")
        self.tokens = list(ordered)
        rows = [lookup[token] for token in self.tokens]
        self.poses = torch.from_numpy(poses[rows])
        self.valid = torch.from_numpy(valid[rows])
        self.fm_valid = torch.from_numpy(fm_valid[rows])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        features, targets, *tail = self.dataset[index]
        token = self.tokens[index]
        if ("scenario_token" in features and features["scenario_token"] != token) or (tail and tail != [token]):
            raise ValueError(f"Base sample does not match its indexed token {token}")
        targets = dict(targets, p2_goal_poses=self.poses[index], p2_goal_valid=self.valid[index],
                       p2_fm_valid=self.fm_valid[index])
        return features, targets, *tail
