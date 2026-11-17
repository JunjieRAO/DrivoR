"""CUDA-independent process workers for native FM1 candidate PDM scoring on navtest."""
from concurrent.futures import Future, ProcessPoolExecutor
import multiprocessing as mp
import os

import numpy as np
import torch

from navsim.agents.drivoR.fm_nft_runtime import make_reward


_worker_reward = None


def _initialize_worker(metric_cache):
    global _worker_reward
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    _worker_reward = make_reward(metric_cache, 0)


def _score_scene(token, poses):
    return _worker_reward._score_scene(token, poses)


class EvaluationRewardPool:
    """Submit predictions from multiple GPU batches and score independent scenes concurrently."""

    def __init__(self, metric_cache, workers):
        self.pool = None
        self.reward = None
        if workers > 1:
            # A clean server imports CPU simulation dependencies once. It never inherits the
            # training process's CUDA context, process group, model or feature caches.
            mp.set_forkserver_preload(["navsim.agents.drivoR.fm_nft_runtime"])
            self.pool = ProcessPoolExecutor(
                max_workers=workers, mp_context=mp.get_context("forkserver"),
                initializer=_initialize_worker, initargs=(metric_cache,),
            )
        else:
            self.reward = make_reward(metric_cache, 0)

    def submit(self, token, poses):
        poses = np.asarray(poses, dtype=np.float64)
        if self.pool is not None:
            return self.pool.submit(_score_scene, token, poses)
        completed = Future()
        completed.set_result(self.reward._score_scene(token, poses))
        return completed

    def __enter__(self):
        return self

    def __exit__(self, exc, value, traceback):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=exc is not None)
