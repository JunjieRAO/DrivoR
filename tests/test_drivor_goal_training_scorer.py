"""Check training metric-cache ownership using ordinary Python objects in place of native geometry."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gc
from threading import Barrier, Event, Lock, get_ident
from types import SimpleNamespace
import weakref

import numpy as np
import pytest

from navsim.agents.drivoR import fm_goal_nft_scoring as original
from navsim.agents.drivoR.fm_goal_training_scorer import ThreadLocalMetricCache, TrainingFMGoalNFTScorer


class DeserializedScene:
    def __init__(self, token):
        self.token = token
        self.owner = get_ident()
        self.geometry = object()


def test_lru_recency_distinct_tokens_and_clear_current_thread():
    calls = Counter()
    def load(token):
        calls[token] += 1
        return DeserializedScene(token)

    cache = ThreadLocalMetricCache(load, maxsize=2)
    a, b = cache("a"), cache("b")
    assert cache("a") is a
    c = cache("c")  # b was least recently used; a was touched after b.
    assert c is not a and c is not b
    assert cache("a") is a and cache("b") is not b
    assert dict(calls) == {"a": 1, "b": 2, "c": 1}
    cache.cache_clear()
    assert cache("a") is not a and calls["a"] == 2


def test_workers_unpack_same_token_separately_and_reuse_only_their_own_lru():
    lock = Lock()
    calls = Counter()
    def load(token):
        with lock:
            calls[get_ident(), token] += 1
        return DeserializedScene(token)

    cache = ThreadLocalMetricCache(load, maxsize=4)
    sync = Barrier(2, timeout=10)
    def owner(clear_mine):
        value = cache("same")
        assert value.owner == get_ident() and cache("same") is value
        sync.wait()
        if clear_mine:
            cache.cache_clear()
        sync.wait()
        again = cache("same")
        return value, again

    with ThreadPoolExecutor(max_workers=2) as pool:
        (first, first_again), (second, second_again) = pool.map(owner, [True, False])
    assert first.owner != second.owner and first is not second
    assert first.geometry is not second.geometry
    assert first_again is not first and first_again.owner == first.owner
    assert second_again is second
    assert calls == {(first.owner, "same"): 2, (second.owner, "same"): 1}


@pytest.mark.parametrize("workers", [0, 1, 2])
def test_training_scorer_preserves_score_order_and_releases_all_worker_scenes_on_close(monkeypatch, workers):
    refs = []
    lock = Lock()
    def load(token):
        obj = DeserializedScene(token)
        with lock:
            refs.append(weakref.ref(obj))
        return obj

    def fake_native_init(self, metric_cache, num_workers=0):
        self.config = SimpleNamespace(scorer="scorer", simulator="simulator")
        self.pose_sampling = "pose-grid"
        self.cache = SimpleNamespace(get_from_token=load)

    def instantiate(config):
        return SimpleNamespace(proposal_sampling=SimpleNamespace(time_horizon=4.), config=config)

    done_order = []
    both = Barrier(2, timeout=10) if workers == 2 else None
    second_completed = Event()
    def real_score(scene, plans, goals, slots, simulator, scorer, sampling, safety_only):
        number = int(plans[0, 0, 0])
        assert scene.owner == get_ident() and len(plans) == len(slots)
        assert simulator.config == "simulator" and scorer.config == "scorer" and sampling == "pose-grid"
        if both is not None and number in (0, 1):
            both.wait()
            if number == 0:
                assert second_completed.wait(10)
        with lock:
            done_order.append(number)
        if number == 1:
            second_completed.set()
        return dict(order=number, token=scene.token, owner=scene.owner, identity=id(scene),
                    n=len(plans), goal_sum=goals.sum(), safety_only=safety_only)

    monkeypatch.setattr(original.FM1PDMReward, "__init__", fake_native_init)
    monkeypatch.setattr(original, "instantiate", instantiate)
    monkeypatch.setattr(original, "_score", real_score)
    base_run = original.FMGoalNFTScorer._run
    delegated_tokens = []

    def observe_native_run(self, data):
        with lock:
            delegated_tokens.append((data[0], data[1]))
        return base_run(self, data)

    monkeypatch.setattr(original.FMGoalNFTScorer, "_run", observe_native_run)
    assert TrainingFMGoalNFTScorer.score is original.FMGoalNFTScorer.score
    assert TrainingFMGoalNFTScorer.screen is original.FMGoalNFTScorer.screen
    scorer = TrainingFMGoalNFTScorer("fake-index", num_workers=workers)
    try:
        assert isinstance(scorer.load_cache, ThreadLocalMetricCache)
        plans = [np.full((n, 8, 3), i, dtype=np.float32) for i, n in enumerate((128, 4, 16))]
        slots = [np.full(len(p), 17) for p in plans]
        goals = [np.full((64, 4), n) for n in (1, 1, 2)]
        rows = scorer.score(["repeat", "repeat", "other"], plans, goals, slots, safety_only=True)
        assert [r["order"] for r in rows] == [0, 1, 2]
        assert [r["token"] for r in rows] == ["repeat", "repeat", "other"]
        assert [r["n"] for r in rows] == [128, 4, 16]
        assert [r["goal_sum"] for r in rows] == [256, 256, 512]
        assert all(r["safety_only"] for r in rows)
        assert sorted(delegated_tokens) == [("safety", "other"), ("safety", "repeat"), ("safety", "repeat")]
        if workers == 2:
            assert rows[0]["identity"] != rows[1]["identity"] and rows[0]["owner"] != rows[1]["owner"]
            assert done_order.index(1) < done_order.index(0)
        else:
            assert rows[0]["identity"] == rows[1]["identity"] and done_order == [0, 1, 2]
        assert all(ref() is not None for ref in refs)
    finally:
        scorer.close()
    gc.collect()
    assert len(refs) == (3 if workers == 2 else 2)
    assert all(ref() is None for ref in refs)
