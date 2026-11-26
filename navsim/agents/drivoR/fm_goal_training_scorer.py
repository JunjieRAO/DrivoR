"""Keep each training reward thread's native map and geometry objects in that thread."""
from functools import lru_cache
from threading import local

from navsim.agents.drivoR.fm_goal_nft_scoring import FMGoalNFTScorer, StateIndex


class ThreadLocalMetricCache:
    def __init__(self, loader, maxsize=4):
        self._loader = loader
        self._maxsize = maxsize
        self._worker = local()

    def __call__(self, token):
        if not hasattr(self._worker, "lookup"):
            self._worker.lookup = lru_cache(maxsize=self._maxsize)(self._loader)
        return self._worker.lookup(token)

    def cache_clear(self):
        # FMGoalNFTScorer.close joins its pool first. Worker-local references are released
        # with each thread. Also release a local cache created by synchronous scoring.
        if hasattr(self._worker, "lookup"):
            self._worker.lookup.cache_clear()
            del self._worker.lookup


class TrainingFMGoalNFTScorer(FMGoalNFTScorer):
    """Share the token-to-filename index; deserialize MetricCache independently in each worker."""
    def __init__(self, metric_cache, num_workers=0):
        super().__init__(metric_cache, num_workers=num_workers)
        # The official scorer wraps MetricCacheLoader.get_from_token in one shared LRU.
        # Use that underlying deserializer directly so even a warm token gets its own GEOS objects.
        self.load_cache = ThreadLocalMetricCache(self.load_cache.__wrapped__, maxsize=4)

    def _run(self, data):
        labels = super()._run(data)
        if getattr(self, "track_rescue_endpoints", False) and data[0] == "train":
            # Read the same worker's just-completed simulation before processing its next job.
            transform = self.load_cache(data[1]).ego_state.rear_axle.as_matrix()
            end = self.workers.scorer._states[1:, -1, StateIndex.POINT]
            labels["sim_endpoint_local_xy"] = (end-transform[:2, 2]) @ transform[:2, :2]
        return labels
