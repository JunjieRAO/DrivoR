from collections import Counter
from itertools import islice
import random
import unittest

from navsim.agents.drivoR.fm_goal_scene_sampling import bucket_batches, scene_token_record, shuffled_scene_rounds


class SceneSamplingTest(unittest.TestCase):
    def test_every_pass_and_rollover_conserves_scenes(self):
        for pool_size in range(1, 16):
            pool = list(range(pool_size))
            for quota in range(1, pool_size + 1):
                with self.subTest(pool_size=pool_size, quota=quota):
                    batches = list(islice(bucket_batches(pool, quota, random.Random(7)), 61))
                    for batch in batches:
                        self.assertEqual(len(set(batch)), quota)
                    stream = [token for batch in batches for token in batch]
                    for start in range(0, len(stream) - pool_size + 1, pool_size):
                        self.assertCountEqual(stream[start:start + pool_size], pool)
                    self.assertEqual(len(set(stream)), min(len(stream), pool_size))

    def test_exact_resume_with_separate_bucket_rng_and_rank_schedules(self):
        groups = ("0", "1-4", "5-16", "17-64")
        quotas = (2, 4, 5, 7)
        pools = {g: [f"{g}/{n}" for n in range(size)] for g, size in zip(groups, (5, 12, 21, 30))}
        training_rng = random.getstate()
        schedule = list(islice(shuffled_scene_rounds(pools, groups, quotas, 41), 100))
        for completed in (0, 1, 25, 40, 50, 99, 100):
            resumed = shuffled_scene_rounds(pools, groups, quotas, 41, completed=completed)
            self.assertEqual(list(islice(resumed, 100 - completed)), schedule[completed:])
        self.assertEqual(training_rng, random.getstate())
        self.assertNotEqual(schedule[0], next(shuffled_scene_rounds(pools, groups, quotas, 42)))
        counts = {g: Counter() for g in groups}
        for round_id, selected in enumerate(schedule, 1):
            self.assertEqual(len({token for token, _ in selected}), sum(quotas))
            self.assertEqual(Counter(g for _, g in selected), dict(zip(groups, quotas)))
            for token, g in selected:
                counts[g][token] += 1
            for g, quota in zip(groups, quotas):
                visits = [counts[g][token] for token in pools[g]]
                self.assertEqual(len(counts[g]), min(len(pools[g]), round_id * quota))
                self.assertLessEqual(max(visits) - min(visits), 1)

    def test_zero_quota_and_impossible_quota(self):
        self.assertEqual(list(islice(bucket_batches([], 0, random.Random(2)), 3)), [[], [], []])
        with self.assertRaises(ValueError):
            next(bucket_batches(["a"], 2, random.Random(2)))

    def test_exact_active_tokens_across_ranks_and_rejection_of_wrong_ids(self):
        selected = [("initial-mixed", "0"), ("inactive", "1-4"), ("rescued-mixed", "1-4"), ("replay-only", "0")]
        counts = {"0": Counter(scenes=2, active_scenes=1), "1-4": Counter(scenes=2, active_scenes=1)}
        logged = scene_token_record(selected, [["rescued-mixed", "initial-mixed"], []], counts)
        self.assertEqual(logged["0"], {"scheduled": ["initial-mixed", "replay-only"], "active": ["initial-mixed"]})
        self.assertEqual(logged["1-4"], {"scheduled": ["inactive", "rescued-mixed"], "active": ["rescued-mixed"]})
        for broken in ([["initial-mixed"], []], [["initial-mixed"], ["rescued-mixed"]],
                       [["initial-mixed", "initial-mixed", "rescued-mixed"], []]):
            with self.assertRaises(RuntimeError):
                scene_token_record(selected, broken, counts)
        with self.assertRaises(RuntimeError):
            scene_token_record([*selected, selected[0]], [[], []], counts)
