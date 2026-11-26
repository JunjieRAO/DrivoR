from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from navsim.agents.drivoR import fm_goal_adaptive_rescue as adaptive


class AdaptiveRescueTest(unittest.TestCase):
    def setUp(self):
        self.gen = SimpleNamespace(delta_std=torch.tensor([1.46, .59]), decode_candidates=lambda end, ego: end[..., :3])
        self.pose = np.zeros((8, 3), dtype=np.float32)
        self.pose[:, 0] = np.arange(1, 9)
        self.z = np.zeros((8, 4), dtype=np.float32)
        self.goal = np.array([8., 1.2, 1., 0.], dtype=np.float32)

    def labels(self, n, *, safe=False, positive=False):
        s = np.full(n, safe, bool)
        return dict(safe=s, negative=~s, positive=np.full(n, positive), pdm=np.full(n, .5), ep=np.ones(n),
                    comfort=np.ones(n), plan_goal_error_m=np.full(n, 1.2), sim_goal_error_m=np.full(n, 1.2),
                    plan_goal_heading_error_deg=np.zeros(n), goal_progress_m=np.full(n, 8.),
                    first_failure_s=np.tile([np.inf, np.inf if safe else 1.4, np.inf], (n, 1)),
                    sim_endpoint_local_xy=np.tile([8., 0.], (n, 1)))

    def run_search(self, safe_parents, reward, vector=None):
        n = len(safe_parents)
        slots = np.arange(n)
        forks = torch.arange(n*4*32, dtype=torch.float32).reshape(n, 4, 8, 4) / 10000.
        poses = torch.from_numpy(np.tile(self.pose, (n, 4, 1, 1)))
        forks[:, :, :, :3] += poses
        states = [self.labels(4) for _ in slots]
        for i, count in enumerate(safe_parents):
            state = states[i]
            state["safe"][:count] = True
            state["negative"][:count] = False
            state["first_failure_s"][:count] = np.inf
        initial = {k: np.stack([s[k] for s in states]) for k in adaptive.SCORE_FIELDS}
        goals = torch.from_numpy(np.tile(self.goal, (1, 64, 1)))
        step = lambda gen, scene, ego, raw, z, fork_step: z
        if vector is None:
            vector = np.zeros((20, 8, 4), dtype=np.float32)
            vector[:, :, 3] = np.arange(1, 21)[:, None]*.05

        def directions(seed, rnd, tok, ids, *unused):
            return np.tile(np.arange(20)%4, (len(ids), 1)), np.tile(vector, (len(ids), 1, 1, 1))

        scheduler = SimpleNamespace(sigmas=torch.arange(8, dtype=torch.float32)*0.)
        with patch.object(adaptive.planning, "_scheduler", return_value=scheduler), \
             patch.object(adaptive.planning, "advance_suffix", step), \
             patch.object(adaptive, "_random_schedule", directions):
            return adaptive.search_adaptive(self.gen, torch.zeros(1, 4), torch.zeros(1, 12), goals, slots, forks,
                                            forks, poses, initial, reward, 0, 1, "test-token")

    def test_switches_from_all_negative_to_safe_near_miss_and_stops_at_first_positive_batch(self):
        # Slot 0 first becomes safe in batch two; slot 1 has a near miss at time zero.
        # A third slot never succeeds and must consume exactly five batches.
        batches = 0

        def score(tokens, proposals, goals, slot_ids):
            nonlocal batches
            batches += 1
            results = []
            for ids in slot_ids:
                r = self.labels(len(ids))
                cond = ((ids == 0) & (batches >= 2)) | (ids == 1)
                r["safe"] = cond
                r["negative"] = ~cond
                r["positive"] = ((ids == 0) & (batches == 3)) | (ids == 1)
                results.append(r)
            return results
        ids, ends, score, mode = self.run_search([0, 1, 0], SimpleNamespace(score=score))
        self.assertEqual(ends.shape[0], len(ids))
        self.assertEqual(np.asarray(mode)[ids == 0].tolist(), ["random1"]*4+["random2"]*4+["directed"]*4)
        self.assertEqual(np.asarray(mode)[ids == 1].tolist(), ["directed"]*4)
        self.assertEqual(np.asarray(mode)[ids == 2].tolist(), ["random1"]*4+["random2"]*16)
        self.assertEqual(int(score["positive"][ids == 2].sum()), 0)
        self.assertGreater(int(score["positive"][ids == 1].sum()), 0)

    def test_null_branches_reuse_observed_terminal_and_label(self):
        def fail(*args):
            raise AssertionError("A null branch must retain the observed rollout")
        ids, ends, scores, mode = self.run_search([0], SimpleNamespace(score=fail),
                                                  vector=np.zeros((20, 8, 4), dtype=np.float32))
        self.assertEqual(len(ids), 20)
        self.assertTrue(torch.equal(ends[:4], ends[-4:]))
        self.assertTrue(scores["negative"].all())
        self.assertFalse(scores["safe"].any())
        self.assertEqual(mode.count("random2"), 16)

    def test_random_stream_uses_the_e5_pairs_and_four_fresh_pairs(self):
        seeds = (7, 8)
        slots = np.array([17, 21])
        poses = np.tile(self.pose, (2, 4, 1, 1))
        failures = np.tile([np.inf, 2., np.inf], (2, 4, 1))
        args = ("test-token", slots, poses, failures, np.zeros(3), np.ones(2))
        parents, vectors = adaptive._random_schedule(0, seeds[0], *args)
        for seed, off, take in ((seeds[0], 0, 6), (seeds[1], 12, 4)):
            ref, _, delta = adaptive.planning.plan_directions(0, seed, *args, strategy="random")
            np.testing.assert_array_equal(parents[:, off:off+take*2], np.repeat(ref[:, :take], 2, axis=1))
            np.testing.assert_array_equal(vectors[:, off:off+take*2:2], delta[:, :take])
            np.testing.assert_array_equal(vectors[:, off+1:off+take*2:2], -delta[:, :take])

    def test_directed_corrects_heading_or_short_execution_or_comfort(self):
        score = {k: v[0] for k, v in self.labels(1, safe=True).items()}
        p = adaptive.Candidate(self.z, self.z, self.pose, score)
        result = adaptive._directed_starts([p], self.goal, 1, np.ones(2), 1.)
        # XY increments summed over all eight points give the requested endpoint shift.
        self.assertAlmostEqual(float(sum(result[0][:, 1])), .6, places=6)
        self.assertAlmostEqual(float(sum(result[1][:, 1])), 1.2, places=6)
        score.update(plan_goal_error_m=.1, goal_progress_m=1., sim_goal_error_m=.6)
        short = adaptive._directed_starts([p], self.goal, 5, np.ones(2), 1.)
        self.assertTrue(all(np.any(z != p.fork) for z in short))
        self.assertTrue(all(np.allclose(z[:, :2].sum(axis=0), 0., atol=1.e-6) for z in short))
        score["goal_progress_m"] = 7.
        # Smoothing a perfectly straight, constant-speed line is a null intervention.
        smoothed = adaptive._directed_starts([p], self.goal, 1, np.ones(2), 1.)
        self.assertTrue(all(np.array_equal(z, p.fork) for z in smoothed))
