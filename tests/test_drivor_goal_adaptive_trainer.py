"""Exercise the adaptive rescue trigger and NFT accounting with ragged, interleaved search batches."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from navsim.planning.script import run_training_drivor_goal_nft as train


def labels(safe, positive):
    safe, positive = np.asarray(safe, dtype=bool), np.asarray(positive, dtype=bool)
    out = {key: np.zeros(len(safe)) for key in train.adaptive.SCORE_FIELDS}
    first = np.full((len(safe), 3), np.inf)
    first[~safe, 1] = 2.
    out.update(safe=safe, positive=positive, negative=~safe, first_failure_s=first,
               sim_endpoint_local_xy=np.zeros((len(safe), 2)))
    return out


class AdaptiveTrainerTest(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(seed=0, rescue_strategy="adaptive", rescue_fork_step=7)
        self.slots = np.repeat(np.arange(1, 7), 4)
        # 1,6 all negative; 2 has a safe neutral + negatives; 3 is all safe neutral;
        # 4 has an existing pair; 5 is all positive.
        self.native = labels(
            [0]*4 + [1,0,0,0] + [1]*4 + [1,0,0,0] + [1]*4 + [0]*4,
            [0]*12 + [1,0,0,0] + [1]*4 + [0]*4)
        self.term = torch.arange(len(self.slots)*32, dtype=torch.float32).reshape(-1, 8, 4)
        self.goals = torch.zeros(1, 64, 4)
        self.stats = Counter()

    def extend(self, group):
        return train.extend_unsafe_goals(
            self.args, None, None, None, None, self.goals, self.slots, self.term, self.native,
            "token", group, 1, self.stats, forks=self.term, original_poses=self.term[:, :, :3])

    def test_triggered_rows_and_weights(self):
        def search(old, scene, ego, goals, triggers, forks, targets, poses, gathered, scorer, seed, rnd, token):
            np.testing.assert_array_equal(triggers, [1, 2, 6])
            self.assertEqual(forks.shape, (3, 4, 8, 4))
            self.assertTrue(torch.equal(targets, self.term.reshape(6,4,8,4)[[0,1,5]]))
            self.assertEqual(gathered["first_failure_s"].shape, (3,4,3))
            order = [1, 2, 6, 1, 6, 1, 6, 6, 6]
            modes = ["random1", "directed", "random1", "random2", "random2", "directed",
                     "random2", "random2", "random2"]
            safe = np.zeros((len(order),4), dtype=bool)
            pos = safe.copy()
            safe[[1,3,5],0] = True
            pos[[1,5],0] = True
            return np.repeat(order,4), torch.ones(len(order)*4,8,4), labels(safe.ravel(), pos.ravel()), np.repeat(modes,4)

        with patch.object(train.adaptive, "search_adaptive", side_effect=search):
            slots, targets, scores = self.extend("1-4")
        np.testing.assert_array_equal(np.unique(slots, return_counts=True)[1], [16,8,4,4,4,24])
        self.assertEqual(len(targets), 60)
        packed = train.pack_active_goals(None, None, self.goals[0], slots, targets, scores, self.stats, adaptive_draws=True)
        _, _, packed_slots, _, _, reward, weights, _ = packed
        for slot in (1,2,4):
            for sign in (0,1):
                self.assertAlmostEqual(float(weights[(packed_slots==slot)&(reward==sign)].sum()), 1/6, places=6)
        self.assertEqual(set(packed_slots.tolist()), {1,2,4})
        train.check_rescue_counts(self.stats, "adaptive")
        r = train.rescue_report(self.stats,1,0.,"adaptive")["adaptive_rescue"]
        self.assertEqual(r["draws"],36)
        self.assertEqual(r["early_stop_goals"],2)
        self.assertEqual(r["by_native_outcome"]["all_negative"],
                         dict(trigger_goals=2,draws=32,recovered_goals=1,budget_exhausted_no_positive=1,
                              first_positive_by_extra_budget=dict(plus_4=0,plus_8=0,plus_12=1,plus_16=0,plus_20=0)))
        self.assertEqual(r["by_native_outcome"]["mixed_no_positive"],
                         dict(trigger_goals=1,draws=4,recovered_goals=1,budget_exhausted_no_positive=0,
                              first_positive_by_extra_budget=dict(plus_4=1,plus_8=0,plus_12=0,plus_16=0,plus_20=0)))
        self.assertEqual([r["prefix"][f"plus_{k}"]["goals"] for k in (4,8,12,16,20)], [1,1,2,2,2])
        self.assertAlmostEqual(r["recovered_goal_initial_negative_objective_mass"], (4/14+3/6)/6)
        self.assertAlmostEqual(r["all_recovered_goals_objective_mass"],2/3)

    def test_control_group_never_intervened(self):
        with patch.object(train.adaptive,"search_adaptive",side_effect=AssertionError("unexpected call")):
            slots, targets, scores = self.extend("17-64")
        self.assertIs(targets,self.term)
        self.assertIs(scores,self.native)
        train.pack_active_goals(None,None,self.goals[0],slots,targets,scores,self.stats,adaptive_draws=True)
        train.check_rescue_counts(self.stats, "adaptive")
        self.assertEqual(self.stats[("initial_four","any_negative_no_positive")],3)
        self.assertEqual(self.stats[("rescue","trigger_goals")],0)

    def test_early_stop_and_mode_invariants(self):
        native = labels([1,0,0,0], [0]*4)
        for modes, safe, positive in [
            (["random1"]*4, [1]*4, [1]*4),
            (["directed"]*4, [0]*4, [0]*4),
            (["directed"]*8, [1]*8, [1]*8),
        ]:
            with self.subTest(modes=modes, positive=positive), self.assertRaises(RuntimeError):
                train.record_adaptive(np.zeros(4,int),native,np.zeros(len(modes),int),labels(safe,positive),
                                      modes, Counter(), enabled=True)


if __name__ == "__main__":
    unittest.main()
