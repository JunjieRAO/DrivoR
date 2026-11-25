"""Independent-resampling rescue: uneven draw counts, qualification and incremental yield."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from navsim.planning.script import run_training_drivor_goal_nft as train


def scores(labels):
    # A safe draw that misses the positive gate has zero loss weight.
    labels = np.asarray(labels, dtype=str)
    positive = labels == "positive"
    safe = labels != "unsafe"
    first_failure = np.full((len(labels), 3), np.inf)
    first_failure[~safe, 2] = 2.
    return dict(positive=positive, negative=~safe, safe=safe, first_failure_s=first_failure,
                pdm=safe.astype(float), ep=np.full(len(labels), .7))


def pack(slots, labels):
    # Unique trajectories let the test check the mapping back to original source rows.
    end_states = torch.arange(len(slots), dtype=torch.float32)[:, None, None].expand(-1, 8, 4).clone()
    bank = torch.arange(64 * 4, dtype=torch.float32).reshape(64, 4)
    stats = Counter()
    result = train.pack_active_goals(torch.zeros(2, 3), torch.zeros(11), bank, slots,
                                     end_states, scores(labels), stats)
    return result, stats


def test_four_and_sixteen_draw_goals_have_equal_total_mass_and_balanced_signs():
    native = ["positive", "unsafe", "neutral", "unsafe"]
    rescued = ["unsafe"] * 16
    for i in (4, 7, 15):
        rescued[i] = "positive"
    for i in (5, 12):
        rescued[i] = "neutral"
    labels = native + rescued + ["unsafe"] * 16 + ["positive"] * 4 + ["neutral", "unsafe"] * 2
    slots = np.repeat([5, 21, 29, 32, 44], [4, 16, 16, 4, 4])
    result, stats = pack(slots, labels)
    _, _, selected_slots, bank, terminal, rewards, weights, masks = result
    kept = [i for i, label in enumerate(labels[:20]) if label != "neutral"]
    assert terminal[:, 0, 0].tolist() == kept
    assert selected_slots.tolist() == slots[kept].tolist()
    assert rewards.bool().tolist() == [labels[i] == "positive" for i in kept]
    assert bank[21, 0].item() == 4 * 21
    assert stats["active_scenes"] == 1 and stats["active_goals"] == 2
    assert stats["sampled_goals"] == 5 and stats["draws"] == 44
    assert stats["all_unsafe_goals"] == 1 and stats["all_safe_goals"] == 1
    assert stats["mixed_no_positive_goals"] == 1
    for slot, npos, nneg in ((5, 1, 2), (21, 3, 11)):
        for sign, count in ((True, npos), (False, nneg)):
            subset = (selected_slots == slot) & (rewards.bool() == sign)
            assert subset.sum().item() == count
            torch.testing.assert_close(weights[subset], torch.full((count,), .25 / count))
    torch.testing.assert_close(masks.sum((1, 2)), torch.ones(len(kept)))
    torch.testing.assert_close(masks[rewards.bool()], torch.full((4, 8, 4), 1/32))
    assert torch.count_nonzero(masks[~rewards.bool(), -1]) == 0  # TTC at 2 s, window ends at 2.5 s.


def test_no_pair_after_rescue_has_no_training_rows():
    slots = np.repeat([5, 21, 32], [4, 16, 16])
    labels = ["positive"] * 4 + ["unsafe"] * 16 + ["unsafe"] * 4 + ["neutral"] * 12
    result, stats = pack(slots, labels)
    assert result is None
    assert stats["active_scenes"] == stats["active_goals"] == 0
    assert stats["all_unsafe_goals"] == stats["all_safe_goals"] == stats["mixed_no_positive_goals"] == 1


@pytest.mark.parametrize("initial_mixed", [False, True])
def test_cumulative_yield_and_new_scene_count_use_positive_gate(initial_mixed):
    # Four triggers in one scene. Three become active exactly at +4, +8 and +12.
    # The fourth obtains a safe but nonqualifying draw; its goal must stay inactive.
    ids = [2, 7, 13, 18]
    initial_slots = np.repeat(ids + [22], 4)
    last_goal = ["positive", "unsafe", "neutral", "unsafe"] if initial_mixed else ["positive"] * 4
    initial = scores(["unsafe"] * 16 + last_goal)
    labels = ["unsafe"] * 48
    for i in (3, 12 + 7, 24 + 11):
        labels[i] = "positive"
    labels[36] = "neutral"
    # The first successful goal has another positive at +5, but counts only once.
    labels[4] = "positive"
    counters = Counter()
    train.record_rescue(initial_slots, initial, np.repeat(ids, 12), scores(labels), counters)
    assert counters[("rescue", "trigger_goals")] == 4
    assert counters[("rescue", "trigger_scenes")] == 1
    assert counters[("rescue", "draws")] == 48
    for extra, count in ((4, 1), (8, 2), (12, 3)):
        assert counters[("rescue", extra, "goals")] == count
        assert counters[("rescue", extra, "scenes")] == 1
        assert counters[("rescue", extra, "new_active_scenes")] == int(not initial_mixed)


def test_failed_or_absent_retries_keep_zero_yield():
    counters = Counter()
    train.record_rescue(np.repeat([3], 4), scores(["unsafe"] * 4),
                        np.repeat([3], 12), scores(["unsafe"] * 12), counters)
    train.record_rescue(np.repeat([3], 4), scores(["unsafe", "neutral"] * 2),
                        np.empty(0, dtype=np.int64), scores([]), counters)
    assert counters[("rescue", "trigger_goals")] == 1
    assert counters[("rescue", "trigger_scenes")] == 1
    assert counters[("rescue", "draws")] == 12
    for extra in (4, 8, 12):
        assert [counters[("rescue", extra, k)] for k in ("goals", "scenes", "new_active_scenes")] == [0, 0, 0]


@pytest.mark.parametrize("device_type", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA generator outside CPU-only run"))])
def test_retry_noise_is_reproducible_and_does_not_move_caller_rng(device_type):
    device = torch.device(device_type)
    def draw(**changes):
        cfg = dict(seed=73, round_id=19, token="scene-a", slot=7, draws=12, device=device, dtype=torch.float32)
        return train.rescue_noise(**(cfg | changes))
    torch.manual_seed(718)
    reference_first = torch.rand((8,), device=device)
    reference_second = torch.rand((8,), device=device)
    torch.manual_seed(718)
    assert torch.equal(torch.rand((8,), device=device), reference_first)
    first = draw()
    assert first.shape == (12, 8, 4) and first.dtype == torch.float32
    assert first.device.type == device.type
    assert torch.isfinite(first).all() and torch.unique(first.flatten(1), dim=0).shape[0] == 12
    for change in (dict(seed=74), dict(round_id=20), dict(token="scene-b"), dict(slot=8)):
        assert not torch.equal(first, draw(**change))
    assert torch.equal(first, draw())
    assert torch.equal(torch.rand((8,), device=device), reference_second)


def test_collect_only_retries_unsafe_hard_goals_preserving_original_draws_and_sft_scenes(monkeypatch):
    scenes = [("retry", "0"), ("empty", "1-4"), ("easy", "17-64"),
              ("neutral", "5-16"), ("late_pair", "1-4")]
    ids = {token: i for i, (token, _) in enumerate(scenes)}
    seen, noises = {}, {}

    def scene_inputs(agent, index, tokens, device):
        scene = torch.tensor([ids[t] for t in tokens], dtype=torch.float32).reshape(-1, 1, 1)
        return scene, torch.zeros(len(tokens), 11)

    def native_goals(old, scene, ego):
        bank = torch.zeros(len(scene), 64, 4)
        bank[:, :, 0] = torch.arange(64)
        return bank

    def sample(old, scene, ego, raw_goals, noise):
        token = scenes[int(scene[0, 0, 0])][0]
        poses = torch.zeros((*noise.shape[:-1], 3))
        for row, slot_id in enumerate(raw_goals[0, :, 0].int().tolist()):
            key = (token, slot_id)
            ordinal = seen.get(key, 0)
            seen[key] = ordinal + 1
            noises[(token, slot_id, ordinal)] = noise[0, row].clone()
            poses[0, row, :, 0] = ordinal
        return noise, poses

    class Scorer:
        @staticmethod
        def screen(tokens, goals, commands):
            flags = []
            for token in tokens:
                eligible = np.zeros(64, dtype=bool)
                if token != "empty":
                    eligible[3] = True
                if token == "retry":
                    eligible[7] = True
                flags.append(dict(eligible=eligible, goal_pass=eligible, navigation_veto=np.zeros_like(eligible)))
            return flags

        @staticmethod
        def score(tokens, trajectories, banks, source_slots):
            result = []
            for token, poses, slots in zip(tokens, trajectories, source_slots, strict=True):
                labels = []
                for slot, ordinal in zip(slots, poses[:, 0, 0].astype(int), strict=True):
                    if token == "late_pair" or token == "retry" and slot == 7:
                        label = "positive" if ordinal == 0 else "unsafe"
                    elif token == "neutral" and ordinal == 0:
                        label = "neutral"
                    else:
                        label = "positive" if token == "retry" and ordinal == 6 else "unsafe"
                    labels.append(label)
                score = scores(labels)
                n = len(labels)
                rejects = {k: np.zeros(n, dtype=bool) for k in train.POSITIVE_FAILURE_REASONS}
                rejects["plan_endpoint"] = np.asarray(labels) == "neutral"
                score.update(positive_failure_masks=rejects, positive_relaxation_valid=np.ones(n, dtype=bool),
                             plan_goal_error_m=np.zeros(n), sim_goal_error_m=np.zeros(n),
                             long_goal_progress=dict(moving=np.ones(n, dtype=bool), error_m=np.zeros(n),
                                                     tolerance_m=np.ones(n)))
                result.append(score)
            return result

    monkeypatch.setattr(train, "scene_inputs", scene_inputs)
    monkeypatch.setattr(train, "get_native_goals", native_goals)
    monkeypatch.setattr(train, "sample_fixed_goals", sample)
    monkeypatch.setattr(train, "expert_poses_batch", lambda index, tokens: torch.zeros(len(tokens), 8, 3))
    device = torch.device("cpu")
    for n in (0, 12):
        torch.manual_seed(3411)
        seen.clear()
        noises.clear()
        replay = []
        args = SimpleNamespace(rescue_draws=n, seed=17, goal_caps=(64, 32, 32, 16), rollout_batch_size=1)
        mixed, stats = train.collect(args, object(), object(), Scorer(), None, scenes, 8, device,
                                     replay_batches=replay)
        assert [(token, slot, count) for (token, slot), count in sorted(seen.items())] == [
            ("easy", 3, 4), ("late_pair", 3, 4), ("neutral", 3, 4), ("retry", 3, 4+n), ("retry", 7, 4)]
        assert [int(i) for scene, _, _ in replay for i in scene.flatten()] == list(range(len(scenes)))
        assert sum(s["active_scenes"] for s in stats.values()) == 2
        assert sum(s["active_goals"] for s in stats.values()) == 2 + int(n > 0)
        assert mixed.scene.shape[0] == 2
        if n == 0:
            original = dict(noises)
            after = torch.get_rng_state().clone()
        else:
            assert all(torch.equal(first, noises[k]) for k, first in original.items())
            assert torch.equal(after, torch.get_rng_state())
            assert stats["0"][("rescue", "draws")] == 12
            for extra in (4, 8, 12):
                assert stats["0"][("rescue", extra, "goals")] == 1
                assert stats["0"][("rescue", extra, "new_active_scenes")] == 0
            retry = train.report(stats["0"], 32, 12, .1)
            first, final = retry["initial_four"], retry["final"]
            assert (first["goals"], first["draws"], first["active_goals"], first["active_scenes"]) == (2, 8, 1, 1)
            assert (final["sampled_goals"], final["draws"], final["active_goals"], final["active_scenes"]) == (2, 20, 2, 1)
            mass = retry["independent_rescue"]
            # The rescued goal receives half a scene; its one positive and 15 negatives split this evenly.
            half_goal = .9 / 32 / 2 / 2
            assert mass["recovered_goal_positive_objective_mass"] == pytest.approx(half_goal)
            assert mass["recovered_goal_initial_negative_objective_mass"] == pytest.approx(half_goal * 4 / 15)
            assert mass["recovered_goal_extra_negative_objective_mass"] == pytest.approx(half_goal * 11 / 15)
            assert mass["all_extra_draws_objective_mass"] == pytest.approx(half_goal * (1 + 11 / 15))
            assert mass["all_recovered_goals_objective_mass"] == pytest.approx(2 * half_goal)
