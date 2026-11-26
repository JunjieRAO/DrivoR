"""E6 fits five metric heads on frozen E4 proposal banks; scores and checkpoints remain native."""
import hashlib
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from navsim.agents.drivoR import fm_goal_scorer_adaptation as adapt
from navsim.agents.drivoR.drivor_model import DrivoRModel
from navsim.agents.drivoR.score_module.scorer import Scorer


HEADS = {
    "no_at_fault_collisions": "nc", "drivable_area_compliance": "dac",
    "time_to_collision_within_bound": "ttc", "ego_progress": "ep", "comfort": "comfort",
}
DDC = "driving_direction_compliance"


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8)

    def forward(self, proposals, scene):
        return self.proj(proposals + scene.mean(dim=1, keepdim=True))


class MinimalModel(nn.Module):
    # Bind the actual deployment implementation, with small inputs and its real scorer heads.
    score_proposals = DrivoRModel.score_proposals

    def __init__(self):
        super().__init__()
        self._config = SimpleNamespace(noc=1., dac=1., ddc=0., ttc=5., ep=5., comfort=2.,
            proposal_num=64, num_poses=8, tf_d_model=8, tf_d_ffn=16, double_score=False,
            area_pred=False, agent_pred=False, bev_agent=False, bev_map=False, b2d=False,
            one_token_per_traj=True)
        self.pos_embed = nn.Linear(24, 8)
        self.scorer_attention = Attention()
        self.scorer = Scorer(self._config)
        self.hist_encoding = nn.Linear(11, 8)
        self.image_backbone = nn.Sequential(nn.Linear(8, 8), nn.BatchNorm1d(8))
        self.fm_generator = nn.ModuleDict({"dit": nn.Linear(8, 8), "goal_decoder": nn.Linear(8, 4)})


def agent():
    a = nn.Module()
    a._drivor_model = MinimalModel()
    return a


def batch():
    # Current native ranks pick slot 0 in scenes 0..3. There are two, one, zero, zero suitable alternatives.
    nc_logits = torch.tensor([[3., 1., .5, -.5, -1.]]).repeat(4, 1).requires_grad_()
    logits = {k: torch.zeros_like(nc_logits, requires_grad=True) for k in (*HEADS, DDC)}
    logits["no_at_fault_collisions"] = nc_logits
    nc = torch.ones_like(nc_logits)
    nc[0, 0] = .5  # native NC gives partial score; the E6 collision target is full clearance.
    nc[3, :] = 0.
    dac = torch.ones_like(nc)
    dac[1, 0] = 0.
    ttc = torch.ones_like(nc)
    ttc[0, 3] = 0.
    pdm = torch.tensor([[.4, .7, .8, .93, .4], [.65, .21, .54, .65, .8],
                        [.58, .9, .9, .9, .9], [0., .1, 0., .2, .2]])
    labels = dict(nc=nc, dac=dac, ttc=ttc, ep=torch.full_like(nc, .37),
                  comfort=torch.ones_like(nc), pdm=pdm, safe=(nc == 1) & (dac == 1) & (ttc == 1))
    return dict(pred_logit=logits, pdm_score=adapt.stable_rank(logits)), labels


def native_formula(logits):
    s = {k: x.sigmoid() for k, x in logits.items()}
    return (s["no_at_fault_collisions"].log() + s["drivable_area_compliance"].log()
            + 0. * s[DDC].log() + (5*s["time_to_collision_within_bound"]
                                    + 5*s["ego_progress"] + 2*s["comfort"]).log())


def test_exact_native_score_and_extreme_finite_backward():
    assert adapt.HEADS == HEADS
    torch.manual_seed(771)
    logits = {k: torch.randn(2, 8, requires_grad=True) for k in (*HEADS, DDC)}
    wanted = native_formula(logits)
    got = adapt.stable_rank(logits)
    torch.testing.assert_close(got, wanted)
    assert torch.equal(got.argmax(1), wanted.argmax(1))
    a = torch.autograd.grad(wanted.sum(), [logits[k] for k in HEADS])
    b = torch.autograd.grad(got.sum(), [logits[k] for k in HEADS])
    for old, new in zip(a, b, strict=True):
        torch.testing.assert_close(old, new)
    extreme = {k: torch.tensor([[-1000., 1000.]], requires_grad=True) for k in (*HEADS, DDC)}
    score = adapt.stable_rank(extreme)
    assert score.isfinite().all() and score.argmax().item() == 1
    for gradient in torch.autograd.grad(score.sum(), [extreme[k] for k in HEADS]):
        assert gradient.isfinite().all()


def test_hard_pair_membership_and_scene_normalization():
    output, labels = batch()
    scores = output["pdm_score"]
    per_example = {}
    for k, short in HEADS.items():
        target = (labels[short] == 1).float() if short == "nc" else labels[short]
        per_example[k] = F.binary_cross_entropy_with_logits(output["pred_logit"][k], target, reduction="none")
    calibration = torch.stack(list(per_example.values()), dim=-1).mean((1, 2)).sum()
    # Tied PDMS, high but unsafe, and selected-safe scenes must not contribute to ranking.
    pair = F.softplus(scores[0, 0] - scores[0, [1, 2]]).mean() + F.softplus(scores[1, 0] - scores[1, 4])
    loss, stats = adapt.adaptation_loss(output, labels, pair_weight=.25)
    assert (int(stats["scenes"]), int(stats["paired_scenes"]), int(stats["pairs"])) == (4, 2, 3)
    assert float(stats["pair_loss"]) == pytest.approx(float(pair.detach()))
    assert float(stats["component_loss"]) == pytest.approx(float(calibration.detach()))
    torch.testing.assert_close(loss, calibration + .25 * pair)
    for k in HEADS:
        got = torch.autograd.grad(loss, output["pred_logit"][k], retain_graph=True)[0]
        want = torch.autograd.grad(calibration + .25*pair, output["pred_logit"][k], retain_graph=True)[0]
        torch.testing.assert_close(got, want)
    # Splitting unequal-sized scene shards and summing must give the same loss and pair population.
    parts, pairs = [], 0
    for ix in (slice(0, 1), slice(1, 4)):
        partial = dict(pred_logit={k: v[ix] for k,v in output["pred_logit"].items()}, pdm_score=scores[ix])
        part, s = adapt.adaptation_loss(partial, {k: v[ix] for k,v in labels.items()}, .25)
        parts.append(part)
        pairs += int(s["pairs"])
    torch.testing.assert_close(sum(parts), loss)
    assert pairs == 3


def test_native_top1_uses_first_tie_and_handles_negative_infinite_other_slots():
    output, labels = batch()
    # Selection must use the deployment rank, even if a stable surrogate distinguishes saturated predictions.
    rank = torch.tensor([[-float("inf"), -float("inf"), 0., 0., -float("inf")]])
    labels = {k:v[:1] for k,v in labels.items()}
    labels["pdm"] = torch.tensor([[.9, .9, .5, .7, .8]])
    logits = {k:v[:1] for k,v in output["pred_logit"].items()}
    loss, stats = adapt.adaptation_loss(dict(pred_logit=logits, pdm_score=rank), labels)
    # Slots 2 and 3 tie. The earlier slot is safe, while slot 3 is unsafe and has better safe alternatives.
    assert loss.isfinite() and int(stats["selected_safe"]) == 1 and int(stats["pairs"]) == 0


def test_all_negative_infinite_deployment_ranks_use_slot_zero_for_pair_mining():
    output, labels = batch()
    logits = {k:v[:1] for k,v in output["pred_logit"].items()}
    # The deployed first-maximum index is zero; differentiate the finite surrogate on the selected pair.
    rank = torch.full((1, 5), -float("inf"))
    loss, stats = adapt.adaptation_loss(dict(pred_logit=logits, pdm_score=rank), {k:v[:1] for k,v in labels.items()})
    assert int(stats["selected_unsafe"]) == 1 and int(stats["pairs"]) == 2
    assert loss.isfinite()
    loss.backward()


@pytest.mark.parametrize("weight", [-1., float("nan"), float("inf")])
def test_invalid_pair_weight_is_rejected(weight):
    output, labels = batch()
    with pytest.raises(ValueError):
        adapt.adaptation_loss(output, labels, weight)


@pytest.mark.parametrize("safe_and_uncorrectable", [True, False])
def test_batch_without_an_opportunity_still_trains_calibration(safe_and_uncorrectable):
    output, labels = batch()
    i = slice(2, 3) if safe_and_uncorrectable else slice(3, 4)
    single = dict(pred_logit={k: v[i] for k,v in output["pred_logit"].items()}, pdm_score=output["pdm_score"][i])
    loss, stats = adapt.adaptation_loss(single, {k:v[i] for k,v in labels.items()})
    assert int(stats["scenes"]) == 1 and int(stats["pairs"]) == int(stats["paired_scenes"]) == 0
    assert float(stats["pair_loss"]) == 0 and float(stats["component_loss"]) > 0
    torch.testing.assert_close(loss.detach(), torch.as_tensor(stats["component_loss"]).to(loss))
    loss.backward()


@pytest.mark.parametrize(("field", "value"), [
    ("nc", float("nan")), ("dac", -0.01), ("ttc", 2.), ("ep", 1.01),
    ("comfort", float("inf")), ("pdm", -.01), ("safe", True),
])
def test_official_label_validation(field, value):
    output, labels = batch()
    labels[field][0, 0] = value
    with pytest.raises(ValueError):
        adapt.adaptation_loss(output, labels)


def score(a, poses, scene, ego):
    return a._drivor_model.score_proposals(poses, ego, scene)


def test_only_five_heads_receive_gradients_and_native_selected_scores_match():
    torch.manual_seed(253)
    a = agent()
    parameters = adapt.freeze_for_scorer(a)
    heads = a._drivor_model.scorer.pred_score
    expected = {id(p) for key in HEADS for p in heads[key].parameters()}
    assert {id(p) for p in parameters} == {id(p) for p in a.parameters() if p.requires_grad} == expected
    assert not a._drivor_model.image_backbone.training and not a._drivor_model.fm_generator.training
    before = {k: v.clone() for k,v in a.state_dict().items()}
    opt = torch.optim.AdamW(parameters, lr=.001)
    poses, scene, ego = torch.randn(4, 5, 8, 3), torch.randn(4, 3, 8), torch.randn(4, 1, 8)
    output = score(a, poses, scene, ego)
    torch.testing.assert_close(adapt.stable_rank(output["pred_logit"]), output["pdm_score"])
    loss, _ = adapt.adaptation_loss(output, batch()[1])
    loss.backward()
    for key in HEADS:
        assert any(p.grad is not None and p.grad.count_nonzero() for p in heads[key].parameters())
    assert all(p.grad is None for p in a.parameters() if id(p) not in expected)
    opt.step()
    changed = {k for k,v in a.state_dict().items() if not torch.equal(v, before[k])}
    for key in changed:
        assert any(key.startswith("_drivor_model.scorer.pred_score."+head+".") for head in HEADS)
    for head in HEADS:
        assert any(("."+head+".") in k for k in changed)


def test_native_checkpoint_round_trip_adam_resume_and_frozen_state_identity(tmp_path):
    torch.manual_seed(130)
    a = agent()
    base = {"agent."+k:v.detach().cpu().clone() for k,v in a.state_dict().items()}
    base_path = tmp_path/"e4.ckpt"
    torch.save(dict(state_dict=base, epoch=0, global_step=100, nft={"round":100},
                    nft_training_state={"old_generator":"earlier experiment"},
                    **{"pytorch-lightning_version":"test"}), base_path)
    metadata = dict(base_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest(),
                    calibration="five equally weighted native heads", scorer_heads=sorted(HEADS), pair_weight=.25)
    poses, scene, ego = torch.randn(4, 5, 8, 3), torch.randn(4, 3, 8), torch.randn(4, 1, 8)
    labels = batch()[1]
    def opt(model):
        return torch.optim.AdamW(adapt.freeze_for_scorer(model), lr=.002)
    def update(model, optimizer):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = adapt.adaptation_loss(score(model, poses, scene, ego), labels)
        (loss / poses.shape[0]).backward()
        optimizer.step()
    original_optimizer = opt(a)
    update(a, original_optimizer)
    saved = adapt.make_scorer_checkpoint(base_path, a, original_optimizer, 1, metadata)
    # Serialize before the next Adam step; optimizers hold live parameter/step tensors.
    path = tmp_path/"e6.ckpt"
    torch.save(saved, path)
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert set(loaded["state_dict"]) == set(base)
    assert loaded["nft"]["round"] == loaded["global_step"] == 1
    assert "scorer_training_state" in loaded and "nft_training_state" not in loaded
    for k,v in loaded["state_dict"].items():
        if any(k.startswith("agent._drivor_model.scorer.pred_score."+head+".") for head in HEADS):
            assert torch.equal(a.state_dict()[k.removeprefix("agent.")], v)
        else:
            assert torch.equal(base[k], v)
    # Native deployment's strict full state path, including E4 FM/scene/ego and the unused DDC head.
    deployed = agent()
    deployed.load_state_dict({k.removeprefix("agent."):v for k,v in loaded["state_dict"].items()}, strict=True)
    deployed.eval()
    torch.testing.assert_close(score(deployed, poses, scene, ego)["pdm_score"], score(a, poses, scene, ego)["pdm_score"])
    resumed = agent()
    resumed.load_state_dict({k.removeprefix("agent."):v for k,v in base.items()})
    resumed_optimizer = opt(resumed)
    for key, value in (("base_sha256", "another-policy"), ("pair_weight", .5), ("scorer_heads", ["ego_progress"])):
        with pytest.raises(ValueError):
            adapt.restore_scorer_checkpoint(loaded, resumed, resumed_optimizer, metadata | {key:value})
    tampered = loaded["state_dict"].copy()
    fm_key = "agent._drivor_model.fm_generator.dit.weight"
    tampered[fm_key] = tampered[fm_key] + .1
    with pytest.raises(ValueError):
        adapt.restore_scorer_checkpoint(loaded | {"state_dict": tampered}, resumed, resumed_optimizer, metadata)
    assert adapt.restore_scorer_checkpoint(loaded, resumed, resumed_optimizer, metadata) == 1
    update(a, original_optimizer)
    update(resumed, resumed_optimizer)
    assert all(torch.equal(v, resumed.state_dict()[k]) for k,v in a.state_dict().items())
    for p,q in zip(original_optimizer.state.values(), resumed_optimizer.state.values(), strict=True):
        assert p.keys() == q.keys()
        for k in p:
            torch.testing.assert_close(p[k], q[k], rtol=0, atol=0)
