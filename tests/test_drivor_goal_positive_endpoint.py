"""Check the physical endpoint penalty and its gradients independently of NFT branches."""
import pytest
import torch
from torch import nn

from navsim.agents.drivoR.fm_goal_nft_model import goal_nft_loss
from navsim.agents.drivoR.fm_nft_loss import nft_loss


class FixedPrediction(nn.Module):
    num_poses = 8

    def __init__(self, batch, shift=0.):
        super().__init__()
        self.output = nn.Parameter(torch.full((batch, self.num_poses, 4), shift))
        self.calls = 0

    def training_input(self, target):
        return target, target.new_full((len(target), 1, 1), 0.4)

    def denoising_conditions(self, context, ego):
        return context, ego, ego[:, :4]

    def predict_data(self, state, *args):
        return self.output + state * 0.

    def integrate_positions(self, data, origin):
        self.calls += 1
        increments = data[..., :2] * data.new_tensor([2., 0.5]) + data.new_tensor([1., 0.])
        return origin[:, None, :2] + increments.cumsum(dim=1)


def test_true_positive_endpoint_uses_physical_goal_and_original_sample_weights():
    batch = 5
    current, old = FixedPrediction(batch), FixedPrediction(batch, shift=3.)
    context = torch.zeros(batch, 1, 4)
    ego = torch.tensor([[3., 2., 1., 0.]]).repeat(batch, 1)
    target = torch.full((batch, current.num_poses, 4), 0.3)
    # Current physical endpoint is [11, 2]. Distances are 1.0, 0.10, ~11, ~11, and 0.5 metres.
    goals = torch.tensor([[11.6, 2.8, 1., 0.], [11.1, 2., 1., 0.],
                          [0., 0., 1., 0.], [0., 0., 1., 0.], [10.5, 2., 0., 1.]],
                         requires_grad=True)
    rewards = torch.tensor([1., 1., 0., 0.5, 1.])
    multipliers = torch.tensor([2., 1., 3., 4., .25], requires_grad=True)
    mask = torch.zeros_like(target)
    mask[:, 0, 3] = 1.  # A trajectory-event mask must not discard endpoint XY gradients.
    kwargs = dict(beta=0.35, candidate_multipliers=multipliers, component_weights=mask)
    base, _ = goal_nft_loss(current, old, context, ego, goals, target, rewards, **kwargs)
    assert current.calls == 0
    loss, logs = goal_nft_loss(current, old, context, ego, goals, target, rewards,
                               positive_endpoint_weight=.01, **kwargs)
    assert current.calls == 1 and old.calls == 0
    expected_raw = (2. * ((1.-.20)/.50)**2 + .25 * ((.50-.20)/.50)**2) / batch
    assert logs["endpoint_loss"].item() == pytest.approx(expected_raw, abs=2e-6)
    assert logs["endpoint_positive_count"].item() == 3
    assert logs["endpoint_active_rows"].tolist() == [True, False, False, False, True]
    torch.testing.assert_close(logs["nft_loss"], base.detach())
    torch.testing.assert_close(loss, base + .01 * expected_raw)

    (loss - base).backward()
    actual = current.output.grad
    # d(distance)/d(delta_std-normalized increments) is the same at all eight time steps.
    first_grad_xy = (.01 * 2. / batch * 2. * .80 / .50**2) * torch.tensor([-.60*2., -.80*.5])
    torch.testing.assert_close(actual[0, :, :2], first_grad_xy.expand(8, -1), rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(actual[1:4], torch.zeros_like(actual[1:4]))
    torch.testing.assert_close(actual[..., 2:], torch.zeros_like(actual[..., 2:]))
    assert old.output.grad is None and goals.grad is None and multipliers.grad is None


def test_all_negative_batch_contributes_zero_and_goal_bank_required():
    current, old = FixedPrediction(2), FixedPrediction(2, shift=1.)
    context, ego, target = torch.zeros(2, 1, 4), torch.zeros(2, 4), torch.zeros(2, 8, 4)
    rewards, goals = torch.zeros(2), torch.zeros(2, 4)
    base, _ = goal_nft_loss(current, old, context, ego, goals, target, rewards)
    loss, logs = goal_nft_loss(current, old, context, ego, goals, target, rewards, positive_endpoint_weight=.01)
    torch.testing.assert_close(loss, base)
    assert logs["endpoint_loss"].item() == 0
    assert not logs["endpoint_active_rows"].any()
    assert logs["endpoint_positive_count"].item() == 0
    with pytest.raises(ValueError, match="source goals"):
        nft_loss(current, old, context, ego, target, rewards, positive_endpoint_weight=.01)
