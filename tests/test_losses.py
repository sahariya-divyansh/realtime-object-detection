import math

import pytest

torch = pytest.importorskip("torch")
from rtdet.models.losses import centernet_loss, heatmap_focal_loss, masked_l1  # noqa: E402


def test_focal_loss_rewards_confident_correct_predictions():
    target = torch.zeros(1, 1, 8, 8)
    target[0, 0, 4, 4] = 1.0
    good = torch.full_like(target, -8.0)
    good[0, 0, 4, 4] = 8.0
    bad = -good
    assert heatmap_focal_loss(good, target) < 1e-3
    assert heatmap_focal_loss(bad, target) > 10


def test_focal_loss_reduces_penalty_near_centres():
    """A false positive right next to a centre costs far less than one in empty background."""
    target = torch.zeros(1, 1, 9, 9)
    target[0, 0, 4, 4] = 1.0
    target[0, 0, 4, 5] = 0.9  # gaussian tail
    base = torch.full_like(target, -10.0)
    base[0, 0, 4, 4] = 10.0
    near, far = base.clone(), base.clone()
    near[0, 0, 4, 5] = 2.0
    far[0, 0, 0, 0] = 2.0
    assert heatmap_focal_loss(near, target) < 0.01 * heatmap_focal_loss(far, target)


def test_masked_l1_only_counts_masked_objects():
    pred = torch.zeros(1, 2, 4, 4)
    pred[0, :, 1, 2] = torch.tensor([3.0, 5.0])
    index = torch.tensor([[1 * 4 + 2, 0]])
    target = torch.tensor([[[3.0, 5.0], [100.0, 100.0]]])
    mask = torch.tensor([[1.0, 0.0]])
    assert masked_l1(pred, index, mask, target) == pytest.approx(0.0, abs=1e-6)


def test_total_loss_is_weighted_sum_and_differentiable():
    torch.manual_seed(0)
    out = {k: torch.randn(2, c, 8, 8, requires_grad=True) for k, c in (("heatmap", 3), ("size", 2), ("offset", 2))}
    targets = {
        "heatmap": torch.zeros(2, 3, 8, 8),
        "size": torch.rand(2, 4, 2),
        "offset": torch.rand(2, 4, 2),
        "index": torch.randint(0, 64, (2, 4)),
        "mask": torch.ones(2, 4),
    }
    targets["heatmap"][:, 0, 3, 3] = 1
    losses = centernet_loss(out, targets, 1.0, 0.1, 1.0)
    expected = losses["heatmap"] + 0.1 * losses["size"] + losses["offset"]
    assert math.isclose(losses["loss"].item(), expected.item(), rel_tol=1e-6)
    losses["loss"].backward()
    assert all(t.grad is not None for t in out.values())
