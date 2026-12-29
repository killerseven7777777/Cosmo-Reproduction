from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from v1.missing_modalities import ConditionModel, EarlyFusion, augmented_objective, fuse_output
from v1.models.fusion import QualityGuidedFusionClassifier


class CountingEncoder(nn.Linear):
    def __init__(self, out_dim):
        super().__init__(2, out_dim)
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return super().forward(x)


@pytest.fixture
def pair():
    e = SimpleNamespace(imu_encoder=CountingEncoder(3), skeleton_encoder=CountingEncoder(4),
                        imu_dim=3, skeleton_dim=4)
    c = QualityGuidedFusionClassifier(3, 4, num_classes=3, beta_qom=(0.4, 0.6)).eval()
    return e, c, torch.randn(4, 2), torch.randn(4, 2)


def test_skip_encoders_and_gate(pair):
    e, c, x, y = pair
    a, d = fuse_output(e, c, x, y, 'missing_imu', gated=True)
    assert (e.imu_encoder.calls, e.skeleton_encoder.calls) == (0, 1)
    torch.testing.assert_close(d['beta_final'], x.new_tensor([0, 1]).expand(4, 2), rtol=0, atol=0)
    torch.testing.assert_close(a, fuse_output(e, c, None, y, 'missing_imu', gated=True)[0])
    _, d = fuse_output(e, c, x, None, 'missing_skeleton', gated=True)
    assert (e.imu_encoder.calls, e.skeleton_encoder.calls) == (1, 2)
    torch.testing.assert_close(d['beta_final'], x.new_tensor([1, 0]).expand(4, 2), rtol=0, atol=0)
    with pytest.raises(ValueError):
        fuse_output(e, c, None, None, 'full', gated=True)


def test_full_is_unchanged_and_early_reuses_head(pair):
    e, c, x, y = pair
    z = e.imu_encoder(x), e.skeleton_encoder(y)
    baseline = c(*z)
    full = fuse_output(e, c, x, y, 'full', gated=True)
    for a, b in [(baseline[0], full[0]), (baseline[1]['beta_final'], full[1]['beta_final'])]:
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    early = EarlyFusion(c)
    assert early.mlp is c.mlp
    assert set(early.state_dict()) == {k for k in c.state_dict() if k.startswith('mlp.')}
    torch.testing.assert_close(early(*z)[0], c.mlp(torch.cat(z, dim=1)))


def test_late_is_a_probability_average(pair):
    e, c, x, y = pair
    enc = nn.Module()
    enc.imu_encoder, enc.skeleton_encoder = e.imu_encoder, e.skeleton_encoder
    enc.imu_dim, enc.skeleton_dim = e.imu_dim, e.skeleton_dim
    model = nn.Module()
    model.encoder, model.classifier = enc, c
    full = ConditionModel(model, 'full', gated=True, late=True).eval()
    _, _ = full(x, y)
    assert (e.imu_encoder.calls, e.skeleton_encoder.calls) == (1, 1)
    one = ConditionModel(model, 'missing_skeleton', gated=True)
    two = ConditionModel(model, 'missing_imu', gated=True)
    probs = (one(x, y)[0].softmax(-1) + two(x, y)[0].softmax(-1)) / 2
    torch.testing.assert_close(full(x, y)[0].softmax(-1), probs)
    late_missing = ConditionModel(model, 'missing_imu', gated=True, late=True)
    torch.testing.assert_close(late_missing(x, y)[0], two(x, y)[0], rtol=0, atol=0)


def test_augmented_objective_is_mean_and_frozen_buffers_stay_fixed(pair):
    e, c, x, y = pair
    enc = nn.Module()
    enc.imu_encoder, enc.skeleton_encoder = e.imu_encoder, e.skeleton_encoder
    enc.imu_dim, enc.skeleton_dim = e.imu_dim, e.skeleton_dim
    model = nn.Module()
    model.encoder, model.classifier = enc, c
    model.classifier.eval().requires_grad_(False)
    before = deepcopy(c.state_dict())
    labels = torch.arange(4) % 3
    logits, loss = augmented_objective(True)(model, x, y, labels, F.cross_entropy)
    assert (e.imu_encoder.calls, e.skeleton_encoder.calls) == (2, 2)
    forms = ('full', 'missing_imu', 'missing_skeleton')
    expected = [fuse_output(enc, c, x, y, form, gated=True)[0] for form in forms]
    torch.testing.assert_close(logits, expected[0])
    torch.testing.assert_close(loss, torch.stack([F.cross_entropy(z, labels) for z in expected]).mean())
    loss.backward()
    assert enc.imu_encoder.weight.grad is not None and enc.skeleton_encoder.weight.grad is not None
    assert all(p.grad is None for p in c.parameters())
    for key, value in c.state_dict().items():
        torch.testing.assert_close(before[key], value, rtol=0, atol=0)
