"""Cosmo第二阶段的整路模态缺失对照。"""
from __future__ import annotations

import math

import torch
from torch import nn

from .models.fusion import QualityGuidedFusionClassifier

CONDITIONS = ('full', 'missing_imu', 'missing_skeleton')
TRAINED = ('early', 'augmented', 'augmented_gated')
STRATEGIES = ('baseline', 'early', 'gated', 'augmented', 'augmented_gated', 'late')


class EarlyFusion(nn.Module):
    def __init__(self, classifier: QualityGuidedFusionClassifier) -> None:
        super().__init__()
        if classifier.post_gru is not None:
            raise ValueError('早期融合对照只支持G2的分类头。')
        self.mlp = classifier.mlp

    def forward(self, z_imu: torch.Tensor, z_skel: torch.Tensor):
        return self.mlp(torch.cat((z_imu, z_skel), dim=1)), {}


def fuse_output(encoder, classifier, x_imu, x_skel, condition: str, *, gated: bool):
    if condition not in CONDITIONS:
        raise ValueError(f'未知输入条件：{condition!r}')
    imu_available = condition != 'missing_imu'
    skel_available = condition != 'missing_skeleton'
    if (imu_available and x_imu is None) or (skel_available and x_skel is None):
        raise ValueError('输入缺少当前条件所需的模态。')
    z_imu = encoder.imu_encoder(x_imu) if imu_available else None
    z_skel = encoder.skeleton_encoder(x_skel) if skel_available else None
    if z_imu is None:
        z_imu = z_skel.new_zeros((z_skel.shape[0], encoder.imu_dim))
    elif z_skel is None:
        z_skel = z_imu.new_zeros((z_imu.shape[0], encoder.skeleton_dim))
    if gated and condition != 'full':
        return classifier(z_imu, z_skel, available_only=int(skel_available))
    return classifier(z_imu, z_skel)


def augmented_objective(gated: bool):
    def objective(model, x_imu, x_skel, labels, criterion):
        logits = [fuse_output(model.encoder, model.classifier, x_imu, x_skel, form, gated=gated)[0]
                  for form in CONDITIONS]
        return logits[0], torch.stack([criterion(z, labels) for z in logits]).mean()
    return objective


class ConditionModel(nn.Module):
    """复用逐条评估入口；晚期融合返回平均概率的对数。"""
    def __init__(self, model: nn.Module, condition: str, *, gated: bool = False, late: bool = False):
        super().__init__()
        if condition not in CONDITIONS or (late and not gated):
            raise ValueError('评估条件或晚期融合配置不合法。')
        self.model = model
        self.condition = condition
        self.gated = gated
        self.late = late

    def forward(self, x_imu, x_skel):
        if self.late and self.condition == 'full':
            by_modality = [self._forward(x_imu, x_skel, form)[0].log_softmax(dim=1)
                           for form in ('missing_skeleton', 'missing_imu')]
            return torch.logaddexp(*by_modality) - math.log(2.0), {}
        if self.condition == 'full':
            return self.model(x_imu, x_skel)
        return self._forward(x_imu, x_skel, self.condition)

    def _forward(self, x_imu, x_skel, condition):
        return fuse_output(self.model.encoder, self.model.classifier, x_imu, x_skel, condition, gated=self.gated)
