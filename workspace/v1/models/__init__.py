"""Model components for Cosmo V1 and registered V2/V3 variants."""
from .backbones import (
    DualModalEncoder,
    DualProjectionHead,
    FusionAugmentationModule,
    IMUConv2DBackbone,
    IMUEncoder,
    PretrainContrastiveModel,
    ProjectionHead,
    PureMLPClassifier,
    SkeletonConv3DBackbone,
    SkeletonEncoder,
    assert_finite_tensor,
    assert_unit_l2_norm,
)

from .fusion import (
    IndependentModalityAttention,
    JointMLPAttentionV0,
    QualityGuidedFusionClassifier,
    apply_quality_guidance_eq7,
    weighted_concat_eq9,
)

from .methods import (
    DeepSenseSupervisedModel,
    GuidedAttentionSupervisedModel,
    SingleModalitySupervisedModel,
    build_stage1_model,
    build_supervised_model,
)

__all__ = [
    "DeepSenseSupervisedModel",
    "GuidedAttentionSupervisedModel",
    "SingleModalitySupervisedModel",
    "build_stage1_model",
    "build_supervised_model",
    "IndependentModalityAttention",
    "JointMLPAttentionV0",
    "QualityGuidedFusionClassifier",
    "apply_quality_guidance_eq7",
    "weighted_concat_eq9",
    "DualModalEncoder",
    "DualProjectionHead",
    "FusionAugmentationModule",
    "IMUConv2DBackbone",
    "IMUEncoder",
    "PretrainContrastiveModel",
    "ProjectionHead",
    "PureMLPClassifier",
    "SkeletonConv3DBackbone",
    "SkeletonEncoder",
    "assert_finite_tensor",
    "assert_unit_l2_norm",
]
