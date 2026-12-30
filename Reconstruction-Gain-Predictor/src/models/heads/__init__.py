"""Trainable heads that map frozen features and camera poses to a predicted gain."""
from .basic import FeatureGainHead, PoseGainHead, ViewSelfAttention
from .context_first import ContextFirstHead
from .coverage import CoverageGainHead
from .patch_attention import PatchAttentionHead

__all__ = ["ContextFirstHead", "CoverageGainHead", "FeatureGainHead", "PatchAttentionHead", "PoseGainHead",
           "ViewSelfAttention"]
