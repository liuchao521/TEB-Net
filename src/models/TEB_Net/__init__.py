"""TEB-Net model package."""

from __future__ import annotations

from src.models.TEB_Net.teb_net_reconstructed import TEBNet, TEBNetReconstructed
from src.models.TEB_Net.teb_net import TEBNet as LegacyTEBNet

__all__ = ["TEBNet", "TEBNetReconstructed", "LegacyTEBNet"]
