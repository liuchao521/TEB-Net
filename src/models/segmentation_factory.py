"""Factory for the manuscript TEB-Net and its matched architecture controls."""
import torch
from torch import nn
import torch.nn.functional as F

from .ss2d import SS2D
from .TEB_Net.teb_net_reconstructed import TEBNet, ablation_options


def normalize_segmentation_model_name(name):
    name = name.strip().lower().replace("-", "_")
    return "teb_net" if name == "teb_net_reconstructed" else name


class ResizeAdapter(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.input_size = (512, 512)

    def forward(self, x):
        size = x.shape[-2:]
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        if size != self.input_size:
            x = F.interpolate(x, self.input_size, mode="bilinear", align_corners=False)
        logits = self.model(x)
        if logits.shape[-2:] != size:
            logits = F.interpolate(logits, size, mode="bilinear", align_corners=False)
        return logits


def create_segmentation_model(name, *, teb_variant="B0"):
    if normalize_segmentation_model_name(name) != "teb_net":
        raise ValueError("This release supports the reconstructed TEB-Net")
    model = TEBNet(ss2d_cls=SS2D, **ablation_options(teb_variant))
    model.ablation_variant = teb_variant
    return ResizeAdapter(model)


def masks_to_boxes(masks: torch.Tensor) -> torch.Tensor:
    """Convert binary masks to XYXY boxes."""
    if masks.ndim != 4:
        raise ValueError(f"Expected masks with shape (B, 1, H, W), got {tuple(masks.shape)}")

    boxes: list[list[float]] = []
    _, _, height, width = masks.shape
    masks_bool = masks[:, 0] > 0.5
    for mask in masks_bool:
        indices = torch.nonzero(mask, as_tuple=False)
        if indices.numel() == 0:
            boxes.append([0.0, 0.0, float(width - 1), float(height - 1)])
            continue
        y_min = float(indices[:, 0].min())
        y_max = float(indices[:, 0].max())
        x_min = float(indices[:, 1].min())
        x_max = float(indices[:, 1].max())
        boxes.append([x_min, y_min, x_max, y_max])
    return torch.tensor(boxes, device=masks.device, dtype=torch.float32)
