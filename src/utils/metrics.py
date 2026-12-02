"""损失函数和评估指标。"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

try:
    from monai.losses import DiceCELoss
except ImportError:
    DiceCELoss = None


class DiceLoss(nn.Module):
    """Dice Loss"""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)
        pred = pred.view(-1)
        target = target.view(-1)

        intersection = (pred * target).sum()
        dice = (2.0 * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        return 1 - dice


class FocalLoss(nn.Module):
    """Focal Loss"""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)
        pred = pred.view(-1)
        target = target.view(-1)

        bce = F.binary_cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-bce)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce
        return focal_loss.mean()


class TverskyLoss(nn.Module):
    """Tversky Loss"""

    def __init__(self, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.sigmoid(pred)
        pred = pred.reshape(pred.shape[0], -1)
        target = target.reshape(target.shape[0], -1)

        true_positive = (pred * target).sum(dim=1)
        false_positive = (pred * (1 - target)).sum(dim=1)
        false_negative = ((1 - pred) * target).sum(dim=1)

        tversky = (true_positive + self.smooth) / (
            true_positive + self.alpha * false_positive + self.beta * false_negative + self.smooth
        )
        return 1 - tversky.mean()


class FocalTverskyLoss(nn.Module):
    """Focal Tversky with an explicit exponent convention and FP32 sums."""

    def __init__(
        self,
        alpha: float = 0.3,
        beta: float = 0.7,
        gamma: float = 1.33,
        smooth: float = 1.0,
        exponent_convention: str = 'gamma',
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth
        if exponent_convention not in {'gamma', 'inverse_gamma'} or gamma <= 0:
            raise ValueError('Use positive gamma and gamma/inverse_gamma exponent convention')
        self.exponent_convention = exponent_convention
        self.exponent = gamma if exponent_convention == 'gamma' else 1.0 / gamma

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 512x512 soft FP/FN sums can overflow float16 during mixed precision.
        pred = torch.sigmoid(pred.float())
        target = target.float()
        pred = pred.reshape(pred.shape[0], -1)
        target = target.reshape(target.shape[0], -1)

        true_positive = (pred * target).sum(dim=1)
        false_positive = (pred * (1 - target)).sum(dim=1)
        false_negative = ((1 - pred) * target).sum(dim=1)

        tversky = (true_positive + self.smooth) / (
            true_positive + self.alpha * false_positive + self.beta * false_negative + self.smooth
        )
        # Preserve zero loss with a finite zero gradient at exact TI=1; do not
        # evaluate a fractional power's derivative at zero in a discarded branch.
        error = 1 - tversky
        safe_error = torch.where(error > 0, error, torch.ones_like(error))
        return torch.where(error > 0, safe_error.pow(self.exponent), torch.zeros_like(error)).mean()


class BoundaryLoss(nn.Module):
    """Boundary-aware loss that penalizes errors near object boundaries.

    Computes a distance-transform-like weight map from the target mask and
    applies heavier loss on pixels close to object boundaries.
    """

    def __init__(self, theta0: float = 3.0, theta: float = 5.0):
        super().__init__()
        self.theta0 = theta0
        self.theta = theta

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_prob = torch.sigmoid(pred)
        n = pred.shape[0]
        target_flat = target.reshape(n, 1, target.shape[-2], target.shape[-1])

        # Approximate boundary by dilation − erosion using max/min pool
        kernel_size = 3
        pad = kernel_size // 2
        dilated = F.max_pool2d(target_flat, kernel_size, stride=1, padding=pad)
        eroded = -F.max_pool2d(-target_flat, kernel_size, stride=1, padding=pad)
        boundary = (dilated - eroded).clamp(0, 1)

        # Weight map: higher weight near boundary
        weight_map = 1.0 + self.theta0 * boundary

        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        weighted_bce = (weight_map.reshape_as(bce) * bce).mean()
        return weighted_bce


class HausdorffDistanceSurrogate(nn.Module):
    """Squared probability error weighted by detached Euclidean distances."""

    def __init__(self, distance_scale: float):
        super().__init__()
        if distance_scale <= 0:
            raise ValueError('HD surrogate distance scale must be positive')
        self.distance_scale = distance_scale

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = pred.float().sigmoid()
        truth = target.float()
        masks = torch.cat((prob.detach() >= 0.5, truth >= 0.5)).cpu().numpy()
        distances = np.zeros(masks.shape, dtype=np.float32)
        for i, mask in enumerate(masks[:, 0]):
            if mask.any() and not mask.all():
                distance = distance_transform_edt(mask) + distance_transform_edt(~mask)
                distances[i, 0] = np.minimum(distance / self.distance_scale, 1.0)
        d_pred, d_true = torch.from_numpy(distances).to(prob.device).chunk(2)
        return ((prob - truth).square() * (d_pred.square() + d_true.square())).mean()


class WeightedSegmentationLoss(nn.Module):
    def __init__(self, main: nn.Module, auxiliary: nn.Module, main_weight: float, auxiliary_weight: float):
        super().__init__()
        self.main = main
        self.auxiliary = auxiliary
        self.main_weight = main_weight
        self.auxiliary_weight = auxiliary_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred, target = pred.float(), target.float()
        return (self.main_weight * self.main(pred, target) +
                self.auxiliary_weight * self.auxiliary(pred, target))


class CompoundLoss(nn.Module):
    """Compound loss combining FocalTversky + per-pixel WeightedBCE + Dice + BoundaryLoss.

    This loss addresses the IVUS plaque segmentation challenge from multiple angles:
    - FocalTversky: region-level FN-penalising loss
    - WeightedBCE: pixel-level positive-class amplification
    - Dice: overlap-based regulariser
    - BoundaryLoss: boundary-sharpness incentive
    """

    def __init__(
        self,
        tversky_alpha: float = 0.2,
        tversky_beta: float = 0.8,
        focal_tversky_gamma: float = 1.33,
        bce_pos_weight: float = 25.0,
        dice_weight: float = 0.2,
        focal_tversky_weight: float = 0.4,
        bce_weight: float = 0.25,
        boundary_weight: float = 0.15,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.focal_tversky = FocalTverskyLoss(
            alpha=tversky_alpha, beta=tversky_beta, gamma=focal_tversky_gamma, smooth=smooth,
        )
        self.dice = DiceLoss(smooth=smooth)
        self.bce = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([bce_pos_weight]),
        )
        self.boundary = BoundaryLoss()
        self.dice_weight = dice_weight
        self.focal_tversky_weight = focal_tversky_weight
        self.bce_weight = bce_weight
        self.boundary_weight = boundary_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Move pos_weight to pred device if needed
        if self.bce.pos_weight.device != pred.device:
            self.bce.pos_weight = self.bce.pos_weight.to(pred.device)

        loss = (
            self.focal_tversky_weight * self.focal_tversky(pred, target)
            + self.bce_weight * self.bce(pred, target)
            + self.dice_weight * self.dice(pred, target)
            + self.boundary_weight * self.boundary(pred, target)
        )
        return loss


class EmptyFrameFalsePositivePenaltyLoss(nn.Module):
    """Wrap a base loss with extra false-positive suppression on empty frames."""

    def __init__(self, base_loss: nn.Module, weight: float = 0.1):
        super().__init__()
        self.base_loss = base_loss
        self.weight = float(weight)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = self.base_loss(pred, target)
        if self.weight <= 0:
            return loss

        target_flat = target.reshape(target.shape[0], -1)
        empty_frame_mask = target_flat.sum(dim=1) == 0
        if not bool(empty_frame_mask.any()):
            return loss

        empty_logits = pred[empty_frame_mask]
        empty_probabilities = torch.sigmoid(empty_logits)
        false_positive_penalty = empty_probabilities.mean()
        return loss + self.weight * false_positive_penalty


class CombinedLoss(nn.Module):
    """组合损失：Dice + Focal"""

    def __init__(
        self,
        dice_weight: float = 0.5,
        focal_weight: float = 0.5,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.dice_loss = DiceLoss()
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        dice = self.dice_loss(pred, target)
        focal = self.focal_loss(pred, target)
        return self.dice_weight * dice + self.focal_weight * focal



def _prepare_binary_predictions(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    pred = torch.sigmoid(pred)
    pred = (pred > threshold).float().reshape(pred.shape[0], -1)
    target = target.float().reshape(target.shape[0], -1)
    return pred, target



def compute_segmentation_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    empty_value: float = 1.0,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """按样本计算分割指标，并分离阳性帧与空帧统计。

    Returns dict with keys:
        dice_mean, iou_mean, dice_positive_mean, iou_positive_mean,
        precision_positive_mean, recall_positive_mean,
        specificity_positive_mean, accuracy_positive_mean,
        empty_frame_accuracy, positive_count, empty_count, sample_count.
    """
    pred_bin, target_bin = _prepare_binary_predictions(pred, target, threshold=threshold)
    num_pixels = pred_bin.shape[1]

    pred_sum = pred_bin.sum(dim=1)
    target_sum = target_bin.sum(dim=1)
    intersection = (pred_bin * target_bin).sum(dim=1)

    # ---- Dice ----
    dice_denominator = pred_sum + target_sum
    empty_mask = dice_denominator == 0
    dice = torch.where(
        empty_mask,
        torch.full_like(dice_denominator, empty_value),
        (2.0 * intersection) / (dice_denominator + eps),
    )

    # ---- IoU ----
    iou_union = pred_sum + target_sum - intersection
    empty_iou_mask = iou_union == 0
    iou = torch.where(
        empty_iou_mask,
        torch.full_like(iou_union, empty_value),
        intersection / (iou_union + eps),
    )

    # ---- Precision = TP / (TP + FP) ----
    precision = torch.where(
        pred_sum == 0,
        torch.full_like(pred_sum, empty_value),
        intersection / (pred_sum + eps),
    )

    # ---- Recall (Sensitivity) = TP / (TP + FN) ----
    recall = torch.where(
        target_sum == 0,
        torch.full_like(target_sum, empty_value),
        intersection / (target_sum + eps),
    )

    # ---- Specificity = TN / (TN + FP) ----
    fp = pred_sum - intersection
    tn = num_pixels - pred_sum - target_sum + intersection
    tn_fp = tn + fp  # = num_pixels - target_sum
    specificity = torch.where(
        tn_fp == 0,
        torch.full_like(tn_fp, empty_value),
        tn / (tn_fp + eps),
    )

    # ---- Accuracy = (TP + TN) / total ----
    accuracy = (intersection + tn) / float(num_pixels)

    # ---- Positive / Empty split ----
    positive_mask = target_sum > 0
    empty_gt_mask = ~positive_mask
    positive_count = positive_mask.sum()
    empty_count = empty_gt_mask.sum()

    zero = pred_bin.new_tensor(0.0)
    dice_positive_mean = dice[positive_mask].mean() if positive_count.item() > 0 else zero
    iou_positive_mean = iou[positive_mask].mean() if positive_count.item() > 0 else zero
    precision_positive_mean = precision[positive_mask].mean() if positive_count.item() > 0 else zero
    recall_positive_mean = recall[positive_mask].mean() if positive_count.item() > 0 else zero
    specificity_positive_mean = specificity[positive_mask].mean() if positive_count.item() > 0 else zero
    accuracy_positive_mean = accuracy[positive_mask].mean() if positive_count.item() > 0 else zero

    empty_correct = ((pred_sum == 0) & empty_gt_mask).float().sum()
    empty_frame_accuracy = empty_correct / empty_count.clamp_min(1).float()

    return {
        'dice_mean': dice.mean(),
        'iou_mean': iou.mean(),
        'dice_positive_mean': dice_positive_mean,
        'iou_positive_mean': iou_positive_mean,
        'precision_positive_mean': precision_positive_mean,
        'recall_positive_mean': recall_positive_mean,
        'specificity_positive_mean': specificity_positive_mean,
        'accuracy_positive_mean': accuracy_positive_mean,
        'empty_frame_accuracy': empty_frame_accuracy,
        'positive_count': positive_count,
        'empty_count': empty_count,
        'sample_count': torch.tensor(pred.shape[0], device=pred.device, dtype=torch.long),
    }



def _hd95_single(pred_np: np.ndarray, target_np: np.ndarray) -> float:
    """Compute 95th-percentile Hausdorff distance for a single 2-D binary pair.

    If both masks are empty, returns 0. If only one is empty, returns the
    maximum spatial diagonal as a conservative upper bound.
    """
    pred_bool = pred_np.astype(bool)
    target_bool = target_np.astype(bool)

    pred_any = pred_bool.any()
    target_any = target_bool.any()

    if not pred_any and not target_any:
        return 0.0
    if not pred_any or not target_any:
        return float(np.sqrt(pred_np.shape[0] ** 2 + pred_np.shape[1] ** 2))

    # Surface distances: distance from boundary of A to nearest boundary of B
    pred_border = pred_bool & ~_erode_mask(pred_bool)
    target_border = target_bool & ~_erode_mask(target_bool)

    # Fall back to full mask if border is empty (single-pixel objects)
    if not pred_border.any():
        pred_border = pred_bool
    if not target_border.any():
        target_border = target_bool

    dt_target = distance_transform_edt(~target_bool)
    dt_pred = distance_transform_edt(~pred_bool)

    dist_pred_to_target = dt_target[pred_border]
    dist_target_to_pred = dt_pred[target_border]

    all_distances = np.concatenate([dist_pred_to_target, dist_target_to_pred])
    return float(np.percentile(all_distances, 95))


def _erode_mask(mask: np.ndarray) -> np.ndarray:
    """Morphological erosion via min-pool equivalent (3x3)."""
    padded = np.pad(mask, 1, mode='constant', constant_values=False)
    eroded = (
        padded[:-2, :-2] & padded[:-2, 1:-1] & padded[:-2, 2:]
        & padded[1:-1, :-2] & padded[1:-1, 1:-1] & padded[1:-1, 2:]
        & padded[2:, :-2] & padded[2:, 1:-1] & padded[2:, 2:]
    )
    return eroded


def compute_hd95_batch(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute HD95 over a batch, returning mean over positive samples.

    Runs on CPU / numpy – intended for validation only.
    """
    pred_bin = (torch.sigmoid(pred) > threshold).float()
    pred_np = pred_bin.detach().cpu().numpy()
    target_np = target.detach().cpu().float().numpy()

    # Flatten spatial to 2-D per sample (B, H, W)
    if pred_np.ndim == 4:
        pred_np = pred_np[:, 0]
    if target_np.ndim == 4:
        target_np = target_np[:, 0]

    hd95_values = []
    for i in range(pred_np.shape[0]):
        t = target_np[i]
        if t.sum() == 0:
            continue  # skip empty GT
        hd95_values.append(_hd95_single(pred_np[i], t))

    if not hd95_values:
        return {'hd95_positive_mean': 0.0}

    return {'hd95_positive_mean': float(np.mean(hd95_values))}


def compute_auc_batch(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, float]:
    """Compute pixel-level AUC-ROC over positive-GT samples in a batch.

    Uses soft sigmoid predictions (before thresholding).
    Runs on CPU – intended for validation only.
    """
    pred_prob = torch.sigmoid(pred).detach().cpu().numpy()
    target_np = target.detach().cpu().float().numpy()

    if pred_prob.ndim == 4:
        pred_prob = pred_prob[:, 0]
    if target_np.ndim == 4:
        target_np = target_np[:, 0]

    auc_values = []
    for i in range(pred_prob.shape[0]):
        t_flat = target_np[i].ravel()
        p_flat = pred_prob[i].ravel()
        # Need both classes present for AUC
        unique = np.unique(t_flat)
        if len(unique) < 2:
            continue
        # Manual AUC via trapezoidal rule on sorted predictions
        auc_val = _fast_pixel_auc(p_flat, t_flat)
        if not math.isnan(auc_val):
            auc_values.append(auc_val)

    if not auc_values:
        return {'auc_positive_mean': 0.0}

    return {'auc_positive_mean': float(np.mean(auc_values))}


def _fast_pixel_auc(pred_flat: np.ndarray, target_flat: np.ndarray) -> float:
    """Compute AUC-ROC efficiently via sorting (no sklearn dependency).

    Uses the fact that AUC = P(score(pos) > score(neg)).
    """
    pos_scores = pred_flat[target_flat == 1]
    neg_scores = pred_flat[target_flat == 0]

    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return float('nan')

    # Subsample for speed when pixel count is very large
    max_samples = 50000
    if len(pos_scores) > max_samples:
        rng = np.random.RandomState(42)
        pos_scores = rng.choice(pos_scores, max_samples, replace=False)
    if len(neg_scores) > max_samples:
        rng = np.random.RandomState(42)
        neg_scores = rng.choice(neg_scores, max_samples, replace=False)

    # Mann-Whitney U statistic -> AUC
    # Sort-based O(n log n) implementation
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    all_scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
    order = np.argsort(all_scores, kind='mergesort')
    labels_sorted = labels[order]
    ranks = np.arange(1, len(all_scores) + 1, dtype=np.float64)
    pos_rank_sum = ranks[labels_sorted == 1].sum()
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2) / (float(n_pos) * n_neg)
    return float(auc)


def compute_validation_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    compute_expensive: bool = True,
) -> dict[str, torch.Tensor | float]:
    """Full validation metric suite combining fast GPU metrics + expensive CPU metrics.

    Returns a unified dict with all metrics. HD95 and AUC are float (CPU),
    others are torch.Tensor (GPU).
    """
    metrics: dict[str, torch.Tensor | float] = {}
    metrics.update(compute_segmentation_metrics(pred, target, threshold=threshold))

    if compute_expensive:
        metrics.update(compute_hd95_batch(pred, target, threshold=threshold))
        metrics.update(compute_auc_batch(pred, target))

    return metrics


def get_metric_threshold(config: dict, default_threshold: float = 0.5) -> float:
    """读取指标计算阈值"""
    metric_config = config.get('metrics', {})
    return float(metric_config.get('threshold', default_threshold))


def use_expensive_validation_metrics(config: dict) -> bool:
    """Run per-epoch HD95 and AUC when requested by the training protocol."""
    model = config.get('model', {})
    default = model.get('reconstruction_id') != 'teb_manuscript_pcf_urm_cd_rd_v2'
    return bool(config.get('metrics', {}).get('compute_expensive_validation', default))



def build_loss(config: dict, default_name: str = 'combined') -> nn.Module:
    """根据配置构建分割损失函数"""
    loss_config = config.get('loss', {})
    if not loss_config and isinstance(config.get('training'), dict):
        nested_loss = config['training'].get('loss')
        if isinstance(nested_loss, dict):
            loss_config = nested_loss

    loss_name = str(loss_config.get('name', 'auto')).lower()
    if loss_name in {'', 'auto'}:
        loss_name = default_name

    if loss_name == 'combined':
        loss_fn: nn.Module = CombinedLoss(
            dice_weight=float(loss_config.get('dice_weight', 0.5)),
            focal_weight=float(loss_config.get('focal_weight', 0.5)),
            focal_alpha=float(loss_config.get('focal_alpha', 0.25)),
            focal_gamma=float(loss_config.get('focal_gamma', 2.0)),
        )
    elif loss_name == 'dice':
        loss_fn = DiceLoss(smooth=float(loss_config.get('smooth', 1.0)))
    elif loss_name == 'focal':
        loss_fn = FocalLoss(
            alpha=float(loss_config.get('focal_alpha', 0.25)),
            gamma=float(loss_config.get('focal_gamma', 2.0)),
        )
    elif loss_name == 'tversky':
        loss_fn = TverskyLoss(
            alpha=float(loss_config.get('tversky_alpha', 0.3)),
            beta=float(loss_config.get('tversky_beta', 0.7)),
            smooth=float(loss_config.get('smooth', 1.0)),
        )
    elif loss_name == 'teb_bce_dice':
        loss_fn = WeightedSegmentationLoss(
            nn.BCEWithLogitsLoss(), DiceLoss(smooth=float(loss_config.get('smooth', 1.0))),
            float(loss_config['bce_weight']), float(loss_config['dice_weight']),
        )
    elif loss_name in {'focal_tversky', 'focaltversky', 'teb_ft_boundary', 'teb_ft_hd'}:
        loss_fn = FocalTverskyLoss(
            alpha=float(loss_config.get('tversky_alpha', 0.3)),
            beta=float(loss_config.get('tversky_beta', 0.7)),
            gamma=float(loss_config.get('focal_tversky_gamma', 1.33)),
            smooth=float(loss_config.get('smooth', 1.0)),
            exponent_convention=str(loss_config.get('focal_tversky_exponent', 'gamma')),
        )
        if loss_name == 'teb_ft_boundary':
            loss_fn = WeightedSegmentationLoss(
                loss_fn, BoundaryLoss(theta0=float(loss_config['boundary_boost'])),
                1.0, float(loss_config['auxiliary_weight']),
            )
        elif loss_name == 'teb_ft_hd':
            loss_fn = WeightedSegmentationLoss(
                loss_fn, HausdorffDistanceSurrogate(float(loss_config['distance_scale_pixels'])),
                1.0, float(loss_config['auxiliary_weight']),
            )
    elif loss_name == 'compound':
        loss_fn = CompoundLoss(
            tversky_alpha=float(loss_config.get('tversky_alpha', 0.2)),
            tversky_beta=float(loss_config.get('tversky_beta', 0.8)),
            focal_tversky_gamma=float(loss_config.get('focal_tversky_gamma', 1.33)),
            bce_pos_weight=float(loss_config.get('bce_pos_weight', 25.0)),
            dice_weight=float(loss_config.get('dice_weight', 0.2)),
            focal_tversky_weight=float(loss_config.get('focal_tversky_weight', 0.4)),
            bce_weight=float(loss_config.get('bce_weight', 0.25)),
            boundary_weight=float(loss_config.get('boundary_weight', 0.15)),
            smooth=float(loss_config.get('smooth', 1.0)),
        )
    elif loss_name in {'dicece', 'dice_ce'}:
        if DiceCELoss is None:
            raise ImportError('MONAI is required to use DiceCELoss. Install monai>=1.5.1 first.')
        loss_fn = DiceCELoss(sigmoid=True, squared_pred=True, reduction='mean')
    else:
        raise ValueError(f'Unsupported loss function: {loss_name}')

    empty_frame_fp_weight = float(loss_config.get('empty_frame_fp_weight', 0.0))
    if empty_frame_fp_weight > 0:
        loss_fn = EmptyFrameFalsePositivePenaltyLoss(loss_fn, weight=empty_frame_fp_weight)

    return loss_fn



def dice_coefficient(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    positive_only: bool = False,
) -> float:
    """计算Dice系数。默认按样本平均，空帧空预测记为1。"""
    metrics = compute_segmentation_metrics(pred, target, threshold=threshold)
    key = 'dice_positive_mean' if positive_only else 'dice_mean'
    return float(metrics[key].item())



def iou_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    positive_only: bool = False,
) -> float:
    """计算IoU。默认按样本平均，空帧空预测记为1。"""
    metrics = compute_segmentation_metrics(pred, target, threshold=threshold)
    key = 'iou_positive_mean' if positive_only else 'iou_mean'
    return float(metrics[key].item())


def axial_jitter(tube_params) -> float:
    """TC-C2F3D offline eval metric: variance of center displacement across
    consecutive active depth slices, used to compare smoothness_weight=0 vs
    >0 ablations (not used as a training loss).

    Accepts a (D, 5) or (B, D, 5) array/tensor of [cy, cx, ry, rx, active].
    Displacement is only measured between pairs of consecutive slices that
    are both active, mirroring tube_loss's smoothness term. Returns the
    variance of the per-pair center displacement magnitude, or 0.0 if fewer
    than 2 such pairs exist.
    """
    if isinstance(tube_params, torch.Tensor):
        tube_params = tube_params.detach().cpu().numpy()
    tube_params = np.asarray(tube_params, dtype=np.float64)

    if tube_params.ndim == 2:
        tube_params = tube_params[None, ...]

    displacements = []
    for sample in tube_params:
        active = sample[:, 4] > 0.5
        centers = sample[:, :2]
        both_active = active[:-1] & active[1:]
        if not both_active.any():
            continue
        diffs = centers[1:] - centers[:-1]
        magnitude = np.linalg.norm(diffs, axis=1)
        displacements.extend(magnitude[both_active].tolist())

    if len(displacements) < 2:
        return 0.0
    return float(np.var(displacements))
