"""
Balanced Frame Sampler for handling imbalanced IVUS dataset.

Implements weighted sampling at frame level to balance positive and negative samples.
"""

import logging
import math
import os
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DistributedSampler, Sampler, WeightedRandomSampler

logger = logging.getLogger(__name__)


def _load_mask(mask_path: str) -> np.ndarray:
    if mask_path.endswith('.npy'):
        return np.load(mask_path)

    import nibabel as nib

    return nib.load(mask_path).get_fdata()


def analyze_frame_labels(
    data_list: List[Dict[str, Any]],
    min_positive_ratio: float = 0.001,
) -> Tuple[np.ndarray, int, int]:
    """
    Analyze frame labels once and classify them as positive/negative.

    Args:
        data_list: List of data items with mask paths.
        min_positive_ratio: Minimum positive-pixel ratio to treat a frame as positive.

    Returns:
        positive_flags: Boolean array marking positive frames.
        positive_count: Number of positive frames.
        negative_count: Number of negative frames.
    """
    logger.info(f"Computing frame labels for {len(data_list)} samples...")

    positive_flags: List[bool] = []
    positive_count = 0
    negative_count = 0

    for idx, item in enumerate(data_list):
        if idx % 5000 == 0:
            logger.info(f"Processing {idx}/{len(data_list)}...")

        mask = _load_mask(item['mask'])
        positive_pixels = np.sum(mask > 0)
        total_pixels = mask.size
        positive_ratio = positive_pixels / total_pixels if total_pixels > 0 else 0.0
        is_positive = positive_ratio >= min_positive_ratio

        positive_flags.append(is_positive)
        if is_positive:
            positive_count += 1
        else:
            negative_count += 1

    logger.info("Dataset composition:")
    logger.info(f"  Positive frames: {positive_count} ({positive_count / len(data_list) * 100:.1f}%)")
    logger.info(f"  Negative frames: {negative_count} ({negative_count / len(data_list) * 100:.1f}%)")

    return np.asarray(positive_flags, dtype=bool), positive_count, negative_count


def compute_frame_weights(
    data_list: List[Dict[str, Any]],
    min_positive_ratio: float = 0.001,
) -> Tuple[np.ndarray, int, int]:
    """
    Backward-compatible helper that returns unit weights plus dataset counts.
    """
    positive_flags, positive_count, negative_count = analyze_frame_labels(
        data_list,
        min_positive_ratio=min_positive_ratio,
    )
    weights = np.ones(len(positive_flags), dtype=np.float64)
    return weights, positive_count, negative_count


def _compute_patient_weights(data_list: List[Dict[str, Any]]) -> np.ndarray:
    patient_counts: Dict[str, int] = {}
    for item in data_list:
        patient_id = str(item.get('patient_id', 'unknown'))
        patient_counts[patient_id] = patient_counts.get(patient_id, 0) + 1

    weights = np.asarray(
        [1.0 / patient_counts[str(item.get('patient_id', 'unknown'))] for item in data_list],
        dtype=np.float64,
    )
    return weights


def _normalize_weights(weights: np.ndarray) -> np.ndarray:
    mean_weight = float(weights.mean()) if len(weights) > 0 else 0.0
    if mean_weight > 0:
        return weights / mean_weight
    return weights


def _compute_sequence_weights(data_list: List[Dict[str, Any]], positive_flags: np.ndarray) -> np.ndarray:
    patient_sequences: Dict[str, List[Tuple[int, int, bool]]] = {}
    for index, (item, is_positive) in enumerate(zip(data_list, positive_flags.tolist())):
        patient_id = str(item.get('patient_id', 'unknown'))
        frame_idx = int(item.get('frame_idx', index))
        patient_sequences.setdefault(patient_id, []).append((frame_idx, index, bool(is_positive)))

    weights = np.ones(len(data_list), dtype=np.float64)
    for sequences in patient_sequences.values():
        sequences.sort(key=lambda value: value[0])
        run_start = 0
        while run_start < len(sequences):
            prev_frame_idx, _, run_label = sequences[run_start]
            run_end = run_start + 1
            while run_end < len(sequences):
                frame_idx, _, label = sequences[run_end]
                if label != run_label or frame_idx != prev_frame_idx + 1:
                    break
                prev_frame_idx = frame_idx
                run_end += 1

            run_length = run_end - run_start
            for _, original_index, _ in sequences[run_start:run_end]:
                weights[original_index] = 1.0 / run_length
            run_start = run_end

    return weights


def create_balanced_sampler(dataset, sampling_config: Dict[str, Any]) -> Optional[WeightedRandomSampler]:
    """
    Create a balanced sampler for the dataset.

    Args:
        dataset: PyTorch dataset with data_list attribute.
        sampling_config: Configuration dict with keys:
            - strategy: 'weighted', 'balanced', or 'none'
            - positive_weight: Weight multiplier for positive samples (default: 12.0)
            - min_positive_ratio: Minimum ratio to consider positive (default: 0.001)
            - balance_by_patient: Whether to equalize contribution across patients.

    Returns:
        WeightedRandomSampler or None if strategy is 'none'.
    """
    strategy = sampling_config.get('strategy', 'none')
    if strategy == 'none':
        logger.info("No sampling strategy applied (using default shuffle)")
        return None

    positive_weight = float(sampling_config.get('positive_weight', 12.0))
    min_positive_ratio = float(sampling_config.get('min_positive_ratio', 0.001))
    balance_by_patient = bool(sampling_config.get('balance_by_patient', False))
    balance_by_sequence = bool(sampling_config.get('balance_by_sequence', False))

    logger.info(f"Creating {strategy} sampler with positive_weight={positive_weight}")

    positive_flags, positive_count, negative_count = analyze_frame_labels(
        dataset.data_list,
        min_positive_ratio=min_positive_ratio,
    )
    weights = np.ones(len(positive_flags), dtype=np.float64)

    if balance_by_patient:
        patient_weights = _compute_patient_weights(dataset.data_list)
        weights *= patient_weights
        logger.info("Applying patient-aware sampling weights")

    if balance_by_sequence:
        sequence_weights = _compute_sequence_weights(dataset.data_list, positive_flags)
        weights *= sequence_weights
        logger.info("Applying sequence-aware sampling weights")

    if strategy == 'weighted':
        weights[positive_flags] *= positive_weight
    elif strategy == 'balanced':
        pos_weight = 1.0 / positive_count if positive_count > 0 else 0.0
        neg_weight = 1.0 / negative_count if negative_count > 0 else 0.0
        weights[positive_flags] *= pos_weight
        weights[~positive_flags] *= neg_weight
    else:
        raise ValueError(f"Unknown sampling strategy: {strategy}")

    weights = _normalize_weights(weights)

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
    )

    logger.info("Sampler created successfully")
    logger.info(f"  Total samples: {len(weights)}")
    logger.info(f"  Weight range: [{weights.min():.4f}, {weights.max():.4f}]")
    logger.info(f"  Mean weight: {weights.mean():.4f}")

    return sampler


class DistributedSamplerWrapper(Sampler[int]):
    """
    Wrap a sampler for DDP training.

    For `WeightedRandomSampler`, this wrapper re-samples indices with a shared,
    epoch-aware seed so every rank slices the same global sampled sequence.
    """

    def __init__(
        self,
        sampler: Sampler,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.sampler = sampler
        self._num_replicas = num_replicas
        self._rank = rank
        self.shuffle = shuffle
        self.seed = int(seed)
        self.epoch = 0
        self._resolved = False

    def _resolve(self) -> None:
        if self._resolved:
            return

        if self._num_replicas is None:
            self._num_replicas = dist.get_world_size()
        if self._rank is None:
            self._rank = dist.get_rank()

        self.num_samples = math.ceil(len(self.sampler) / self._num_replicas)
        self.total_size = self.num_samples * self._num_replicas
        self._resolved = True

    def _sample_all_indices(self) -> List[int]:
        if isinstance(self.sampler, WeightedRandomSampler):
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            return torch.multinomial(
                self.sampler.weights,
                len(self.sampler),
                self.sampler.replacement,
                generator=generator,
            ).tolist()

        return list(self.sampler)

    def __iter__(self) -> Iterator[int]:
        self._resolve()

        indices = self._sample_all_indices()
        indices += indices[: (self.total_size - len(indices))]
        assert len(indices) == self.total_size

        indices = indices[self._rank:self.total_size:self._num_replicas]
        assert len(indices) == self.num_samples

        return iter(indices)

    def __len__(self) -> int:
        if not self._resolved:
            return len(self.sampler)
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


def _resolve_distributed_context() -> Tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size(), dist.get_rank()

    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', os.environ.get('LOCAL_RANK', '0')))
    return world_size, rank


def create_eval_sampler(dataset, use_ddp: bool, seed: int = 42) -> Optional[DistributedSampler]:
    """Create a deterministic distributed sampler for validation/test loaders."""
    if not use_ddp:
        return None

    num_replicas, rank = _resolve_distributed_context()
    if num_replicas <= 1:
        return None

    logger.info(f"Creating distributed eval sampler (world_size={num_replicas}, rank={rank})")
    return DistributedSampler(
        dataset,
        num_replicas=num_replicas,
        rank=rank,
        shuffle=False,
        seed=int(seed),
        drop_last=False,
    )


def wrap_sampler_for_ddp(
    sampler: Optional[Sampler],
    use_ddp: bool,
    seed: int = 42,
) -> Optional[Sampler]:
    """
    Wrap a sampler for DDP.

    Args:
        sampler: Base sampler (e.g. WeightedRandomSampler), or None.
        use_ddp: Whether DDP is enabled.
        seed: Shared seed used to keep per-rank weighted sampling aligned.

    Returns:
        Wrapped sampler for DDP, original sampler for single GPU, or None.
    """
    if sampler is None:
        return None

    if not use_ddp:
        return sampler

    logger.info("Wrapping sampler with DistributedSamplerWrapper for DDP")
    return DistributedSamplerWrapper(sampler, seed=seed)
