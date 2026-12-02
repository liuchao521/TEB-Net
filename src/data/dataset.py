"""
IVUS脂质斑块数据集 (支持 2D 和 2.5D)
"""
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Tuple
import albumentations as A
from albumentations.pytorch import ToTensorV2


class IVUSDataset(Dataset):
    """IVUS脂质斑块分割数据集"""

    def __init__(
        self,
        data_list: List[Dict],
        transform: Optional[A.Compose] = None,
        mode: str = 'train',
        is_25d: bool = False,
        preprocessing_config: Optional[Dict] = None,
        load_coarse_mask: bool = False,
        temporal_radius: int = 1,
    ):
        self.data_list = data_list
        self.transform = transform
        self.mode = mode
        self.is_25d = is_25d
        self.preprocessing_config = preprocessing_config or {}
        self.load_coarse_mask = load_coarse_mask
        # temporal_radius=1 → 3 frames (t-1,t,t+1), =2 → 5 frames, etc.
        self.temporal_radius = temporal_radius if is_25d else 0

        self.patient_frames = {}
        for item in self.data_list:
            patient_id = item['patient_id']
            if patient_id not in self.patient_frames:
                self.patient_frames[patient_id] = {}
            self.patient_frames[patient_id][item['frame_idx']] = item

    def __len__(self):
        return len(self.data_list)

    def _load_numpy_image(self, path: str) -> np.ndarray:
        image = np.load(path).astype(np.float32)
        clip_range = self.preprocessing_config.get('clip_range')
        if clip_range and len(clip_range) == 2:
            clip_min = float(clip_range[0])
            clip_max = float(clip_range[1])
            image = np.clip(image, clip_min, clip_max)
        else:
            clip_min = clip_max = None

        if self.preprocessing_config.get('normalize', False):
            if image.min() >= 0.0 and image.max() <= 1.0:
                return image

            if clip_min is not None and clip_max is not None and clip_max > clip_min:
                image = (image - clip_min) / (clip_max - clip_min)
            else:
                image_min = float(image.min())
                image_max = float(image.max())
                if image_max > image_min:
                    image = (image - image_min) / (image_max - image_min)
                else:
                    image = np.zeros_like(image, dtype=np.float32)
        elif image.max() > 1.0:
            image = image / 255.0
        return image

    def __getitem__(self, idx):
        data_info = self.data_list[idx]
        patient_id = data_info['patient_id']
        frame_idx = data_info['frame_idx']

        image_t = self._load_numpy_image(data_info['image'])
        mask_t = np.load(data_info['mask']).astype(np.float32)
        mask_t = (mask_t > 0.5).astype(np.float32)

        # 加载粗分割 mask
        coarse_mask_t = None
        if self.load_coarse_mask:
            coarse_path = data_info.get('coarse_mask')
            if coarse_path and Path(coarse_path).exists():
                coarse_mask_t = np.load(coarse_path).astype(np.float32)
            else:
                coarse_mask_t = np.zeros_like(mask_t)

        if self.is_25d:
            frames = []
            for offset in range(-self.temporal_radius, self.temporal_radius + 1):
                neighbor_info = self.patient_frames[patient_id].get(frame_idx + offset)
                if neighbor_info is not None:
                    frames.append(self._load_numpy_image(neighbor_info['image']))
                else:
                    frames.append(np.copy(image_t))
            image_combined = np.stack(frames, axis=-1)  # (H, W, num_frames)
        else:
            image_combined = image_t

        if self.transform:
            if coarse_mask_t is not None:
                augmented = self.transform(image=image_combined, mask=mask_t, coarse_mask=coarse_mask_t)
                coarse_mask_out = augmented['coarse_mask']
            else:
                augmented = self.transform(image=image_combined, mask=mask_t)
                coarse_mask_out = None
            image = augmented['image']
            mask = augmented['mask']
        else:
            coarse_mask_out = coarse_mask_t
            if self.is_25d:
                image = torch.from_numpy(image_combined.transpose(2, 0, 1))
            else:
                image = torch.from_numpy(image_combined).unsqueeze(0)
            mask = torch.from_numpy(mask_t).unsqueeze(0)

        if mask.ndim == 2:
            mask = mask.unsqueeze(0)

        frame_label = torch.tensor(float(mask_t.sum() > 0), dtype=torch.float32)

        result = {
            'image': image.float(),
            'mask': mask.float(),
            'frame_label': frame_label,
            'patient_id': patient_id,
            'frame_idx': frame_idx,
        }

        if coarse_mask_out is not None:
            if isinstance(coarse_mask_out, np.ndarray):
                coarse_mask_out = torch.from_numpy(coarse_mask_out)
            if coarse_mask_out.ndim == 2:
                coarse_mask_out = coarse_mask_out.unsqueeze(0)
            result['coarse_mask'] = coarse_mask_out.float()

        return result


def _get_image_size(config: Dict) -> Tuple[int, int]:
    preprocessing = config.get('preprocessing', {})
    image_size = preprocessing.get('image_size', [512, 512])
    return int(image_size[0]), int(image_size[1])


def _get_crop_size(config: Dict) -> Optional[Tuple[int, int]]:
    preprocessing = config.get('preprocessing', {})
    crop_size = preprocessing.get('crop_size')
    if not crop_size:
        return None
    return int(crop_size[0]), int(crop_size[1])


def _build_spatial_transforms(config: Dict, include_resize: bool = True) -> List[A.BasicTransform]:
    transforms: List[A.BasicTransform] = []
    crop_size = _get_crop_size(config)
    if crop_size:
        transforms.append(A.CenterCrop(height=crop_size[0], width=crop_size[1], p=1.0))

    if include_resize:
        image_size = _get_image_size(config)
        transforms.append(A.Resize(image_size[0], image_size[1]))
    return transforms


def get_train_transforms(config: Dict) -> A.Compose:
    """训练集数据增强"""
    aug_config = config['augmentation']['train']

    transforms: List[A.BasicTransform] = _build_spatial_transforms(config, include_resize=False)
    transforms.extend([
        A.Rotate(limit=aug_config['random_rotation'], border_mode=0, p=0.5),
        A.RandomScale(
            scale_limit=(aug_config['random_scale'][0] - 1, aug_config['random_scale'][1] - 1),
            p=0.5,
        ),
        A.RandomBrightnessContrast(
            brightness_limit=aug_config['random_brightness'],
            contrast_limit=(aug_config['random_contrast'][0] - 1, aug_config['random_contrast'][1] - 1),
            p=0.5,
        ),
        A.GaussNoise(std_range=(0, aug_config['gaussian_noise'] ** 0.5), p=0.3),
    ])
    if aug_config.get('elastic_transform', False):
        transforms.append(A.ElasticTransform(alpha=120, sigma=120 * 0.05, p=0.4))
    if aug_config.get('horizontal_flip', False):
        transforms.append(A.HorizontalFlip(p=0.5))
    if aug_config.get('vertical_flip', False):
        transforms.append(A.VerticalFlip(p=0.5))

    # 训练时随机遮挡矩形区域。
    transforms.append(A.CoarseDropout(num_holes_range=(1, 4), hole_height_range=(32, 64), hole_width_range=(32, 64), p=0.3))

    if 'random_gamma' in aug_config:
        gamma_range = aug_config['random_gamma']
        transforms.append(A.RandomGamma(gamma_limit=(gamma_range[0] * 100, gamma_range[1] * 100), p=0.3))

    image_size = _get_image_size(config)
    transforms.append(A.Resize(image_size[0], image_size[1]))
    transforms.append(ToTensorV2())
    return A.Compose(transforms, additional_targets={'coarse_mask': 'mask'})


def get_val_transforms(config: Dict) -> A.Compose:
    """验证/测试集变换"""
    transforms: List[A.BasicTransform] = _build_spatial_transforms(config)
    transforms.append(ToTensorV2())
    return A.Compose(transforms, additional_targets={'coarse_mask': 'mask'})
