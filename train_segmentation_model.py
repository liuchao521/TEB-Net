"""Generic trainer for segmentation architectures listed in the project model zoo."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('ALBUMENTATIONS_DISABLE_VERSION_CHECK', '1')
os.environ.setdefault('MPLCONFIGDIR', str((Path('.cache') / 'matplotlib').resolve()))

import pytorch_lightning as pl
import torch
import torch.distributed as dist
import yaml
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy
from torch.utils.data import DataLoader

from src.data.dataset import IVUSDataset, get_train_transforms, get_val_transforms
from src.data.sampler import create_balanced_sampler, wrap_sampler_for_ddp
from src.models import create_segmentation_model, masks_to_boxes
from src.utils.metrics import (
    build_loss, compute_segmentation_metrics, compute_validation_metrics,
    get_metric_threshold, use_expensive_validation_metrics,
)


class SegmentationModelModule(pl.LightningModule):
    """Shared Lightning module for supervised segmentation models."""

    def __init__(self, config: dict, model_name: str):
        super().__init__()
        self.config = config
        self.model_name = model_name
        variant = config.get('model', {}).get('ablation_variant', 'B0')
        self.model = (create_segmentation_model(model_name, teb_variant=variant)
                      if variant != 'B0' else create_segmentation_model(model_name))
        size = int(config["model"].get("internal_size", 512))
        self.model.input_size = (size, size)
        self.criterion = build_loss(config, default_name='focal_tversky')
        self.metric_threshold = get_metric_threshold(config)
        self.expensive_validation = use_expensive_validation_metrics(config)
        self.save_hyperparameters(ignore=['model'])
        self._reset_val_accumulators()
        self._freeze_applied = False
        self._unfreeze_applied = False

    def _apply_freeze_patterns(self, patterns: list[str], freeze: bool) -> int:
        import re as _re
        regexes = [_re.compile(p) for p in patterns]
        n = 0
        for name, p in self.named_parameters():
            if any(r.search(name) for r in regexes):
                p.requires_grad = not freeze
                n += 1
        return n

    def _reset_val_accumulators(self) -> None:
        zero = torch.tensor(0.0)
        self.val_loss_sum = zero.clone()
        self.val_dice_all_sum = zero.clone()
        self.val_iou_all_sum = zero.clone()
        self.val_dice_pos_sum = zero.clone()
        self.val_iou_pos_sum = zero.clone()
        self.val_precision_pos_sum = zero.clone()
        self.val_recall_pos_sum = zero.clone()
        self.val_specificity_pos_sum = zero.clone()
        self.val_accuracy_pos_sum = zero.clone()
        self.val_hd95_sum = zero.clone()
        self.val_auc_sum = zero.clone()
        self.val_hd95_count = zero.clone()
        self.val_auc_count = zero.clone()
        self.val_empty_correct_sum = zero.clone()
        self.val_sample_count = zero.clone()
        self.val_positive_count = zero.clone()
        self.val_empty_count = zero.clone()

    def _reduce_sum(self, value: torch.Tensor) -> torch.Tensor:
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(value, op=dist.ReduceOp.SUM)
        return value

    def _reset_model_memory_bank(self) -> None:
        reset_memory_bank = getattr(self.model, 'reset_memory_bank', None)
        if callable(reset_memory_bank):
            reset_memory_bank()

    def _forward_model(self, images: torch.Tensor, masks: torch.Tensor | None = None):
        if getattr(self.model, 'requires_bbox_prompts', False):
            if masks is None:
                raise ValueError(f'{self.model_name} requires masks to derive bounding box prompts.')
            boxes = masks_to_boxes(masks)
            return self.model(images, boxes=boxes)
        return self.model(images)

    def _compute_loss_and_logits(self, outputs, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(outputs, (list, tuple)):
            output_heads = list(outputs)
        elif isinstance(outputs, torch.Tensor) and outputs.ndim == 5:
            output_heads = list(torch.unbind(outputs, dim=1))
        else:
            return self.criterion(outputs, masks), outputs

        main_output = output_heads[0]
        loss = self.criterion(main_output, masks)
        total_weight = 1.0
        aux_weight = 0.5

        for aux_output in output_heads[1:]:
            if aux_output.shape[2:] != masks.shape[2:]:
                aux_output = torch.nn.functional.interpolate(
                    aux_output,
                    size=masks.shape[2:],
                    mode='bilinear',
                    align_corners=False,
                )
            loss += aux_weight * self.criterion(aux_output, masks)
            total_weight += aux_weight
            aux_weight *= 0.5

        return loss / total_weight, main_output

    def forward(self, x: torch.Tensor):
        return self._forward_model(x)

    def on_train_epoch_start(self) -> None:
        self._reset_model_memory_bank()
        fs = self.config.get('training', {}).get('freeze_schedule')
        if not fs:
            return
        patterns = fs.get('patterns', [])
        freeze_until = int(fs.get('freeze_until_epoch', 0))
        if not self._freeze_applied and self.current_epoch == 0:
            n = self._apply_freeze_patterns(patterns, freeze=True)
            self._freeze_applied = True
            print(f'[freeze_schedule] epoch 0: froze {n} params matching {len(patterns)} patterns')
        if not self._unfreeze_applied and self.current_epoch >= freeze_until:
            n = self._apply_freeze_patterns(patterns, freeze=False)
            self._unfreeze_applied = True
            print(f'[freeze_schedule] epoch {self.current_epoch}: unfroze {n} params')

    def training_step(self, batch, batch_idx):
        images = batch['image']
        masks = batch['mask']

        outputs = self._forward_model(images, masks)
        loss, logits = self._compute_loss_and_logits(outputs, masks)
        metrics = compute_segmentation_metrics(logits, masks, threshold=self.metric_threshold)

        train_dice = metrics['dice_positive_mean'] if metrics['positive_count'].item() > 0 else metrics['dice_mean']
        train_iou = metrics['iou_positive_mean'] if metrics['positive_count'].item() > 0 else metrics['iou_mean']

        self.log('train_loss', loss, prog_bar=True, sync_dist=True)
        self.log('train_dice', train_dice, prog_bar=True, sync_dist=True)
        self.log('train_iou', train_iou, sync_dist=True)
        return loss

    def on_validation_epoch_start(self) -> None:
        self._reset_model_memory_bank()
        device = self.device if isinstance(self.device, torch.device) else torch.device('cpu')
        self.val_loss_sum = torch.zeros(1, device=device)
        self.val_dice_all_sum = torch.zeros(1, device=device)
        self.val_iou_all_sum = torch.zeros(1, device=device)
        self.val_dice_pos_sum = torch.zeros(1, device=device)
        self.val_iou_pos_sum = torch.zeros(1, device=device)
        self.val_precision_pos_sum = torch.zeros(1, device=device)
        self.val_recall_pos_sum = torch.zeros(1, device=device)
        self.val_specificity_pos_sum = torch.zeros(1, device=device)
        self.val_accuracy_pos_sum = torch.zeros(1, device=device)
        self.val_hd95_sum = torch.zeros(1, device=device)
        self.val_auc_sum = torch.zeros(1, device=device)
        self.val_hd95_count = torch.zeros(1, device=device)
        self.val_auc_count = torch.zeros(1, device=device)
        self.val_empty_correct_sum = torch.zeros(1, device=device)
        self.val_sample_count = torch.zeros(1, device=device)
        self.val_positive_count = torch.zeros(1, device=device)
        self.val_empty_count = torch.zeros(1, device=device)

    def validation_step(self, batch, batch_idx):
        images = batch['image']
        masks = batch['mask']

        outputs = self._forward_model(images, masks)
        loss, logits = self._compute_loss_and_logits(outputs, masks)
        metrics = compute_validation_metrics(
            logits, masks, threshold=self.metric_threshold, compute_expensive=self.expensive_validation,
        )

        sample_count = metrics['sample_count'].float()
        positive_count = metrics['positive_count'].float()
        empty_count = metrics['empty_count'].float()

        self.val_loss_sum += loss.detach() * sample_count
        self.val_dice_all_sum += metrics['dice_mean'].detach() * sample_count
        self.val_iou_all_sum += metrics['iou_mean'].detach() * sample_count
        self.val_sample_count += sample_count

        self.val_dice_pos_sum += metrics['dice_positive_mean'].detach() * positive_count
        self.val_iou_pos_sum += metrics['iou_positive_mean'].detach() * positive_count
        self.val_precision_pos_sum += metrics['precision_positive_mean'].detach() * positive_count
        self.val_recall_pos_sum += metrics['recall_positive_mean'].detach() * positive_count
        self.val_specificity_pos_sum += metrics['specificity_positive_mean'].detach() * positive_count
        self.val_accuracy_pos_sum += metrics['accuracy_positive_mean'].detach() * positive_count
        self.val_positive_count += positive_count

        if self.expensive_validation and positive_count.item() > 0:
            hd95_val = metrics['hd95_positive_mean']
            auc_val = metrics['auc_positive_mean']
            self.val_hd95_sum += float(hd95_val) * positive_count
            self.val_hd95_count += positive_count
            if float(auc_val) > 0:
                self.val_auc_sum += float(auc_val) * positive_count
                self.val_auc_count += positive_count

        self.val_empty_correct_sum += metrics['empty_frame_accuracy'].detach() * empty_count
        self.val_empty_count += empty_count
        return loss.detach()

    def on_validation_epoch_end(self) -> None:
        loss_sum = self._reduce_sum(self.val_loss_sum.clone())
        dice_all_sum = self._reduce_sum(self.val_dice_all_sum.clone())
        iou_all_sum = self._reduce_sum(self.val_iou_all_sum.clone())
        dice_pos_sum = self._reduce_sum(self.val_dice_pos_sum.clone())
        iou_pos_sum = self._reduce_sum(self.val_iou_pos_sum.clone())
        precision_pos_sum = self._reduce_sum(self.val_precision_pos_sum.clone())
        recall_pos_sum = self._reduce_sum(self.val_recall_pos_sum.clone())
        specificity_pos_sum = self._reduce_sum(self.val_specificity_pos_sum.clone())
        accuracy_pos_sum = self._reduce_sum(self.val_accuracy_pos_sum.clone())
        empty_correct_sum = self._reduce_sum(self.val_empty_correct_sum.clone())
        sample_count = self._reduce_sum(self.val_sample_count.clone()).clamp_min(1.0)
        positive_count = self._reduce_sum(self.val_positive_count.clone())
        empty_count = self._reduce_sum(self.val_empty_count.clone())

        val_loss = loss_sum / sample_count
        val_dice_all = dice_all_sum / sample_count
        val_iou_all = iou_all_sum / sample_count
        pos_denom = positive_count.clamp_min(1.0)
        val_dice_pos = dice_pos_sum / pos_denom
        val_iou_pos = iou_pos_sum / pos_denom
        val_precision = precision_pos_sum / pos_denom
        val_recall = recall_pos_sum / pos_denom
        val_specificity = specificity_pos_sum / pos_denom
        val_accuracy = accuracy_pos_sum / pos_denom
        val_empty_acc = empty_correct_sum / empty_count.clamp_min(1.0)

        if positive_count.item() == 0:
            val_dice_pos = val_dice_all
            val_iou_pos = val_iou_all

        self.log('val_loss', val_loss, prog_bar=True, sync_dist=False)
        self.log('val_dice', val_dice_pos, prog_bar=True, sync_dist=False)
        self.log('val_iou', val_iou_pos, sync_dist=False)
        self.log('val_precision', val_precision, sync_dist=False)
        self.log('val_recall', val_recall, sync_dist=False)
        self.log('val_specificity', val_specificity, sync_dist=False)
        self.log('val_accuracy', val_accuracy, sync_dist=False)
        if self.expensive_validation:
            hd95_sum = self._reduce_sum(self.val_hd95_sum.clone())
            auc_sum = self._reduce_sum(self.val_auc_sum.clone())
            hd95_count = self._reduce_sum(self.val_hd95_count.clone())
            auc_count = self._reduce_sum(self.val_auc_count.clone())
            self.log('val_hd95', hd95_sum / hd95_count.clamp_min(1.0), sync_dist=False)
            self.log('val_auc', auc_sum / auc_count.clamp_min(1.0), sync_dist=False)
        self.log('val_dice_all', val_dice_all, sync_dist=False)
        self.log('val_iou_all', val_iou_all, sync_dist=False)
        self.log('val_empty_acc', val_empty_acc, sync_dist=False)

    def configure_optimizers(self):
        opt_name = self.config['training'].get('optimizer', 'adam').lower()
        optimizer_cls = torch.optim.AdamW if opt_name == 'adamw' else torch.optim.Adam
        base_lr = self.config['training']['learning_rate']
        wd = self.config['training']['weight_decay']
        lr_groups = self.config['training'].get('lr_groups')
        if lr_groups:
            import re as _re
            compiled = [(g['mult'], _re.compile(g['pattern'])) for g in lr_groups]
            buckets: dict = {}
            for name, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                mult = 1.0
                for m, pat in compiled:
                    if pat.search(name):
                        mult = float(m)
                        break
                buckets.setdefault(mult, []).append(p)
            params = [{'params': v, 'lr': base_lr * k} for k, v in buckets.items()]
            print(f'[lr_groups] built {len(params)} groups: '
                  + ', '.join(f"x{m}={len(v)}" for m, v in sorted(buckets.items())))
            optimizer = optimizer_cls(params, lr=base_lr, weight_decay=wd)
        else:
            optimizer = optimizer_cls(self.parameters(), lr=base_lr, weight_decay=wd)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.config['training']['max_epochs'],
            eta_min=1e-6,
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch',
            },
        }


def load_config(config_path: str) -> dict:
    with open(config_path, 'r', encoding='utf-8') as handle:
        return yaml.safe_load(handle)


def build_trainer(config: dict, callbacks, logger, num_gpus: int, use_ddp: bool, train_sampler) -> pl.Trainer:
    strategy = 'auto'
    if use_ddp:
        strategy_name = config['hardware'].get('strategy', 'ddp')
        if strategy_name == 'ddp':
            strategy = DDPStrategy(
                find_unused_parameters=config['hardware'].get('find_unused_parameters', False),
            )
        else:
            strategy = strategy_name

    return pl.Trainer(
        max_epochs=config['training']['max_epochs'],
        accelerator=config['hardware']['accelerator'],
        devices=num_gpus,
        strategy=strategy,
        use_distributed_sampler=(train_sampler is None),
        sync_batchnorm=bool(config['hardware'].get('sync_batchnorm', False)) and use_ddp,
        precision='16-mixed' if config['hardware']['precision'] == '16-mixed' else 32,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=config['logging']['log_every_n_steps'],
        gradient_clip_val=config['training']['gradient_clip'],
        accumulate_grad_batches=config['training'].get('accumulate_grad_batches', 1),
        deterministic=False,
        benchmark=torch.cuda.is_available(),
        fast_dev_run=config['training'].get('fast_dev_run', False),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train a segmentation architecture on the IVUS dataset.')
    parser.add_argument('--config', default='configs/base_config.yaml', help='Path to YAML config file.')
    parser.add_argument('--model_name', required=True, help='Segmentation model name.')
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument('--pretrained', type=str, default=None,
                                help='Path to pretrained checkpoint for fine-tuning (weight-only loading).')
    initialization.add_argument('--masked-pretrained', type=Path,
                                help='TEB masked reconstruction weights with a fresh segmentation head.')
    parser.add_argument('--run_tag', type=str, default=None,
                        help='Override ckpt/log directory suffix, e.g. "route_a".')
    parser.add_argument('--check-batches', action='store_true',
                        help='Two actual training/validation batches; no checkpoint is saved.')
    return parser.parse_args()


def main():
    args = parse_args()
    Path(os.environ['MPLCONFIGDIR']).mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    if args.check_batches:
        config['training']['fast_dev_run'] = 2
    if args.model_name in ('teb_net', 'cmt_busnet', 'focaltransnet'):
        # DDP subprocesses enter this script directly rather than the wrapper.
        pl.seed_everything(int(config['data'].get('seed', 42)), workers=True)
    splits_file = Path(config['data'].get('data_splits_file', 'data_processed/data_splits.json'))

    if not splits_file.exists():
        raise FileNotFoundError(f'数据划分文件不存在: {splits_file}. 请先运行 python3 prepare_data.py')

    with splits_file.open('r', encoding='utf-8') as handle:
        splits = json.load(handle)

    print('=' * 60)
    print(f'训练模型: {args.model_name}')
    print('=' * 60)
    print(f"训练集: {len(splits['train'])} 帧")
    print(f"验证集: {len(splits['val'])} 帧")

    preprocessing_config = config.get('preprocessing', {})
    train_dataset = IVUSDataset(
        splits['train'],
        transform=get_train_transforms(config),
        mode='train',
        preprocessing_config=preprocessing_config,
    )
    val_dataset = IVUSDataset(
        splits['val'],
        transform=get_val_transforms(config),
        mode='val',
        preprocessing_config=preprocessing_config,
    )

    on_gpu = config['hardware']['accelerator'] == 'gpu'
    num_gpus = int(config['hardware'].get('gpus', 1)) if on_gpu else 1
    use_ddp = on_gpu and num_gpus > 1
    seed = int(config['data'].get('seed', 42))

    sampler = create_balanced_sampler(train_dataset, config.get('sampling', {}))
    train_sampler = wrap_sampler_for_ddp(sampler, use_ddp, seed=seed)

    loader_kwargs = {
        'batch_size': config['training']['batch_size'],
        'num_workers': config['training']['num_workers'],
        'pin_memory': torch.cuda.is_available(),
        'persistent_workers': config['training']['num_workers'] > 0,
    }

    train_loader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_kwargs,
    )

    model = SegmentationModelModule(config, args.model_name)

    if args.masked_pretrained:
        from src.analysis.results import file_sha256

        checkpoint = torch.load(args.masked_pretrained, map_location='cpu', weights_only=True)
        provenance = checkpoint['pretraining']
        if (args.model_name != 'teb_net' or
                provenance['method'] != 'masked_ivus_reconstruction' or
                provenance['reconstruction_id'] != config['model']['reconstruction_id'] or
                provenance['ablation_variant'] != config['model'].get('ablation_variant', 'B0') or
                provenance['data_splits_sha256'] != file_sha256(splits_file)):
            raise ValueError('Masked reconstruction weights must match the TEB model and training split')
        state = checkpoint['state_dict']
        fresh = model.model.state_dict()
        head = {key: value for key, value in fresh.items() if key.startswith('model.head.')}
        if not head or set(state) != set(fresh) - set(head):
            raise ValueError('Masked reconstruction must transfer exactly the parameters outside the segmentation head')
        model.model.load_state_dict({**state, **head}, strict=True)
        print('Loaded matched masked reconstruction weights and initialized the segmentation head', flush=True)
    elif args.pretrained:
        pretrained_path = Path(args.pretrained)
        if not pretrained_path.exists():
            raise FileNotFoundError(f'预训练模型不存在: {pretrained_path}')
        print(f'\n加载预训练权重: {pretrained_path}')
        ckpt = torch.load(str(pretrained_path), map_location='cpu')
        state_dict = ckpt.get('state_dict', ckpt)
        result = model.load_state_dict(state_dict, strict=False)
        print(f'  missing keys: {len(result.missing_keys)}, unexpected keys: {len(result.unexpected_keys)}')
        if result.missing_keys:
            print(f'  missing: {result.missing_keys[:5]}{"..." if len(result.missing_keys) > 5 else ""}')

    suffix = '_ft' if args.pretrained or args.masked_pretrained else ''
    if args.run_tag:
        suffix = f'_{args.run_tag}'
    checkpoint_dir = Path('checkpoints') / f'{args.model_name}{suffix}'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        filename=f'{args.model_name}{suffix}' + '-{epoch:02d}-{val_dice:.4f}',
        monitor='val_dice',
        mode='max',
        save_top_k=config['checkpoint']['save_top_k'],
        save_last=config['checkpoint']['save_last'],
        save_weights_only=config['checkpoint'].get('save_weights_only', False),
        verbose=True,
    )

    callbacks = [checkpoint_callback]

    # Periodic checkpoint (every N epochs) for post-training checkpoint selection
    save_every = config.get('checkpoint', {}).get('save_every_n_epochs', 0)
    if save_every and save_every > 0:
        periodic_dir = checkpoint_dir / 'periodic'
        periodic_dir.mkdir(parents=True, exist_ok=True)
        periodic_callback = ModelCheckpoint(
            dirpath=str(periodic_dir),
            filename=f'{args.model_name}{suffix}' + '-periodic-{epoch:02d}-{val_dice:.4f}',
            every_n_epochs=save_every,
            save_top_k=-1,
            verbose=False,
        )
        callbacks.append(periodic_callback)

    early_stop_callback = EarlyStopping(
        monitor='val_dice',
        patience=config['early_stopping']['patience'],
        mode='max',
        min_delta=config['early_stopping']['min_delta'],
        verbose=True,
    )
    callbacks.append(early_stop_callback)

    logger = TensorBoardLogger('logs', name=f'{args.model_name}{suffix}')

    trainer = build_trainer(
        config,
        callbacks=callbacks,
        logger=logger,
        num_gpus=num_gpus,
        use_ddp=use_ddp,
        train_sampler=train_sampler,
    )

    print('\n开始训练...')
    trainer.fit(model, train_loader, val_loader)
    if checkpoint_callback.best_model_path:
        print(f'\n训练完成！最佳模型: {checkpoint_callback.best_model_path}')
    else:
        print(f'\n训练完成！最后一个检查点: {checkpoint_callback.last_model_path}')


if __name__ == '__main__':
    main()
