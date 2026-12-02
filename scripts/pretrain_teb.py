"""Pretrain TEB-Net by reconstructing masked IVUS images from training cases."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import torch
from torch import distributed as dist
from torch.nn import functional as F
from torch.utils.data import DataLoader, DistributedSampler
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.results import file_sha256, write_json
from src.data.dataset import IVUSDataset
from src.models import create_segmentation_model


class UnlabelledIVUS(IVUSDataset):
    """Reuse intensity loading while reading only the image for reconstruction."""

    def __getitem__(self, index):
        image = self._load_numpy_image(self.data_list[index]["image"])
        return torch.from_numpy(image).unsqueeze(0)


def training_images(splits: dict, extra_fah: Path | None, per_case: int, seed: int) -> list[dict]:
    included = defaultdict(set)
    for split in ("train", "val", "test"):
        for row in splits[split]:
            included[split].add((row["hospital"], int(row["patient_id"])))
    if not included["train"] or (
        included["train"] & (included["val"] | included["test"])
        or any(center not in ("一附院", "中医院", "FAH", "TCMH") for center, _ in included["train"])
    ):
        raise ValueError("Pretraining requires internal training cases disjoint from held-out cases")
    if per_case < 0 or (per_case and extra_fah is None):
        raise ValueError("Specify the FAH image root when sampling extra frames")
    rows = [{**row, "image": str(ROOT / row["image"])} for row in splits["train"]]
    seen = {(row["hospital"], int(row["patient_id"]), int(row["frame_idx"])) for row in rows}
    if len(seen) != len(rows):
        raise ValueError("Duplicate frame in the training list")
    if per_case:
        rng = np.random.default_rng(seed)
        for center, case in sorted(included["train"]):
            if center not in ("一附院", "FAH"):
                continue
            directory = extra_fah / f"patient_{case}" / "images"
            candidates = []
            for path in sorted(directory.glob("frame_*.npy")):
                name = re.fullmatch(r"frame_(\d+)\.npy", path.name)
                if name and path.is_file():
                    index = int(name[1])
                    if (center, case, index) not in seen:
                        candidates.append((index, path))
            if len(candidates) < per_case:
                raise ValueError("An included FAH case has insufficient verified full-sequence images")
            for position in sorted(rng.choice(len(candidates), per_case, replace=False).tolist()):
                index, path = candidates[position]
                rows.append({"hospital": center, "patient_id": case, "frame_idx": index, "image": str(path)})
    if any(not Path(row["image"]).is_file() for row in rows):
        raise ValueError("A selected pretraining image is missing")
    return rows


def reconstruction_loss(model, clean: torch.Tensor, block_size: int, mask_ratio: float,
                        edge_weight: float = 0.0) -> torch.Tensor:
    height, width = clean.shape[-2:]
    blocks = torch.rand(clean.shape[0], 1, height // block_size, width // block_size, device=clean.device)
    masked = F.interpolate((blocks < mask_ratio).float(), size=(height, width), mode="nearest")
    prediction = model(torch.where(masked.bool(), 0.5, clean)).sigmoid()
    residual = prediction - clean
    pixel_loss = (residual.abs() * masked).sum() / masked.sum().clamp_min(1)
    if edge_weight == 0:
        return pixel_loss
    # Include intensity transitions with at least one masked endpoint.
    horizontal = torch.maximum(masked[..., 1:], masked[..., :-1])
    vertical = torch.maximum(masked[..., 1:, :], masked[..., :-1, :])
    edge_error = ((residual.diff(dim=-1).abs() * horizontal).sum() +
                  (residual.diff(dim=-2).abs() * vertical).sum())
    n_edges = horizontal.sum() + vertical.sum()
    return pixel_loss + edge_weight * edge_error / n_edges.clamp_min(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--extra-fah-root", type=Path)
    parser.add_argument("--extra-per-fah-case", default=0, type=int)
    parser.add_argument("--size", default=256, type=int)
    parser.add_argument("--batch-size", default=4, type=int)
    parser.add_argument("--epochs", default=8, type=int)
    parser.add_argument("--edge-loss-weight", default=0.0, type=float,
                        help="Additional weight for reconstructing local intensity differences")
    parser.add_argument("--check-batches", action="store_true")
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    if min(args.epochs, args.batch_size) < 1 or args.size < 64 or args.size % 32:
        parser.error("Positive epochs and batch size, and image size divisible by 32 and at least 64, are required")
    if not np.isfinite(args.edge_loss_weight) or args.edge_loss_weight < 0:
        parser.error("Edge loss weight must be finite and nonnegative")
    if settings["model"].get("ablation_variant", "B0") != "B0":
        parser.error("Use the B0 segmentation config")
    if args.output.exists():
        parser.error("Output already exists")

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if world > 1:
        dist.init_process_group("nccl")
    try:
        device = torch.device("cuda", local_rank)
        seed = settings["data"]["seed"]
        torch.manual_seed(seed)
        split_file = ROOT / settings["data"]["data_splits_file"]
        rows = training_images(json.loads(split_file.read_text()), args.extra_fah_root, args.extra_per_fah_case, seed)
        dataset = UnlabelledIVUS(rows, preprocessing_config=settings["preprocessing"])
        sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=seed, drop_last=True)
        loader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, num_workers=2,
                            pin_memory=True, persistent_workers=True, drop_last=True)
        if not len(loader):
            raise ValueError("Pretraining loader has no complete batch")
        model = create_segmentation_model("teb_net").to(device)
        model.input_size = (args.size, args.size)
        wrapped = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank]) if world > 1 else model
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        torch.manual_seed(seed + rank)
        mask_ratio, block_size = 0.4, 16
        summary = {
            "method": "masked_ivus_reconstruction", "reconstruction_id": model.model.reconstruction_id,
            "ablation_variant": "B0", "data_splits_sha256": file_sha256(split_file),
            "source_sha256": file_sha256(__file__), "seed": seed, "precision": "fp32",
            "selection": "training cases only", "image_list_sha256": hashlib.sha256(
                json.dumps(rows, sort_keys=True).encode()).hexdigest(),
            "counts_by_site": dict(Counter(row["hospital"] for row in rows)),
            "n_cases": len({(row["hospital"], row["patient_id"]) for row in rows}),
            "size": args.size, "mask_ratio": mask_ratio, "mask_block_size": block_size,
            "edge_loss_weight": args.edge_loss_weight,
            "requested_epochs": args.epochs, "extra_per_fah_case": args.extra_per_fah_case,
            "per_device_batch_size": args.batch_size, "devices": world, "epoch_losses": [],
        }
        if rank == 0:
            print(f"Reconstruction cohort: {len(rows)} frames, {summary['n_cases']} training cases", flush=True)
        for epoch in range(args.epochs):
            sampler.set_epoch(epoch)
            total = torch.zeros((), device=device)
            for step, images in enumerate(loader, 1):
                clean = F.interpolate(images.to(device, non_blocking=True), size=model.input_size,
                                      mode="bilinear", align_corners=False, antialias=True)
                optimizer.zero_grad(set_to_none=True)
                loss = reconstruction_loss(wrapped, clean, block_size, mask_ratio, args.edge_loss_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                total += loss.detach()
                if args.check_batches and step == 2:
                    if rank == 0:
                        print(f"Pretraining batch check passed: 2 optimizer steps, loss={loss.item():.6f}", flush=True)
                    return
            if world > 1:
                dist.all_reduce(total)
            mean = total.item() / (len(loader) * world)
            summary["epoch_losses"].append(mean)
            if rank == 0:
                metric = "masked objective" if args.edge_loss_weight else "masked MAE"
                print(f"Epoch {epoch + 1}/{args.epochs} {metric}={mean:.6f}", flush=True)
            scheduler.step()

        if rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            # The segmentation head is initialized by the fine-tuning model.
            weights = {name: value.cpu() for name, value in model.state_dict().items()
                       if not name.startswith("model.head.")}
            temporary = args.output.with_suffix(".tmp")
            torch.save({"state_dict": weights, "pretraining": summary}, temporary)
            temporary.replace(args.output)
            write_json(args.output.with_suffix(".json"), {**summary, "checkpoint_sha256": file_sha256(args.output)})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
