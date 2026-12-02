"""Validate the published FAH image/mask pairs and rebuild their split index."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def build_index():
    cohort = {}
    seen = set()
    for split in ("train", "val", "test"):
        rows = []
        for folder in sorted((ROOT / "data" / "FAH" / split).glob("case_*")):
            case = int(folder.name.removeprefix("case_"))
            if case in seen:
                raise ValueError(f"Case appears in multiple splits: {folder.name}")
            seen.add(case)
            images = sorted(folder.glob("image_*.npy"))
            masks = {p.name for p in folder.glob("mask_*.npy")}
            if not images or {p.name.replace("image_", "mask_", 1) for p in images} != masks:
                raise ValueError(f"Unpaired frames in {folder.name}")
            for image_path in images:
                mask_path = folder / image_path.name.replace("image_", "mask_", 1)
                image = np.load(image_path, allow_pickle=False)
                mask = np.load(mask_path, allow_pickle=False)
                if image.dtype != np.uint8 or image.shape != (512, 512):
                    raise ValueError(f"Expected a 512 x 512 uint8 image: {image_path.name}")
                if mask.shape != image.shape or not np.array_equal(np.unique(mask), [0, 1]):
                    raise ValueError(f"Expected a positive binary mask: {mask_path.name}")
                rows.append(dict(patient_id=case, hospital="FAH",
                                 frame_idx=int(image_path.stem.split("_")[-1]),
                                 image=image_path.relative_to(ROOT).as_posix(),
                                 mask=mask_path.relative_to(ROOT).as_posix()))
        if not rows:
            raise ValueError(f"Empty split: {split}")
        cohort[split] = rows
    return cohort


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data_processed/data_splits.json"))
    file = parser.parse_args().output
    cohort = build_index()
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(cohort, indent=2) + "\n", encoding="utf-8")
    print({split: len(rows) for split, rows in cohort.items()})
