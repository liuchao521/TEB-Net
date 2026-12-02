"""Extract annotated frames from the released FAH pullbacks."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import nrrd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.teb_cohort import binary_mask, normalize_frame, sha256, validate_headers


def extract_case(record, stage, output):
    split, case = record["split"], record["case"]
    folder = ROOT / "data" / "FAH_NRRD" / split / case
    image_path = folder / "image.nrrd"
    mask_path = folder / "plaque.seg.nrrd"
    for path, key in ((image_path, "image_sha256"), (mask_path, "mask_sha256")):
        if not path.is_file() or sha256(path) != record[key]:
            raise ValueError(f"Missing or incorrect NRRD file: {path.relative_to(ROOT)}")
    image, header = nrrd.read(str(image_path))
    shape = validate_headers(header, nrrd.read_header(str(mask_path)))
    if shape != (512, 512, record["frames"]) or image.shape != shape or image.dtype != np.uint8:
        raise ValueError(f"Unexpected image dimensions or type in {case}")
    mask = binary_mask(mask_path, shape)
    indices = np.flatnonzero(np.any(mask, axis=(0, 1)))
    if len(indices) != record["annotated_frames"] or mask[364:, :52, :].any():
        raise ValueError(f"Unexpected annotation count or overlay overlap in {case}")

    relative = Path(split) / case
    (stage / relative).mkdir(parents=True)
    rows = []
    for index in indices.tolist():
        frame = normalize_frame(image[:, :, index])
        frame[364:, :52] = 0
        row = dict(patient_id=int(case.removeprefix("case_")), hospital="FAH", frame_idx=index)
        for key, array in (("image", frame), ("mask", mask[:, :, index])):
            path = relative / f"{key}_{index:04d}.npy"
            np.save(stage / path, array, allow_pickle=False)
            row[key] = (output / path).relative_to(ROOT).as_posix()
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data_processed/fah_nrrd"))
    output = (ROOT / parser.parse_args().output_dir).resolve()
    if ROOT not in output.parents or output.exists():
        parser.exit(2, "Choose a new output directory inside the repository.\n")
    records = json.loads((ROOT / "data/nrrd_subset.json").read_text())["cases"]
    splits = {key: [] for key in ("train", "val", "test")}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "frames"
        for record in records:
            splits[record["split"]].extend(extract_case(record, stage, output))
        (stage / "data_splits.json").write_text(json.dumps(splits, indent=2) + "\n")
        stage.rename(output)
    print(f"Saved {output / 'data_splits.json'}")
    print({split: len(rows) for split, rows in splits.items()})


if __name__ == "__main__":
    main()
