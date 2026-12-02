"""Build the positive-frame TEB cohort while reusing existing FAH annotations.

Cases are identified by site and the numeric NRRD filename stem. Spreadsheet
identifiers are tracked separately from the local imaging identifiers.
All subject-level manifests stay under the ignored data_processed directory.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import nrrd
import numpy as np


INTERNAL_SITES = ("一附院", "中医院")
EXTERNAL_SITE = "昌吉分院"
FORMAT_VERSION = "teb_positive_legacy_minmax_eps1e-8_v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def validate_headers(image: dict, mask: dict) -> tuple[int, int, int]:
    """Accept aligned 3-D, single-layer binary Slicer labels; fail otherwise."""
    sizes = tuple(int(v) for v in image["sizes"])
    if len(sizes) != 3 or tuple(mask["sizes"]) != sizes:
        raise ValueError("Expected matching 3-D image/mask sizes; cropped/4-D masks need explicit alignment")
    if image.get("space") != mask.get("space"):
        raise ValueError("Image/mask coordinate spaces differ")
    for key in ("space directions", "space origin"):
        if key not in image or key not in mask:
            raise ValueError("Missing image/mask spatial geometry")
        if not np.allclose(image[key], mask[key], rtol=0, atol=1e-6):
            raise ValueError("Image/mask spatial geometry differs")
    offset = mask.get("Segmentation_ReferenceImageExtentOffset", "0 0 0")
    if tuple(int(v) for v in offset.split()) != (0, 0, 0):
        raise ValueError("Nonzero Slicer extent offset needs explicit alignment")
    segment_keys = [k for k in mask if k.startswith("Segment") and k.endswith("_LabelValue")]
    if segment_keys != ["Segment0_LabelValue"] or str(mask[segment_keys[0]]) != "1":
        raise ValueError("Expected exactly one target segment with label value 1")
    if str(mask.get("Segment0_Layer", "0")) != "0":
        raise ValueError("Only a single segmentation layer is supported")
    return sizes


def binary_mask(path: Path, shape: tuple) -> np.ndarray:
    array, _ = nrrd.read(str(path))
    valid_dtype = np.issubdtype(array.dtype, np.integer) or array.dtype == np.bool_
    if (array.shape != tuple(shape) or not valid_dtype or
            int(array.min()) < 0 or int(array.max()) > 1):
        raise ValueError("Mask data must match the header and contain only labels 0/1")
    return array


def inventory(raw: Path, root: Path, cached: list[dict] | None = None) -> list[dict]:
    cases = []
    previous = {(c['hospital'], c['patient_id']): c for c in (cached or [])}
    for site in (*INTERNAL_SITES, EXTERNAL_SITE):
        folder = raw / site
        files = list(folder.rglob("*.nrrd"))
        images = sorted((p for p in files if not p.name.endswith(".seg.nrrd")),
                        key=lambda p: p.name)
        if not images:
            raise ValueError("One of the three required centers has no NRRD images")
        paired = set()
        identifiers = set()
        for image in images:
            if not image.stem.isdigit():
                raise ValueError("Expected numeric local imaging IDs; supply an explicit mapping for other names")
            patient_id = int(image.stem)
            if patient_id in identifiers:
                raise ValueError("Repeated imaging ID within a center; cannot assume independent patients")
            identifiers.add(patient_id)
            mask = image.with_name(image.stem + ".seg.nrrd")
            if not mask.is_file():
                raise ValueError("Unpaired image NRRD")
            paired.add(mask)
            shape = validate_headers(nrrd.read_header(str(image)), nrrd.read_header(str(mask)))
            digest = sha256(mask)
            record = previous.get((site, patient_id))
            if (record and record['mask_sha256'] == digest and record['shape'] == list(shape) and
                    record['image'] == relative(image, root) and record['mask'] == relative(mask, root)):
                indices = record['positive_frames']
            else:
                labels = binary_mask(mask, shape)
                indices = np.flatnonzero(np.any(labels != 0, axis=(0, 1))).tolist()
                del labels
            if not indices:
                raise ValueError("A case has no positive labels; positive-only cohort inclusion needs review")
            cases.append({"hospital": site, "patient_id": patient_id,
                          "image": relative(image, root), "mask": relative(mask, root),
                          "shape": list(shape), "positive_frames": indices,
                          "mask_sha256": digest})
        if paired != {p for p in files if p.name.endswith(".seg.nrrd")}:
            raise ValueError("Unpaired segmentation NRRD")
        print(f"Checked center {len({c['hospital'] for c in cases})}/3: {len(images)} paired cases", flush=True)
    return cases


def normalize_frame(frame: np.ndarray) -> np.ndarray:
    """Match the original process_patient_data expression, including epsilon."""
    if not np.isfinite(frame).all():
        raise ValueError("Nonfinite image intensities")
    return ((frame - frame.min()) / (frame.max() - frame.min() + 1e-8) * 255).astype(np.uint8)


def validate_reused(rows: list[dict], cases: list[dict], root: Path) -> None:
    expected = {(c["hospital"], c["patient_id"], i) for c in cases for i in c["positive_frames"]}
    observed = [(r["hospital"], int(r["patient_id"]), r["frame_idx"]) for r in rows]
    if len(set(observed)) != len(observed) or set(observed) != expected:
        raise ValueError("Existing positive-frame index does not match raw labels exactly")
    by_case = {(c["hospital"], c["patient_id"]): c for c in cases}
    grouped = {}
    for row in rows:
        grouped.setdefault((row["hospital"], int(row["patient_id"])), []).append(row)
    for number, (key, group) in enumerate(grouped.items(), 1):
        case = by_case[key]
        raw_mask = binary_mask(root / case["mask"], case["shape"])
        for row in group:
            if type(row["frame_idx"]) is not int:
                raise ValueError("Invalid reused frame index")
            image_path, mask_path = root / row["image"], root / row["mask"]
            image = np.load(image_path, mmap_mode="r", allow_pickle=False)
            mask = np.load(mask_path, allow_pickle=False)
            if image.shape != tuple(case["shape"][:2]) or image.dtype != np.uint8:
                raise ValueError("Existing image has unexpected shape/dtype")
            if not np.array_equal(mask, raw_mask[:, :, row["frame_idx"]]):
                raise ValueError("Existing mask differs from the corresponding raw annotation")
        if len(grouped) > 10 and number % 10 == 0:
            print(f"Validated existing annotations for {number}/{len(grouped)} cases", flush=True)


def assignments(cases: list[dict], existing: dict, seed: int) -> dict:
    """Keep all FAH assignments; add TCMH 70/15/15 with rounded held-out counts."""
    assignment = {}
    for split in ("train", "val", "test"):
        if not existing.get(split):
            raise ValueError("Existing FAH train/val/test splits must be nonempty")
        for row in existing[split]:
            key = (row["hospital"], int(row["patient_id"]))
            if key[0] != INTERNAL_SITES[0]:
                raise ValueError("The reused index must contain only FAH")
            if key in assignment and assignment[key] != split:
                raise ValueError("Patient overlap in the reused FAH splits")
            assignment[key] = split
    expected = {(c["hospital"], c["patient_id"]) for c in cases if c["hospital"] == INTERNAL_SITES[0]}
    if set(assignment) != expected:
        raise ValueError("Existing FAH patient identities differ from raw data")
    keys = sorted((c["hospital"], c["patient_id"]) for c in cases if c["hospital"] == INTERNAL_SITES[1])
    if len(keys) < 3:
        raise ValueError("At least three TCMH cases are needed for internal splitting")
    order = np.random.default_rng(seed).permutation(len(keys)).tolist()
    held_out = max(1, round(len(keys) * 0.15))
    for i, index in enumerate(order):
        assignment[keys[index]] = "test" if i < held_out else "val" if i < 2 * held_out else "train"
    for case in cases:
        if case["hospital"] == EXTERNAL_SITE:
            assignment[(case["hospital"], case["patient_id"])] = "external"
    return assignment


def save_case(case: dict, output: Path, root: Path) -> list[dict]:
    destination = output / "new_centers" / case["hospital"] / f"patient_{case['patient_id']}"
    rows = [{"hospital": case["hospital"], "patient_id": case["patient_id"], "frame_idx": i,
             "image": relative(destination / "images" / f"frame_{i:04d}.npy", root),
             "mask": relative(destination / "masks" / f"mask_{i:04d}.npy", root)}
            for i in case["positive_frames"]]
    signature = {"format": FORMAT_VERSION, "image_sha256": sha256(root / case["image"]),
                 "mask_sha256": case["mask_sha256"], "positive_frames": case["positive_frames"]}
    marker = destination / "complete.json"
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8")) != signature:
            raise ValueError("Prepared case provenance changed; choose a new output directory")
        # File existence alone is insufficient after an interrupted/corrupted copy.
        for row in rows:
            image = np.load(root / row["image"], mmap_mode="r", allow_pickle=False)
            mask = np.load(root / row["mask"], mmap_mode="r", allow_pickle=False)
            if (image.dtype != np.uint8 or image.shape != tuple(case["shape"][:2]) or
                    mask.shape != image.shape or mask.dtype != np.uint8 or
                    not np.isin(mask, (0, 1)).all() or not mask.any()):
                raise ValueError("Cached frame is invalid; repair the case before resuming")
        return rows
    image, header = nrrd.read(str(root / case["image"]))
    validate_headers(header, nrrd.read_header(str(root / case["mask"])))
    mask = binary_mask(root / case["mask"], case["shape"])
    if image.shape != tuple(case["shape"]):
        raise ValueError("Image payload does not match declared geometry")
    for row in rows:
        index = row["frame_idx"]
        for field, array in (("image", normalize_frame(image[:, :, index])),
                             ("mask", mask[:, :, index].astype(np.uint8))):
            path = root / row[field]
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.with_suffix(".tmp").open("wb") as handle:
                np.save(handle, array, allow_pickle=False)
            path.with_suffix(".tmp").replace(path)
    write_json(marker, signature)
    return rows


def build_cohort(*, root: Path, raw: Path, reuse: Path, output: Path,
                 seed: int = 42, mode: str = "audit") -> dict:
    if mode not in ("audit", "sample", "prepare"):
        raise ValueError("Unknown preparation mode")
    root = root.resolve()
    output = output.resolve()
    if output == reuse.resolve().parent or output == raw.resolve() or raw.resolve() in output.parents:
        raise ValueError("Use a dedicated output directory outside raw data and existing processed root")
    # Output paths must remain portable after copying the project to the server.
    relative(output, root)
    policy_file = output / "policy.json"
    cached_policy = json.loads(policy_file.read_text(encoding='utf-8')) if policy_file.exists() else {}
    cases = inventory(raw, root, cached_policy.get('cases') if cached_policy.get('format') == FORMAT_VERSION else None)
    existing = json.loads(reuse.read_text(encoding="utf-8"))
    assignment = assignments(cases, existing, seed)
    reused = [r for split in ("train", "val", "test") for r in existing[split]]
    validate_reused(reused, [c for c in cases if c["hospital"] == INTERNAL_SITES[0]], root)
    counts = []
    for site in (*INTERNAL_SITES, EXTERNAL_SITE):
        selected = [c for c in cases if c["hospital"] == site]
        counts.append({"site": site, "cases": len(selected),
                       "total_frames": sum(c["shape"][2] for c in selected),
                       "positive_frames": sum(len(c["positive_frames"]) for c in selected)})
    report = {"format": FORMAT_VERSION, "mode": mode, "seed": seed, "counts": counts,
              "reuse_splits_sha256": sha256(reuse), "external_site": EXTERNAL_SITE,
              "external_absent_from_training_and_validation": all(
                  split == "external" for (site, _), split in assignment.items() if site == EXTERNAL_SITE),
              "selection": "positive_label_frames_only; zero-mask frames not assumed clinically negative",
              "identity": "site + local imaging ID; no linkage to participant tables",
              "prepared": False}
    # A different seed/input must not silently rewrite an existing version.
    policy = {"format": FORMAT_VERSION, "seed": seed, "reuse_splits_sha256": sha256(reuse), "cases": cases}
    if policy_file.exists() and json.loads(policy_file.read_text(encoding="utf-8")) != policy:
        raise ValueError("Cohort definition changed; choose a new output directory")
    write_json(policy_file, policy)
    if mode == "sample":
        # Check the first two positive frames of one case per center against the FAH scaling rule where applicable.
        for site in (*INTERNAL_SITES, EXTERNAL_SITE):
            case = next(c for c in cases if c["hospital"] == site)
            sample_case = {**case, "positive_frames": case["positive_frames"][:2]}
            rows = save_case(sample_case, output / "sample", root)
            if site == INTERNAL_SITES[0]:
                for row in rows:
                    previous = next(r for r in reused if r["patient_id"] == row["patient_id"] and
                                    r["frame_idx"] == row["frame_idx"])
                    if not np.array_equal(np.load(root / previous["image"]), np.load(root / row["image"])):
                        raise ValueError("Reused FAH image scaling differs from the conversion rule")
        report["sample_cases_checked"] = 3
    elif mode == "prepare":
        internal = {label: list(existing[label]) for label in ("train", "val", "test")}
        external_rows = []
        pending = [c for c in cases if c["hospital"] != INTERNAL_SITES[0]]
        for i, case in enumerate(pending, 1):
            rows = save_case(case, output, root)
            split = assignment[(case["hospital"], case["patient_id"])]
            (external_rows if split == "external" else internal[split]).extend(rows)
            print(f"Prepared/revalidated additional case {i}/{len(pending)}", flush=True)
        external = {"train": internal["train"], "val": internal["val"], "test": external_rows}
        for document in (internal, external):
            keys = [{(r["hospital"], int(r["patient_id"])) for r in document[s]} for s in ("train", "val", "test")]
            if any(keys[i] & keys[j] for i in range(3) for j in range(i)):
                raise ValueError("Patient leakage in constructed cohort")
        if any(r["hospital"] == EXTERNAL_SITE for rows in internal.values() for r in rows):
            raise ValueError("External center entered an internal partition")
        write_json(output / "data_splits.json", internal)
        write_json(output / "data_splits_external.json", external)
        report["prepared"] = True
        report["splits"] = {}
        for label, rows in {**internal, "external": external_rows}.items():
            report["splits"][label] = {"frames": len(rows),
                                      "patients": len({(r["hospital"], r["patient_id"]) for r in rows}),
                                      "frames_by_site": dict(Counter(r["hospital"] for r in rows))}
        report["split_sha256"] = {name: sha256(output / name) for name in
                                  ("data_splits.json", "data_splits_external.json")}
    write_json(output / ("audit.json" if mode == "audit" else f"{mode}_report.json"), report)
    return report
