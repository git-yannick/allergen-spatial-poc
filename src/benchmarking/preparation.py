import logging
import re
from pathlib import Path
import cv2
import numpy as np
import yaml
from .common import BenchmarkError, digest, file_hash, load_image, package_versions, read_json, save_image, write_json
from .config import application_config
from .datasets import extract_labels, indexed_mask

LOG = logging.getLogger(__name__)


def preparation_key(config):
    return digest({"version": 2, "dataset": config["dataset"], "video": config["synthetic_video"],
                   "loader_version": package_versions().get("datasets"),
                   "app": application_config(config)})


def load_foodseg_rows(config, force=False):
    try:
        from datasets import DownloadConfig, load_dataset
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise BenchmarkError("Install dataset dependencies: python -m pip install -r requirements-benchmark.txt") from exc
    d = config["dataset"]
    try:
        map_path = hf_hub_download(d["repo_id"], "id2label.json", repo_type="dataset", revision=d["revision"],
                                   cache_dir=d["cache_dir"], force_download=force)
        mapping = read_json(map_path)
        # Materialize ONLY the validation split. Partial streaming scans triggered a native
        # Arrow thread-pool shutdown hang on the development Mac, even across library versions.
        # The maintained loader handles Hub file resolution/downloads; no direct data URLs.
        rows = load_dataset(d["repo_id"], data_files={d["split"]: f"data/{d['split']}-*"},
                            split=d["split"], revision=d["revision"],
                            cache_dir=d["cache_dir"], download_config=DownloadConfig(force_download=force),
                            # Card metadata also declares train; requesting validation alone
                            # must not require generating train. Our own cases verify masks,
                            # class IDs, geometry, and file hashes independently.
                            verification_mode="no_checks",
                            download_mode="force_redownload" if force else "reuse_dataset_if_exists")
        return rows.shuffle(seed=d["seed"]), mapping
    except Exception as exc:
        raise BenchmarkError(f"Cannot load {d['repo_id']} ({d['split']}): {exc}. Check internet access and install requirements-benchmark.txt; already prepared cases can run offline.") from exc


def select_examples(rows, class_map, config):
    """Seeded validation permutation; prefer actual annotated classes, not metadata guesses."""
    preferred, fallback, failures = [], [], []
    d = config["dataset"]
    iterator = iter(rows)
    for number in range(d["scan_limit"]):
        try:
            row = next(iterator)
        except StopIteration:
            break
        except Exception as exc:
            raise BenchmarkError(f"Dataset download/decoding failed: {exc}. Retry preparation with internet access.") from exc
        source_id = str(row.get("id", number))
        try:
            mask = indexed_mask(row["label"]).copy()
            ids, labels = extract_labels(mask, class_map)
            image = np.asarray(row["image"].convert("RGB"))
            if image.shape[:2] != mask.shape:
                raise BenchmarkError(f"Image/mask dimensions differ: {image.shape[:2]} vs {mask.shape}")
            if not labels:
                raise BenchmarkError("Annotation has no named foreground classes")
            item = (source_id, image.copy(), mask, ids, labels)
            (preferred if len(labels) >= d["min_classes"] else fallback).append(item)
            if len(preferred) >= d["num_cases"]:
                break
        except (KeyError, ValueError, OSError, BenchmarkError) as exc:
            failures.append({"source_id": source_id, "error": str(exc)})
            LOG.warning("Skipping unusable dataset row %s: %s", source_id, exc)
    selected = (preferred+fallback)[:d["num_cases"]]
    if not selected:
        raise BenchmarkError("No valid annotated cases were found. Verify the dataset split/class mapping or increase scan_limit.")
    return selected, failures


def prepare_foodseg(config, force=False, rows=None, class_map=None, source_fingerprint=None):
    root = Path(config["dataset"]["root"]) / "foodseg103"
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    fingerprint = preparation_key(config)
    if source_fingerprint is not None:
        fingerprint = digest({"preparation": fingerprint, "provided_source": source_fingerprint})
    if manifest_path.exists() and not force:
        manifest = read_json(manifest_path)
        if manifest.get("preparation_key") == fingerprint:
            try:
                if file_hash(root / "id2label.json") != manifest["class_map_hash"]:
                    raise ValueError("Class mapping changed")
                for entry in manifest["cases"]:
                    for relative, expected in entry["file_hashes"].items():
                        if file_hash(root / entry["directory"] / relative) != expected:
                            raise ValueError("Prepared file hash changed")
                LOG.info("Reusing %d verified prepared cases in %s", len(manifest["cases"]), root)
                return manifest
            except (OSError, ValueError, KeyError):
                LOG.warning("Prepared data are incomplete or changed; rebuilding.")
    if rows is None:
        rows, class_map = load_foodseg_rows(config, force)
    selected, failures = select_examples(rows, class_map, config)
    write_json(root / "id2label.json", class_map)
    entries = []
    for number, (source_id, rgb, mask, ids, labels) in enumerate(selected, 1):
        case_id = f"case_{number:03d}"
        directory = root / case_id
        directory.mkdir(exist_ok=True)
        original_size = [rgb.shape[1], rgb.shape[0]]
        factor = min(1, config["dataset"]["max_dimension"] / max(rgb.shape[:2]))
        if factor < 1:
            size = (max(1, round(rgb.shape[1]*factor)), max(1, round(rgb.shape[0]*factor)))
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        # Derive labels again in case an extremely small region vanished on downsampling.
        ids, labels = extract_labels(mask, class_map)
        save_image(directory / "source.jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        save_image(directory / "ground_truth.png", mask)
        write_json(directory / "labels.json", {"labels": labels, "class_ids": ids,
                    "provenance": "candidate labels derived from ground truth for benchmark setup only"})
        app = application_config(config)
        app.update(video=str((directory / "input.mp4").resolve()), food_labels=labels)
        (directory / "config.yaml").write_text(yaml.safe_dump(app, sort_keys=False))
        entry = {"case_id": case_id, "directory": case_id, "source_id": source_id,
                 "original_size": original_size, "prepared_size": [rgb.shape[1], rgb.shape[0]],
                 "num_classes": len(labels), "kind": "static_semantic", "instance_identity_available": False}
        entries.append(entry)
        LOG.info("Prepared %s (dataset ID %s): %s", case_id, source_id, ", ".join(labels))
    manifest = {"schema_version": 1, "preparation_key": fingerprint, "dataset": config["dataset"],
                "environment": package_versions(),
                "source": f"https://huggingface.co/datasets/{config['dataset']['repo_id']}",
                "license_declared_by_distribution": "apache-2.0", "selection": "seeded validation permutation; first eligible examples within scan_limit; preference for multi-class images, not a full-dataset estimate",
                "requested_cases": config["dataset"]["num_cases"], "prepared_cases": len(entries),
                "selection_failures": failures, "cases": entries,
                "research_notice": "Oracle candidate labels; GT pixels never supplied to model inference. Static/synthetic data do not validate real manipulation or molecular sensing."}
    return manifest


def finalize_manifest(config, manifest):
    root = Path(config["dataset"]["root"]) / "foodseg103"
    manifest["class_map_hash"] = file_hash(root / "id2label.json")
    for entry in manifest["cases"]:
        directory = root / entry["directory"]
        names = ["source.jpg", "ground_truth.png", "labels.json", "config.yaml", "input.mp4", "transformations.json"]
        specs = read_json(directory / "transformations.json")
        names.extend(f"{variant}.mp4" for variant in specs if variant != "static")
        entry["file_hashes"] = {name: file_hash(directory / name) for name in names}
        entry["variants"] = list(specs)
    write_json(root / "manifest.json", manifest)


def prepare_benchseg(config):
    raw = Path(config["dataset"]["benchseg_root"])
    image_dir, mask_dir = raw / "images", raw / "ground_truth"
    if not image_dir.is_dir() or not mask_dir.is_dir():
        raise BenchmarkError(f"BenchSeg automatic access is unavailable (official SharePoint link requires sign-in). Obtain the dataset from https://amughrabi.github.io/benchseg/ and place flat images/ and ground_truth/ in {raw}. See docs/BENCHSEG.md for verified format/licensing limits.")
    annotations = {p.stem: p for p in mask_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    groups, invalid = {}, []
    for path in image_dir.iterdir():
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        match = re.fullmatch(r"(.+)_(\d+)", path.stem)
        if not match:
            invalid.append(path.name)
            continue
        groups.setdefault(match[1], []).append((int(match[2]), path))
    entries = []
    for video_id, frames in sorted(groups.items()):
        frames.sort(key=lambda item: item[0])
        if len({index for index, _ in frames}) != len(frames):
            raise BenchmarkError(f"Duplicate frame numbers in BenchSeg video {video_id}")
        masks = [str(annotations[path.stem].resolve()) if path.stem in annotations else None for _, path in frames]
        if not any(masks):
            invalid.append(f"{video_id}: no matching annotations")
            continue
        entries.append({"case_id": f"sequence_{len(entries)+1:03d}", "source_id": video_id,
                        "frames": [str(path.resolve()) for _, path in frames], "annotations": masks,
                        "source_frame_numbers": [index for index, _ in frames], "variants": ["sequence"],
                        "kind": "real_video_binary_foreground", "instance_identity_available": False,
                        "nominal_fps": 25, "timestamps_are_nominal": True,
                        "missing_annotations": sum(path is None for path in masks)})
    entries = entries[:config["dataset"]["num_cases"]]
    if not entries:
        raise BenchmarkError("Zero usable BenchSeg sequences. Expected names such as dish_001.png and a matching ground_truth/dish_001.png.")
    manifest = {"schema_version": 1, "dataset": "benchseg", "source": "https://amughrabi.github.io/benchseg/",
                "annotation_reference": "https://github.com/GCVCG/BenchSeg/blob/dev/src/eval_map.py",
                "evaluation_type": "binary_food_foreground", "license_status": "Not specified by accessible release documentation; obtain terms from dataset provider. No permission inferred from source-code availability.",
                "download": "manual authenticated author distribution", "unrecognized_files": invalid,
                "cases": entries, "research_notice": "No semantic ingredient or instance-ID claims; foreground temporal evaluation only."}
    write_json(Path(config["dataset"]["root"]) / "benchseg/manifest.json", manifest)
    return manifest
