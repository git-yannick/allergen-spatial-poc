"""Supporting segmentation benchmarks; temporal evaluation uses the legacy optical-flow baseline, not SAM 2 video tracking."""
import argparse
from copy import deepcopy
import logging
from pathlib import Path
import sys
from yaml import YAMLError
from src.benchmarking.common import BenchmarkError, file_hash, read_json
from src.benchmarking.config import load_benchmark_config, application_config, validate
from src.benchmarking.datasets import FoodSeg103Dataset, BenchSegDataset
from src.benchmarking.inference import HeadlessInference
from src.benchmarking.preparation import prepare_foodseg, finalize_manifest
from src.benchmarking.runner import run_static
from src.benchmarking.video import prepare_videos


def prepare_smoke(config):
    """Use two downscaled public-dataset cases, never synthetic fixture masks."""
    original_root = Path(config["dataset"]["root"]) / "foodseg103"
    config["dataset"].update(num_cases=2, max_dimension=384)
    config["dataset"]["root"] = str(Path(config["dataset"]["root"]) / "_smoke")
    config["benchmark"]["output_dir"] = str(Path(config["benchmark"]["output_dir"]) / "_smoke")
    rows, mapping, source_fingerprint = None, None, None
    if (original_root / "manifest.json").exists():
        from PIL import Image
        source = FoodSeg103Dataset(original_root)
        source_fingerprint = file_hash(original_root / "manifest.json")
        mapping = read_json(original_root / "id2label.json")
        rows = []
        for case in source.load_cases()[:2]:
            with Image.open(case.directory / "source.jpg") as image, Image.open(case.directory / "ground_truth.png") as mask:
                rows.append({"id": case.metadata["source_id"], "image": image.copy(), "label": mask.copy()})
    manifest = prepare_foodseg(config, rows=rows, class_map=mapping, source_fingerprint=source_fingerprint)
    root = Path(config["dataset"]["root"]) / "foodseg103"
    prepare_videos(root, manifest, config["synthetic_video"])
    finalize_manifest(config, manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--dataset", choices=["foodseg103", "benchseg"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--output")
    parser.add_argument("--headless", action="store_true", help="Accepted for clarity; benchmarking is always headless")
    parser.add_argument("--smoke", action="store_true", help="Prepare/load and evaluate two small FoodSeg103 cases")
    parser.add_argument("--force", action="store_true", help="Ignore prediction cache")
    parser.add_argument("--temporal", action="store_true", help="Also evaluate the legacy optical-flow baseline on prepared videos; does not select SAM 2")
    parser.add_argument("--render-videos", action="store_true", help="Export annotated tracking MP4s and persist every frame's masks; implies --temporal")
    parser.add_argument("--variants", nargs="+", choices=["static", "pan", "zoom", "rotation", "occlusion"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        config = load_benchmark_config(args.config)
        if args.dataset:
            config["dataset"]["name"] = args.dataset
        if args.device:
            config["inference"]["device"] = args.device
        if args.output:
            config["benchmark"]["output_dir"] = str(Path(args.output).resolve())
        if args.limit is not None and args.limit < 1:
            raise BenchmarkError("--limit must be positive")
        if args.temporal or args.variants or args.render_videos:
            config["benchmark"]["temporal"] = True
        if args.render_videos:
            # Output-only persistence, including an uncached/unpinned run's frame-zero prediction.
            config["benchmark"]["save_masks"] = True
        validate(config)
        if args.smoke:
            if config["dataset"]["name"] != "foodseg103":
                raise BenchmarkError("--smoke uses FoodSeg103; omit --dataset benchseg")
            prepare_smoke(config)
        name = config["dataset"]["name"]
        dataset = (FoodSeg103Dataset if name == "foodseg103" else BenchSegDataset)(Path(config["dataset"]["root"]) / name)
        cases = dataset.load_cases()
        if args.limit:
            cases = cases[:args.limit]
        inference = HeadlessInference(application_config(config), config["benchmark"]["cache_dir"], args.force)
        summary = run_static(dataset, cases, config, inference) if name == "foodseg103" else None
        if config["benchmark"]["temporal"] or name == "benchseg":
            from src.benchmarking.temporal import run_temporal
            temporal_summary = run_temporal(dataset, cases, config, inference, args.variants)
            if args.render_videos:
                from src.benchmarking.tracking_rendering import render_results
                rendered = render_results(dataset, cases, config, records=temporal_summary["cases"])
                if any(report["status"] != "ok" for report in rendered):
                    return 1
            if temporal_summary["failed_cases"]:
                return 1
            if name == "benchseg":
                import shutil
                root = Path(config["benchmark"]["output_dir"]) / name
                for suffix in ["json", "csv"]:
                    shutil.copyfile(root / f"temporal_summary.{suffix}", root / f"summary.{suffix}")
        print(f"Results: {Path(config['benchmark']['output_dir']) / config['dataset']['name']}")
        return 0 if summary is None or summary["failed_cases"] == 0 else 1
    except KeyboardInterrupt:
        print("Benchmark interrupted. Completed-case summaries are saved; rerun to reuse valid predictions.", file=sys.stderr)
        return 130
    except (BenchmarkError, OSError, ValueError, KeyError, TypeError, YAMLError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
