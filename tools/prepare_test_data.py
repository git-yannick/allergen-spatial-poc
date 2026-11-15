"""Download and prepare reproducible benchmark cases without manual labeling."""
import argparse
import logging
from pathlib import Path
import sys
from yaml import YAMLError
from src.benchmarking.common import BenchmarkError
from src.benchmarking.config import load_benchmark_config, validate
from src.benchmarking.preparation import prepare_foodseg, finalize_manifest, prepare_benchseg
from src.benchmarking.video import prepare_videos


def prepare(config, force=False):
    if config["dataset"]["name"] != "foodseg103":
        manifest = prepare_benchseg(config)
        print(f"Indexed {len(manifest['cases'])} local BenchSeg sequences; binary foreground evaluation only.")
        return manifest
    manifest = prepare_foodseg(config, force)
    root = Path(config["dataset"]["root"]) / "foodseg103"
    prepare_videos(root, manifest, config["synthetic_video"], force)
    finalize_manifest(config, manifest)
    print(f"Prepared {len(manifest['cases'])}/{manifest['requested_cases']} cases: {root}")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--dataset", choices=["foodseg103", "benchseg"])
    parser.add_argument("--num-cases", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--synthetic-videos", action="store_true")
    parser.add_argument("--force-redownload", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        config = load_benchmark_config(args.config)
        for argument, key in [(args.dataset, "name"), (args.num_cases, "num_cases"), (args.seed, "seed")]:
            if argument is not None:
                config["dataset"][key] = argument
        if args.synthetic_videos:
            config["synthetic_video"]["enabled"] = True
        validate(config)
        prepare(config, args.force_redownload)
        return 0
    except KeyboardInterrupt:
        print("Preparation interrupted. Re-run the command to verify/rebuild incomplete cases.", file=sys.stderr)
        return 130
    except (BenchmarkError, OSError, ValueError, KeyError, TypeError, YAMLError) as exc:
        print(f"Preparation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
