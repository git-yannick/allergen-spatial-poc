"""Render cached optical-flow benchmark results as MP4s without ML inference; not the SAM 2 video workflow."""
import argparse
import logging
from pathlib import Path
import re
import sys
from yaml import YAMLError

from src.benchmarking.common import BenchmarkError, read_json
from src.benchmarking.config import load_benchmark_config
from src.benchmarking.datasets import FoodSeg103Dataset, BenchSegDataset
from src.benchmarking.tracking_rendering import render_results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="Prepared case ID, e.g. case_001")
    parser.add_argument("--config")
    parser.add_argument("--dataset", choices=["foodseg103", "benchseg"])
    parser.add_argument("--output", help="Existing benchmark results root")
    parser.add_argument("--variants", nargs="+", help="Existing trajectory names; defaults to all available")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.case):
            raise BenchmarkError("--case must be a case ID, not a path")
        config = load_benchmark_config(args.config)
        name = args.dataset or config["dataset"]["name"]
        output = Path(args.output).resolve() if args.output else Path(config["benchmark"]["output_dir"])
        summary = output / name / "temporal_summary.json"
        # Use the recorded benchmark settings, not a guessed frame limit/stride.
        if args.config is None and summary.exists():
            config = read_json(summary)["config"]
        config["dataset"]["name"] = name
        config["benchmark"]["output_dir"] = str(output)
        adapter = FoodSeg103Dataset if name == "foodseg103" else BenchSegDataset
        dataset = adapter(Path(config["dataset"]["root"]) / name)
        cases = [case for case in dataset.load_cases() if case.case_id == args.case]
        if not cases:
            raise BenchmarkError(f"Unknown case {args.case}; check the prepared dataset manifest.")
        reports = render_results(dataset, cases, config, args.variants)
        return 0 if all(report["status"] == "ok" for report in reports) else 1
    except KeyboardInterrupt:
        print("Rendering interrupted; completed videos remain saved.", file=sys.stderr)
        return 130
    except (BenchmarkError, OSError, ValueError, KeyError, TypeError, YAMLError) as exc:
        print(f"Tracking render failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
