"""Legacy optical-flow baseline validation. For preferred SAM 2 tracking use tools.track_food."""
import argparse
import logging
from pathlib import Path
import sys
from yaml import YAMLError
from src.config import load_config, validate
from src.benchmarking.common import BenchmarkError
from src.benchmarking.real_video import run_video_test


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--video")
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--output", default="results/real_video")
    parser.add_argument("--original", help="Optional original recording path for read-only provenance")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--reviewed-components", nargs="+", help="Explicitly accepted proposal IDs; rejects the others and acknowledges initial uncertainty")
    parser.add_argument("--max-frames", type=int, help="Default processes the entire recording")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        app = load_config(args.config)
        if args.video:
            app["video"] = str(Path(args.video).resolve())
        if args.labels:
            app["food_labels"] = args.labels
        if args.device:
            app["device"] = args.device
        if not app["video"]:
            raise BenchmarkError("Provide --video or an application config containing video")
        if args.max_frames is not None and args.max_frames < 1:
            raise BenchmarkError("--max-frames must be positive")
        validate(app)
        result = run_video_test(app, args.output, ".cache/benchmark_predictions", args.original,
                                args.reviewed_components, args.force, args.max_frames)
        print(f"Tracked {result['processed_frames']} frames; {result['tracking_component_count']} initial components.")
        print(f"Annotated video: {result['rendering']['video']}")
        print(f"Report: {(Path(args.output) / 'summary.json').resolve()}")
        print("No ground truth: no IoU/accuracy claimed. No molecular samples/results were inferred.")
        return 0
    except KeyboardInterrupt:
        print("Video test interrupted; persisted frame data remain on disk.", file=sys.stderr)
        return 130
    except (BenchmarkError, OSError, ValueError, KeyError, TypeError, YAMLError) as exc:
        print(f"Video test failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
