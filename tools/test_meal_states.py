"""Experimental secondary MealState analysis of explicit BEFORE/AFTER pairs; not continuous tracking."""
import argparse
import logging
from pathlib import Path
import sys
import yaml
from src.benchmarking.common import BenchmarkError
from src.benchmarking.inference import HeadlessInference
from src.config import load_config
from src.meal_validation import load_events, validate_pairs
from src.video_source import FileVideoSource


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--events", required=True)
    parser.add_argument("--output")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    source = None
    try:
        config = load_config(args.config)
        events = load_events(args.events)
        if args.device:
            config["device"] = args.device
        if not config["video"]:
            raise ValueError("The application config must name the video to read")
        # Unlike interactive initialization, do not even read frame zero here.
        source = FileVideoSource(config["video"], config["sequence_fps"], validate_first_frame=False)
        for event in events:
            if event["after_frame"] >= source.frame_count:
                raise ValueError(f"Frame pair outside the source: {event}")
        output = args.output or str(Path("results/meal_states")/Path(args.config).stem)
        inference = HeadlessInference(config, ".cache/benchmark_predictions")
        summary = validate_pairs(config, events, source, inference, output)
        for event in summary["events"]:
            print(f"Event {event['event']}: {event['before_frame']} -> {event['after_frame']}: "
                  f"{event['origin_status']} {event['label']}; change {event['change_score']:.3f}")
            print(f"  {event['directory']}/summary.json")
        print(f"Analyzed only these {summary['frames_analyzed']} frames: {summary['processed_frame_indices']}")
        print(f"Summary: {(Path(output)/'summary.json').resolve()}")
        return 0
    except KeyboardInterrupt:
        return 130
    except (BenchmarkError, OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(f"Meal-state validation failed: {exc}", file=sys.stderr)
        return 2
    finally:
        if source:
            source.close()


if __name__ == "__main__":
    sys.exit(main())
