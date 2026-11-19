"""Experimental MealState visualization: hold saved masks over RGB; no continuous tracking or new ML inference."""
import argparse
import logging
from pathlib import Path
import sys
import yaml

from src.config import load_config
from src.meal_validation import load_events
from src.meal_video import load_timeline, render_meal_state_video
from src.video_source import FileVideoSource


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--events", required=True)
    parser.add_argument("--results-dir", help="Existing event exports; default results/meal_states/<config-name>")
    parser.add_argument("--output", help="Default <results-dir>/event_based_tracking.mp4")
    parser.add_argument("--highlight-seconds", type=float, default=1.5)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    source = None
    try:
        config = load_config(args.config)
        pairs = load_events(args.events)
        if not config["video"]:
            raise ValueError("The config must name the RGB background video")
        source = FileVideoSource(config["video"], config["sequence_fps"], validate_first_frame=False)
        results = Path(args.results_dir) if args.results_dir else Path("results/meal_states")/Path(args.config).stem
        timeline = load_timeline(results, pairs, source)
        output = Path(args.output) if args.output else results/"event_based_tracking.mp4"
        report = render_meal_state_video(source, timeline, output, args.highlight_seconds)
        print(f"Video: {report['video']}")
        print(f"{report['frame_count']} frames at {report['fps']:g} FPS; masks held fixed between confirmed states.")
        print("No inference, optical flow, alignment, or new sensor draws. Earlier frames remain background-only until the first saved state.")
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(f"Meal-state video rendering failed: {exc}", file=sys.stderr)
        return 2
    finally:
        if source is not None:
            source.close()


if __name__ == "__main__":
    sys.exit(main())
