"""Recognize once, accept masks, then track with the official SAM 2 video predictor."""
import argparse
import logging
from pathlib import Path
import sys
import yaml
from src.config import load_config
from src.continuous_tracking import run_continuous_tracking


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--initial-masks", help="Already reviewed initialization index.json directory")
    parser.add_argument("--review", action="store_true", help="One-time proposal review, then interactive tracking/correction")
    parser.add_argument("--proposals", help="Reuse saved initial proposal index.json directory without inference")
    parser.add_argument("--prepare-review", action="store_true", help="Export filtered proposals and a pending review state; do not track")
    parser.add_argument("--review-file", help="Explicitly accepted first-frame decisions JSON from --prepare-review")
    parser.add_argument("--reuse-tracking", help="Completed Run A; reuse only if source/settings/initial masks are identical")
    parser.add_argument("--gui-smoke-frames", type=int, default=0)
    parser.add_argument("--output", default="results/continuous_tracking")
    parser.add_argument("--backend", choices=["sam2_video", "optical_flow"], default="sam2_video")
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"])
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--corrections", help="Explicit frame/component mask or point corrections YAML")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        app = load_config(args.config)
        app["tracking"]["backend"] = args.backend
        if args.device: app["device"] = args.device
        if args.prepare_review:
            if not args.proposals: raise ValueError("--prepare-review requires --proposals")
            from src.proposal_selection import export_proposal_review
            from src.video_source import FileVideoSource
            source = FileVideoSource(app["video"], validate_first_frame=False)
            try: report = export_proposal_review(source, args.proposals, args.output, app)
            finally: source.close()
            print(f"Filtered {report['input_count']} proposals to {report['retained_count']}; alternatives preserved.")
            print(f"Pending review: {(Path(args.output)/'filtered_review.jpg').resolve()}")
            return 0
        if args.review:
            return run_review(app, args)
        if args.review_file:
            from src.tracking_review import accept_review
            args.initial_masks = str(accept_review(args.review_file, app, args.output))
        if not args.initial_masks:
            raise ValueError("Provide --initial-masks for a reviewed run, or --review for one-time recognition review")
        if args.reuse_tracking:
            from src.tracking_review import reuse_identical_tracking
            result = reuse_identical_tracking(app, args.initial_masks, args.reuse_tracking, args.output)
            print(f"Bit-identical reviewed initialization; reused existing tracking: {result['rendering']['video']}")
            return 0
        if args.max_frames is not None and args.max_frames < 1: raise ValueError("--max-frames must be positive")
        corrections = None
        if args.corrections:
            raw = yaml.safe_load(Path(args.corrections).read_text())
            corrections = raw["corrections"]
            if not isinstance(corrections, list): raise ValueError("corrections must be a list")
            for row in corrections:
                if type(row.get("frame_index")) is not int or row["frame_index"] < 0 or not isinstance(row.get("component_id"), str):
                    raise ValueError("Each correction requires a nonnegative integer frame_index and component_id")
                if "mask" in row:
                    from src.benchmarking.common import file_hash
                    row["mask"] = str((Path(args.corrections).resolve().parent/row["mask"]).resolve())
                    row["mask_sha256"] = file_hash(row["mask"])
                else:
                    import numpy as np
                    points = np.asarray(row.get("points"), dtype=float)
                    labels = np.asarray(row.get("labels"))
                    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0 or not np.isfinite(points).all() or labels.shape != (len(points),) or not np.isin(labels, [0, 1]).all():
                        raise ValueError("Point corrections require Nx2 finite points and matching 0/1 labels")
        report = run_continuous_tracking(app, args.initial_masks, args.output, args.max_frames, args.force, corrections)
        print(f"Tracking backend: {report['tracking']['backend']}; device: {report['tracking']['device']}")
        print(f"Video: {report['rendering']['video']}")
        print(f"Processing: {report['processing_time_seconds']:.2f} s; {report['average_processing_fps']:.2f} FPS")
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, yaml.YAMLError) as exc:
        print(f"Continuous tracking failed: {exc}", file=sys.stderr)
        return 2


def run_review(config, args):
    import cv2
    import numpy as np
    from src.app import ResearchApplication, run_window
    from src.video_source import FileVideoSource
    from src.proposal_selection import load_proposals
    from src.benchmarking.inference import HeadlessInference
    from src.benchmarking.tracking_rendering import render_tracking_video
    from src.sam2_timeline import TimelineFrames
    config["tracking"]["tracking_only"] = True
    config["tracking"]["filter_proposals"] = True
    config["meal_states"]["enabled"] = False
    config["output_path"] = str(Path(args.output).resolve())
    source = FileVideoSource(config["video"], config["sequence_fps"])
    class InitialSegmenter:
        def __init__(self): self.info = {"backend": "saved_first_frame_proposals", "device": "cpu"}
        def segment(self, image, labels):
            directory = args.proposals or args.initial_masks
            if directory:
                reference = Path(directory).parent/"initial_frame.png"
                if reference.exists():
                    old = cv2.imread(str(reference))
                    if old is None or not np.array_equal(old, image): raise ValueError("Saved proposal RGB differs from frame zero")
                return load_proposals(directory)
            predictions, info = HeadlessInference(config, ".cache/benchmark_predictions").predict(image, labels)
            self.info = {**info["model"], "initial_inference": info}
            return predictions
        def metadata(self): return self.info
    application = None
    try:
        application = ResearchApplication(config, source, InitialSegmenter())
        application.ui.title = "Food component tracking | SAM 2 video"
        run_window(application, args.gui_smoke_frames)
        application.close("tracking_review_closed")
        if application.timeline.indices:
            backend = application._tracker.metadata()["backend"] if hasattr(application._tracker, "metadata") else "optical_flow"
            report = render_tracking_video(source, TimelineFrames(application.timeline), application.logger.path/"tracking.mp4",
                                           backend, [], show_iou=False)
            print(f"Video: {report['video']}")
        print(f"Review/tracking trial: {application.logger.path}")
        return 0
    finally:
        if application is not None: application.close()
        source.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    sys.exit(main())
