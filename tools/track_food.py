"""Preferred continuous workflow: review once, then track with official SAM 2 video."""
import argparse
import logging
from pathlib import Path
import sys
import yaml
from src.config import load_config, validate
from src.continuous_tracking import run_continuous_tracking


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--initial-masks", help="Already reviewed initialization index.json directory")
    parser.add_argument("--initial-state-from", help="Initialize a short range from a completed cached run at --start-frame; no frame-zero replay or new review is implied")
    parser.add_argument("--review", action="store_true", help="One-time proposal review, then interactive tracking/correction")
    parser.add_argument("--sampling", action="store_true", help="With --review, enable explicit tracked-mask sampling: SPACE/ENTER, Y/N researcher review; no endpoint re-segmentation")
    parser.add_argument("--proposals", help="Reuse saved initial proposal index.json directory without inference")
    parser.add_argument("--prepare-review", action="store_true", help="Export filtered proposals and a pending review state; do not track")
    parser.add_argument("--review-file", help="Explicitly accepted first-frame decisions JSON from --prepare-review")
    parser.add_argument("--reuse-tracking", help="Completed Run A; reuse only if source/settings/initial masks are identical")
    parser.add_argument("--gui-smoke-frames", type=int, default=0)
    parser.add_argument("--output", default="results/continuous_tracking")
    parser.add_argument("--backend", choices=["sam2_video", "optical_flow"], default="sam2_video",
                        help="Continuous tracker: sam2_video (preferred, default); optical_flow (legacy baseline / fallback). Overrides YAML backend.")
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"])
    parser.add_argument("--start-frame", type=int, default=0, help="First source frame, with matching masks or --initial-state-from")
    parser.add_argument("--max-frames", type=int, help="Processed frame count; default 120 with --benchmark, otherwise remaining source")
    parser.add_argument("--benchmark", action="store_true", help="Short active-time benchmark: defaults to 120 frames. Use caffeinate -i on macOS")
    parser.add_argument("--tracking-max-dimension", type=int, help="Optional longest side of the input video/masks; original-coordinate corrections are scaled together")
    parser.add_argument("--encoder-size", type=int, help="Official SAM image_size (multiple of 32); input resize alone does not reduce the 1024px encoder's work")
    parser.add_argument("--corrections", help="Explicit frame/component mask or point corrections YAML")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        app = load_config(args.config)
        app["tracking"]["backend"] = args.backend
        if args.device: app["device"] = args.device
        if args.tracking_max_dimension is not None: app["tracking"]["max_dimension"] = args.tracking_max_dimension
        if args.encoder_size is not None: app["tracking"]["sam2"]["image_size"] = args.encoder_size
        if args.sampling:
            app["sampling"]["enabled"] = True
            app["meal_states"]["enabled"] = False
            app["tracking"]["tracking_only"] = True
        validate(app)
        if app["sampling"]["enabled"] and not args.review:
            raise ValueError("Tracked sampling is interactive: use --review --sampling, or tools.demo_sampling for a model-free demo")
        if args.start_frame < 0: raise ValueError("--start-frame must be nonnegative")
        if args.benchmark and args.max_frames is None: args.max_frames = 120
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
            if args.start_frame or args.benchmark or args.initial_state_from or (app["tracking"]["max_dimension"] is not None and not app["sampling"]["enabled"]):
                raise ValueError("Frame-range/input-resize benchmarking is headless; use reviewed masks and --corrections. Interactive review uses native coordinates from frame zero.")
            return run_review(app, args)
        if args.review_file:
            from src.tracking_review import accept_review
            args.initial_masks = str(accept_review(args.review_file, app, args.output))
        if not args.initial_masks and not args.initial_state_from:
            raise ValueError("Provide --initial-masks for a reviewed run, or --review for one-time recognition review")
        if args.reuse_tracking:
            if args.start_frame or args.max_frames is not None or args.initial_state_from:
                raise ValueError("--reuse-tracking copies a complete identical run; use normal range caching for short benchmarks")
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
        report = run_continuous_tracking(app, args.initial_masks, args.output, args.max_frames, args.force, corrections,
                                         start_frame=args.start_frame, initial_state_from=args.initial_state_from)
        print(f"Tracking backend: {report['tracking']['backend']}; device: {report['tracking']['device']}")
        print(f"Video: {report['rendering']['video']}")
        performance = report["performance"]
        if performance["tracking_cache_reused"]:
            print("Cached masks reused: this execution is not an inference performance benchmark.")
        else:
            print(f"Active tracking: {performance['tracking_active_seconds']:.2f} s; {performance['effective_tracking_fps']:.2f} FPS")
        print(f"Active total: {performance['total_active_seconds']:.2f} s; clock: {performance['clock']}")
        print("Phase seconds: " + str({**performance["phases_seconds"], **performance["tracker_phases_seconds"]}))
        print("Device transitions: " + str(report["tracking"].get("device_transitions", [])))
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
    if config["sampling"]["enabled"] and config["tracking"]["max_dimension"] is not None:
        from src.tracking_source import TrackingSource
        source = TrackingSource(config["video"], config["sequence_fps"], max_dimension=config["tracking"]["max_dimension"])
    else:
        source = FileVideoSource(config["video"], config["sequence_fps"])
    class InitialSegmenter:
        def __init__(self): self.info = {"backend": "saved_first_frame_proposals", "device": "cpu"}
        def segment(self, image, labels):
            directory = args.proposals or args.initial_masks
            if directory:
                reference = Path(directory).parent/"initial_frame.png"
                if reference.exists():
                    old = cv2.imread(str(reference))
                    native = source.native_frame(0).image if hasattr(source, "native_frame") else image
                    if old is None or not np.array_equal(old, native): raise ValueError("Saved proposal RGB differs from frame zero")
                components = load_proposals(directory)
                if hasattr(source, "scale_mask"):
                    for c in components: c.mask = source.scale_mask(c.mask)
                return components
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
