"""Headless reviewed-init tracking; no sampling, meal comparison, or sensor work."""
import csv
import logging
from pathlib import Path
import time
import cv2
import numpy as np

from .benchmarking.common import digest, file_hash, read_json, write_json
from .benchmarking.real_video import DiskTrackingFrames
from .benchmarking.tracking_rendering import render_tracking_video
from .benchmarking.visualization import save_predictions
from .benchmarking.metrics import semantic_union
from .models import FoodComponent
from .tracking_backends import ConfiguredTracker
from .video_source import FileVideoSource

LOG = logging.getLogger(__name__)


def load_initial_masks(directory, frame, config):
    directory = Path(directory)
    record = read_json(directory/"index.json")
    reference = directory.parent/"initial_frame.png"
    if reference.exists():
        image = cv2.imread(str(reference))
        if image is None or not np.array_equal(image, frame.image):
            raise ValueError("Saved initialization RGB does not match source frame zero")
    components, mapping = [], []
    labels = config["food_labels"]
    aliases = config["tracking"]["label_aliases"]
    items = sorted(record["instances"], key=lambda r: labels.index(aliases.get(r["label"], r["label"])) if aliases.get(r["label"], r["label"]) in labels else len(labels))
    for i, item in enumerate(items, 1):
        mask = cv2.imread(str(directory/item["mask"]), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != frame.image.shape[:2] or not mask.any():
            raise ValueError(f"Invalid reviewed initialization mask: {directory/item['mask']}")
        label = aliases.get(item["label"], item["label"])
        if label not in labels: raise ValueError(f"Review label {label!r} is absent from configured candidates")
        identifier = f"component_{i:02d}"
        components.append(FoodComponent(identifier, label, mask > 0, uncertain=False, provenance="reviewed_initial_mask"))
        mapping.append({"source_id": item["component_id"], "component_id": identifier, "source_label": item["label"], "label": label})
    if not components: raise ValueError("Reviewed initialization is empty")
    return components, mapping


def run_continuous_tracking(config, initial_masks, output, max_frames=None, force=False, corrections=None, tracker_factory=ConfiguredTracker):
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=True)
    source = FileVideoSource(config["video"], config["sequence_fps"], validate_first_frame=False)
    tracker = None
    started = time.perf_counter()
    try:
        first = source.read(0)
        components, mapping = load_initial_masks(initial_masks, first, config)
        count = min(source.frame_count, max_frames or source.frame_count)
        settings = config["tracking"]["sam2"]
        checkpoint_hash = file_hash(settings["checkpoint"]) if settings["checkpoint"] else None
        context = {"source_sha256": file_hash(source.path), "tracking": config["tracking"],
                   "checkpoint_sha256": checkpoint_hash, "device": config["device"], "count": count,
                   "initialization": [{"id": c.component_id, "label": c.label, "mask": digest(c.mask.astype(np.uint8).tolist())} for c in components],
                   "corrections": corrections or [],
                   "implementation": {name: file_hash(Path(__file__).parent/name) for name in ["sam2_tracking.py", "tracking_backends.py", "continuous_tracking.py"]}}
        store = DiskTrackingFrames(output/"tracking_frames", context)
        report_path = output/"summary.json"
        if store.complete and report_path.exists() and not force:
            report = read_json(report_path)
            LOG.info("Reusing %d saved tracking frames; no model initialization", len(store))
        else:
            tracker = tracker_factory(config, source, config["device"])
            tracker.initialize(first, components)
            save_predictions(output/"initial_tracking_masks", components, semantic_union(components, first.image.shape[:2]))
            cv2.imwrite(str(output/"initial_frame.png"), first.image)
            store.reset()
            totals = {c.component_id: {"TRACKING": 0, "UNCERTAIN": 0, "LOST": 0} for c in components}
            fields = ["frame_index", "timestamp", "component_id", "label", "status", "mask_pixels", "confidence", "reason"]
            with (output/"tracking_diagnostics.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fields); writer.writeheader()
                for index in range(count):
                    frame = first if index == 0 else source.read(index)
                    scheduled = [r for r in corrections or [] if r["frame_index"] == index]
                    if scheduled:
                        if tracker.backend != "sam2_video": raise ValueError("Correction prompts require the sam2_video backend")
                        for correction in scheduled:
                            if "mask" in correction:
                                mask = cv2.imread(correction["mask"], cv2.IMREAD_GRAYSCALE)
                                if mask is None or mask.shape != first.image.shape[:2]: raise ValueError("Invalid correction mask geometry")
                                template = next(c.copy() for c in components if c.component_id == correction["component_id"])
                                template.mask = mask > 0
                                components = tracker.tracker.correct(frame, components=[template])
                            else:
                                components = tracker.tracker.correct(frame, component_id=correction["component_id"],
                                    points=correction["points"], labels=correction["labels"])
                    else:
                        components = tracker.update(frame) if tracker.backend == "sam2_video" or index else components
                    for c in components:
                        status = c.tracking_status or ("LOST" if not c.area else "UNCERTAIN" if c.uncertain else "TRACKING")
                        totals[c.component_id][status] += 1
                        writer.writerow({"frame_index": index, "timestamp": frame.timestamp, "component_id": c.component_id,
                            "label": c.label, "status": status, "mask_pixels": c.area, "confidence": c.confidence, "reason": c.reason})
                    store.save(index, components)
                    if index % 30 == 0 or index == count-1:
                        stream.flush()
                        LOG.info("%s frame %d/%d; %.2f processing FPS", tracker.backend, index, count-1, (index+1)/max(time.perf_counter()-started, .001))
            elapsed = time.perf_counter()-started
            store.flush(complete=True)
            report = {"status": "ok", "context": context, "tracking": tracker.metadata(), "initial_masks": str(Path(initial_masks).resolve()),
                      "initial_id_mapping": mapping, "initial_detection_run": False, "recognition_evaluation": False,
                      "processed_frames": count, "fps": source.fps, "resolution": [first.image.shape[1], first.image.shape[0]],
                      "components": len(components), "processing_time_seconds": elapsed, "average_processing_fps": count/elapsed,
                      "state_frame_counts": totals, "accuracy_metrics": None, "ground_truth_available": False,
                      "note": "Reviewed initialization isolates tracking. Diagnostic confidence/IDs/nonempty masks do not establish tracking accuracy."}
            write_json(report_path, report)
        report["rendering"] = render_tracking_video(source, store, output/"tracking.mp4", report["tracking"]["backend"], [], show_iou=False)
        report["total_elapsed_seconds"] = time.perf_counter()-started
        write_json(report_path, report)
        return report
    finally:
        if tracker is not None: tracker.close()
        source.close()
