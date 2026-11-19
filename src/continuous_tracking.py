"""Headless reviewed-init tracking; no sampling, meal comparison, or sensor work."""
import csv
import json
import logging
from pathlib import Path
import cv2
import numpy as np

from .benchmarking.common import digest, file_hash, read_json, write_json, package_versions
from .benchmarking.real_video import DiskTrackingFrames
from .benchmarking.tracking_rendering import render_tracking_video
from .benchmarking.visualization import save_predictions
from .benchmarking.metrics import semantic_union
from .models import FoodComponent
from .tracking_backends import ConfiguredTracker
from .tracking_performance import TrackingPerformance, active_time
from .tracking_source import TrackingSource

LOG = logging.getLogger(__name__)


def load_initial_masks(directory, frame, config, reference_frame=None, mask_transform=None):
    directory = Path(directory)
    record = read_json(directory/"index.json")
    reference = directory.parent/"initial_frame.png"
    native = reference_frame or frame
    if reference.exists():
        image = cv2.imread(str(reference))
        if image is None or not np.array_equal(image, native.image):
            raise ValueError("Saved initialization RGB does not match the selected source frame")
    components, mapping = [], []
    labels = config["food_labels"]
    aliases = config["tracking"]["label_aliases"]
    items = sorted(record["instances"], key=lambda r: labels.index(aliases.get(r["label"], r["label"])) if aliases.get(r["label"], r["label"]) in labels else len(labels))
    for i, item in enumerate(items, 1):
        mask = cv2.imread(str(directory/item["mask"]), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != native.image.shape[:2] or not mask.any():
            raise ValueError(f"Invalid reviewed initialization mask: {directory/item['mask']}")
        label = aliases.get(item["label"], item["label"])
        if label not in labels: raise ValueError(f"Review label {label!r} is absent from configured candidates")
        identifier = f"component_{i:02d}"
        mask = mask_transform(mask > 0) if mask_transform else mask > 0
        if not mask.any(): raise ValueError("Input resize erased an initialization mask; increase tracking resolution")
        components.append(FoodComponent(identifier, label, mask, uncertain=False, provenance="reviewed_initial_mask"))
        mapping.append({"source_id": item["component_id"], "component_id": identifier, "source_label": item["label"], "label": label})
    if not components: raise ValueError("Reviewed initialization is empty")
    return components, mapping


def _cached_initialization(directory, source, config, source_hash):
    directory = Path(directory)
    summary = read_json(directory/"summary.json")
    context = summary["context"]
    if context["source_sha256"] != source_hash:
        raise ValueError("Cached initialization belongs to a different source video")
    offset = context.get("start_frame", 0)
    index = source.frame_offset-offset
    store = DiskTrackingFrames(directory/"tracking_frames", context)
    if not store.complete or index not in store:
        raise ValueError("Completed cached tracking does not contain the requested start frame")
    components = store[index]
    labels, aliases = config["food_labels"], config["tracking"]["label_aliases"]
    components.sort(key=lambda c: labels.index(aliases.get(c.label, c.label)) if aliases.get(c.label, c.label) in labels else len(labels))
    mapping = []
    for i, c in enumerate(components, 1):
        label = aliases.get(c.label, c.label)
        if label not in labels or not c.mask.any():
            raise ValueError("Cached start mask is empty or has an unexpected label; review this frame explicitly")
        mapping.append({"source_id": c.component_id, "component_id": f"component_{i:02d}", "source_label": c.label, "label": label})
        c.component_id, c.label = f"component_{i:02d}", label
        if c.mask.shape != source.native_shape:
            h, w = source.native_shape
            if not np.isclose(c.mask.shape[1]/c.mask.shape[0], w/h, rtol=.01):
                raise ValueError("Cached initialization has incompatible geometry")
            c.mask = cv2.resize(c.mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        c.mask = source.scale_mask(c.mask)
        c.provenance = "cached_tracking_start_snapshot_not_new_review"
    if not components: raise ValueError("Cached initialization is empty")
    return components, mapping, {"directory": str(directory.resolve()), "source_frame": source.frame_offset,
                                 "notice": "Cached predicted masks, not new manual review or restored SAM memory", "uncertain_ids": [c.component_id for c in components if c.uncertain]}


def run_continuous_tracking(config, initial_masks, output, max_frames=None, force=False, corrections=None,
                            tracker_factory=ConfiguredTracker, start_frame=0, initial_state_from=None):
    performance = TrackingPerformance()
    output = Path(output).resolve(); output.mkdir(parents=True, exist_ok=True)
    source = TrackingSource(config["video"], config["sequence_fps"], start_frame, max_frames,
                            config["tracking"]["max_dimension"])
    tracker = None
    try:
        with performance.measure("frame_loading_seconds"):
            first = source.read(0)
            native_first = source.native_frame(0)
        with performance.measure("preparation_seconds"):
            source_hash = file_hash(source.path)
            if initial_state_from:
                components, mapping, initialization = _cached_initialization(initial_state_from, source, config, source_hash)
            else:
                if not initial_masks:
                    raise ValueError("Provide reviewed --initial-masks or an explicit --initial-state-from cache")
                if start_frame and not (Path(initial_masks).parent/"initial_frame.png").exists():
                    raise ValueError("A nonzero start requires matching initialization RGB or --initial-state-from; frame-zero masks cannot seed a later frame")
                components, mapping = load_initial_masks(initial_masks, first, config, native_first, source.scale_mask)
                initialization = {"directory": str(Path(initial_masks).resolve()), "source_frame": start_frame,
                                  "notice": "Explicitly reviewed masks matched to the selected frame"}
            count = source.frame_count
            settings = config["tracking"]["sam2"]
            checkpoint = None
            if config["tracking"]["backend"] == "sam2_video" and tracker_factory is ConfiguredTracker:
                from .sam2_tracking import resolve_checkpoint
                checkpoint = resolve_checkpoint(config)
            elif settings["checkpoint"]:
                checkpoint = Path(settings["checkpoint"])
            context = {"source_sha256": source_hash, "tracking": config["tracking"],
                       "checkpoint_sha256": file_hash(checkpoint) if checkpoint else None,
                       "device": config["device"], "count": count, "start_frame": start_frame,
                       "resolution": list(first.image.shape[1::-1]), "versions": package_versions(),
                       "initialization": [{"id": c.component_id, "label": c.label,
                                           "mask": digest(c.mask.astype(np.uint8).tolist())} for c in components],
                       "corrections": corrections or [],
                       "implementation": {name: file_hash(Path(__file__).parent/name) for name in
                           ["sam2_tracking.py", "tracking_backends.py", "continuous_tracking.py", "tracking_source.py", "tracking_performance.py"]}}
            schedule = {}
            for row in corrections or []:
                index = row["frame_index"]-start_frame
                if not 0 <= index < count:
                    raise ValueError(f"Correction frame {row['frame_index']} lies outside the requested range")
                if row["component_id"] not in {c.component_id for c in components}:
                    raise ValueError("Correction must select an existing component ID")
                schedule.setdefault(index, []).append(row)
            store = DiskTrackingFrames(output/"tracking_frames", context)
            report_path = output/"summary.json"
        reused = bool(store.complete and report_path.exists() and not force)
        if reused:
            report = read_json(report_path)
            report.setdefault("original_inference_performance", report.get("performance"))
            LOG.info("Reusing %d saved masks; current timings describe rendering, not inference", len(store))
        else:
            tracker = tracker_factory(config, source, config["device"])
            with performance.measure("tracker_initialization_seconds"):
                tracker.initialize(first, components)
            save_predictions(output/"initial_tracking_masks", components, semantic_union(components, first.image.shape[:2]))
            cv2.imwrite(str(output/"initial_frame.png"), first.image)
            store.reset()
            totals = {c.component_id: {"TRACKING": 0, "UNCERTAIN": 0, "LOST": 0} for c in components}
            fields = ["frame_index", "range_frame_index", "timestamp", "component_id", "label", "status", "mask_pixels",
                      "confidence", "reason", "centroid", "bbox", "overlap_fraction", "frame_fraction", "fragment_count",
                      "fragment_areas", "initial_area_fraction"]
            with (output/"tracking_diagnostics.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fields); writer.writeheader()
                for index in range(count):
                    with performance.measure("frame_loading_seconds"):
                        frame = first if index == 0 else source.read(index)
                    with performance.measure("tracker_update_seconds"):
                        if index in schedule:
                            if tracker.backend != "sam2_video": raise ValueError("Correction prompts require SAM 2")
                            for correction in schedule[index]:
                                if "mask" in correction:
                                    mask = cv2.imread(correction["mask"], cv2.IMREAD_GRAYSCALE)
                                    if mask is None: raise ValueError("Cannot read correction mask")
                                    template = next(c.copy() for c in components if c.component_id == correction["component_id"])
                                    template.mask = source.scale_mask(mask > 0)
                                    components = tracker.tracker.correct(frame, components=[template])
                                else:
                                    components = tracker.tracker.correct(frame, component_id=correction["component_id"],
                                        points=source.scale_points(correction["points"]), labels=correction["labels"])
                        else:
                            components = tracker.update(frame) if tracker.backend == "sam2_video" or index else components
                    health = {d["component_id"]: d for d in getattr(getattr(tracker, "tracker", None), "last_diagnostics", [])}
                    with performance.measure("mask_persistence_seconds"):
                        for c in components:
                            status = c.tracking_status or ("LOST" if not c.area else "UNCERTAIN" if c.uncertain else "TRACKING")
                            totals[c.component_id][status] += 1
                            detail = {key: value for key, value in health.get(c.component_id, {}).items() if key in fields}
                            detail.update(frame_index=index+start_frame, range_frame_index=index, timestamp=frame.timestamp,
                                          component_id=c.component_id, label=c.label, status=status, mask_pixels=c.area,
                                          confidence=c.confidence, reason=c.reason)
                            writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in detail.items()})
                        store.save(index, components)
                    if index % 30 == 0 or index == count-1:
                        stream.flush()
                        elapsed = performance.phases.get("tracker_initialization_seconds", 0.)+performance.phases.get("tracker_update_seconds", 0.)
                        LOG.info("%s source frame %d/%d; %.2f active tracking FPS", tracker.backend, index+start_frame, start_frame+count-1, (index+1)/max(elapsed, .001))
            store.flush(complete=True)
            elapsed = performance.phases.get("tracker_initialization_seconds", 0.)+performance.phases.get("tracker_update_seconds", 0.)
            report = {"status": "ok", "context": context, "tracking": tracker.metadata(),
                      "initial_masks": str(Path(initial_masks).resolve()) if initial_masks else None,
                      "initialization_source": initialization, "initial_id_mapping": mapping,
                      "initial_detection_run": False, "recognition_evaluation": False,
                      "processed_frames": count, "start_frame": start_frame, "end_frame": start_frame+count-1,
                      "fps": source.fps, "resolution": list(first.image.shape[1::-1]),
                      "native_resolution": list(native_first.image.shape[1::-1]),
                      "components": len(components), "processing_time_seconds": elapsed,
                      "average_processing_fps": count/max(elapsed, 1e-9), "state_frame_counts": totals,
                      "accuracy_metrics": None, "ground_truth_available": False,
                      "note": "Reviewed/cached initialization isolates tracking. Diagnostics do not establish accuracy."}
            write_json(report_path, report)
        # Release predictor and GPU state before composing/validating the movie.
        if tracker is not None:
            tracker.close()
            tracker = None
        with performance.measure("rendering_export_seconds"):
            report["rendering"] = render_tracking_video(source, store, output/"tracking.mp4", report["tracking"]["backend"],
                                                         [], show_iou=False, frame_offset=start_frame)
        tracking_seconds = 0. if reused else report["processing_time_seconds"]
        report["performance"] = {**performance.report(count, tracking_seconds), "tracking_cache_reused": reused,
                                 "inference_benchmark_valid": not reused,
                                 "tracker_phases_seconds": {} if reused else report["tracking"].get("timings", {}),
                                 "phase_notice": "Outer tracker calls include nested SAM preprocessing/propagation. Async preprocessing work can overlap; do not add nested work to total."}
        report["total_elapsed_seconds"] = report["performance"]["total_active_seconds"]
        report["current_run_tracking_seconds"] = tracking_seconds
        report["new_tracking_inference_run"] = not reused
        write_json(report_path, report)
        return report
    finally:
        if tracker is not None: tracker.close()
        source.close()
