"""Evaluate the existing tracker without reinitializing from ground-truth masks."""
import logging
from pathlib import Path
import time
import cv2
import numpy as np
from ..models import Frame
from ..tracking import OpticalFlowFoodTracker
from .common import BenchmarkError, case_log, file_hash, write_json
from .inference import cache_key
from .metrics import binary_metrics, evaluate_segmentation, semantic_union
from .runner import print_report, save_summary
from .visualization import save_comparison, save_predictions

LOG = logging.getLogger(__name__)


def track_predictions(source, labels, config, inference, input_hash):
    """Inference-only boundary: no dataset object, evaluator, annotation, or GT mask."""
    options = {"tracking": config["tracking"], "frame_stride": config["frame_stride"], "max_frames": config["max_frames"]}
    context = inference.context(options)
    key, fingerprint = cache_key(input_hash, labels, inference.config["model"], context, inference.versions)
    hit = inference.cache.load(key, fingerprint) if inference.pinned and not inference.force else None
    if hit is not None:
        frames, info = hit
        return frames, {**info, "cache_hit": True, "cache_key": key}
    started = time.perf_counter()
    first = source.read(0)
    components, initial = inference.predict(first.image, labels)
    tracker = OpticalFlowFoodTracker(config["tracking"])
    tracker.initialize(first, components)
    last_index = min(source.frame_count, config["max_frames"])-1
    predictions = {0: [c.copy() for c in components]}
    diagnostics = []
    previous = {c.component_id: c for c in components}
    previous_image = first.image
    for index in range(1, last_index+1):
        frame = source.read(index)
        components = tracker.update(frame)
        current = {c.component_id: c for c in components}
        for component in components:
            if component.mask.any():
                appearance = float(cv2.absdiff(previous_image, frame.image)[component.mask].mean()/255)
                if appearance > .15:
                    diagnostics.append({"frame_index": index, "kind": "large_appearance_difference",
                                        "component_id": component.component_id, "score": appearance,
                                        "note": "Raw RGB difference may reflect motion/lighting/occlusion; no manipulation class inferred"})
        for component in components:
            if not component.mask.any():
                diagnostics.append({"frame_index": index, "kind": "mask_lost", "component_id": component.component_id})
            if component.uncertain and not previous.get(component.component_id, component).uncertain:
                diagnostics.append({"frame_index": index, "kind": "tracking_uncertain", "component_id": component.component_id,
                                    "confidence": component.confidence, "reason": component.reason})
            if component.component_id in previous and component.label != previous[component.component_id].label:
                diagnostics.append({"frame_index": index, "kind": "algorithm_label_changed", "component_id": component.component_id})
        for identifier in set(previous)-set(current):
            diagnostics.append({"frame_index": index, "kind": "algorithm_component_disappeared", "component_id": identifier})
        for identifier in set(current)-set(previous):
            diagnostics.append({"frame_index": index, "kind": "algorithm_component_id_added", "component_id": identifier})
        if index % config["frame_stride"] == 0 or index == last_index:
            predictions[index] = [c.copy() for c in components]
        previous = current
        previous_image = frame.image
    info = {"model": initial["model"], "device": initial["model"].get("device", "unknown"),
            "cache_hit": False, "cache_key": key, "input_hash": input_hash,
            "config_hash": fingerprint["config_hash"], "inference_time_seconds": initial["inference_time_seconds"],
            "tracking_time_seconds": time.perf_counter()-started, "tracking_frames_processed": last_index+1,
            "diagnostics": diagnostics, "tracker": "existing OpticalFlowFoodTracker; no GT initialization/corrections"}
    if inference.pinned:
        inference.cache.save(key, fingerprint, predictions, info)
    return predictions, info


def consistency_against_gt_motion(previous_pred, predicted, previous_gt, ground_truth, shape):
    """Class-union change similarity; not an instance identity or optical-flow metric."""
    labels = set(previous_gt.masks) | set(ground_truth.masks)
    common = previous_gt.valid & ground_truth.valid
    if not common.any() or not labels:
        return None
    zeros = np.zeros(shape, bool)
    values = []
    for label in labels:
        p_change = previous_pred.get(label, zeros) ^ predicted.get(label, zeros)
        g_change = previous_gt.masks.get(label, zeros) ^ ground_truth.masks.get(label, zeros)
        values.append(float((p_change[common] == g_change[common]).mean()))
    return float(np.mean(values))


def temporal_case(dataset, case, variant, config, inference, directory):
    app = inference.config
    source = dataset.get_frames(case, variant)
    try:
        labels = dataset.get_labels(case)
        tracking = {**config["benchmark"], "tracking": app["tracking"]}
        # Hash all video bytes, or every image in an annotated real sequence.
        if getattr(source, "files", None):
            from .common import digest
            input_hash = digest([(str(path.name), file_hash(path)) for path in source.files])
        else:
            input_hash = file_hash(source.path)
        frames, info = track_predictions(source, labels, tracking, inference, input_hash)
        per_frame, events, failures = [], list(info["diagnostics"]), 0
        previous = None
        for index, components in sorted(frames.items()):
            frame = source.read(index)
            frame_dir = directory / f"frame_{index:06d}"
            try:
                # GT is accessed after the entire inference/tracking trajectory is complete.
                truth = dataset.get_masks(case, index, variant)
                metrics, gt_masks, predicted = evaluate_segmentation(components, truth, frame.image.shape[:2])
                metrics.update(frame_index=index, timestamp=frame.timestamp, status="ok",
                               uncertain_components=[c.component_id for c in components if c.uncertain])
                metrics["semantic_change_agreement"] = None
                if previous:
                    previous_pred, previous_gt = previous
                    metrics["semantic_change_agreement"] = consistency_against_gt_motion(previous_pred, predicted, previous_gt, truth, frame.image.shape[:2])
                previous = predicted, truth
                for label, detail in metrics["per_class"].items():
                    if detail["gt_pixels"] and detail["predicted_pixels"] == 0:
                        events.append({"frame_index": index, "kind": "semantic_class_missing", "label": label,
                                       "note": "May be an initialization miss; does not by itself establish a subsequent tracking loss"})
                    elif detail["gt_pixels"] and detail["iou"] < config["benchmark"]["failure_iou"]:
                        events.append({"frame_index": index, "kind": "low_iou_possible_drift", "label": label, "iou": detail["iou"]})
                    if label in gt_masks:
                        count = cv2.connectedComponents(gt_masks[label].astype(np.uint8))[0]-1
                        if count > 1:
                            events.append({"frame_index": index, "kind": "disconnected_gt_regions", "label": label, "region_count": count,
                                           "note": "Disconnected semantic regions do not establish an instance split"})
                if truth.metadata.get("synthetic_occlusion_rectangle") is not None:
                    events.append({"frame_index": index, "kind": "synthetic_occlusion_variant", "note": "Occluded pixels excluded from visible-mask metrics; no claim of real hand detection"})
                is_failure = metrics["mean_iou"] < config["benchmark"]["failure_iou"] or bool(metrics["uncertain_components"])
                if config["benchmark"]["save_masks"]:
                    save_predictions(frame_dir / "predicted_masks", components, predicted)
                if config["benchmark"]["save_failure_cases"] and is_failure and failures < config["benchmark"]["max_failure_frames"]:
                    frame_dir.mkdir(parents=True, exist_ok=True)
                    save_comparison(frame_dir, frame.image, gt_masks, predicted, metrics)
                    failures += 1
                per_frame.append(metrics)
            except (BenchmarkError, OSError, ValueError) as exc:
                per_frame.append({"frame_index": index, "status": "error", "error": str(exc), "mean_iou": None})
                events.append({"frame_index": index, "kind": "evaluation_error", "error": str(exc)})
        valid = [f for f in per_frame if f["status"] == "ok"]
        if not valid:
            raise BenchmarkError("No annotated frames could be evaluated; verify frame/mask correspondence.")
        # Average per-class frame counts for the shared summary format; preserve full per-frame details.
        from .metrics import aggregate
        aggregated = aggregate([{**m, "case_id": str(m["frame_index"])} for m in valid])
        last = valid[-1]
        pooled = aggregated["pooled_per_class"]
        per_class = {label: {**values, "gt_pixels": values["tp"]+values["fn"],
                              "predicted_pixels": values["tp"]+values["fp"]} for label, values in pooled.items()}
        record = {**last, **info, "case_id": f"{case.case_id}/{variant}",
                  "status": "ok" if len(valid) == len(per_frame) else "error",
                  "source_case_id": case.case_id, "variant": variant, "per_frame": per_frame,
                  "source_metadata": case.metadata,
                  "mean_iou": aggregated["mean_iou"], "average_temporal_iou": aggregated["mean_iou"],
                  "mean_dice": aggregated["mean_dice"], "precision": aggregated["precision"], "recall": aggregated["recall"],
                  "per_class": per_class, "num_gt_classes": sum(m["gt_pixels"] > 0 for m in per_class.values()),
                  "num_predicted_classes": sum(m["predicted_pixels"] > 0 for m in per_class.values()),
                  "gt_classes_detected": sum(m["tp"] > 0 for m in per_class.values()),
                  "missed_classes": sorted(label for label, m in per_class.items() if m["gt_pixels"] and not m["tp"]),
                  "false_classes": sorted(label for label, m in per_class.items() if not m["gt_pixels"] and m["predicted_pixels"]),
                  "frame_summary": aggregated, "temporal_metric_policy": "mean over evaluated visible frames; pooled per-class counts also retained",
                  "evaluated_frames": len(valid), "failed_evaluation_frames": len(per_frame)-len(valid),
                  "events": events, "failure_visualizations_saved": failures,
                  "identity_evaluation": {"available": False, "id_switches": None,
                                           "reason": "Dataset annotations do not establish persistent instance identities; internal ID events are diagnostics only"},
                  "algorithm_label_changes": sum(event["kind"] == "algorithm_label_changed" for event in events),
                  "tracking_failures": sum(event["kind"] in {"mask_lost", "semantic_class_missing", "low_iou_possible_drift", "tracking_uncertain"} for event in events)}
        agreement = [f["semantic_change_agreement"] for f in valid if f.get("semantic_change_agreement") is not None]
        record["semantic_change_agreement"] = float(np.mean(agreement)) if agreement else None
        if record["status"] != "ok":
            record["error"] = f"{record['failed_evaluation_frames']} annotated frames failed evaluation; see per_frame"
        return record
    finally:
        source.close()


def run_temporal(dataset, cases, config, inference, variants=None):
    root = Path(config["benchmark"]["output_dir"]) / config["dataset"]["name"]
    records = []
    for case in cases:
        selected = variants or case.metadata.get("variants", ["static"])
        for variant in selected:
            directory = root / case.case_id / "temporal" / variant
            directory.mkdir(parents=True, exist_ok=True)
            with case_log(directory / "logs.txt"):
                LOG.info("Tracking %s/%s with existing optical-flow pipeline", case.case_id, variant)
                try:
                    record = temporal_case(dataset, case, variant, config, inference, directory)
                except Exception as exc:
                    record = {"case_id": f"{case.case_id}/{variant}", "status": "error", "error": str(exc), "mean_iou": None}
                    LOG.error("Temporal case failed: %s", exc)
                write_json(directory / "metrics.json", record)
                records.append(record)
            save_summary(root, records, config, "temporal_summary")
    if not records:
        raise BenchmarkError("No temporal cases found; prepare videos first.")
    summary = save_summary(root, records, config, "temporal_summary")
    print_report(summary, "Temporal mask benchmark (not instance ID accuracy)")
    return summary
