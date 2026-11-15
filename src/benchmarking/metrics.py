from collections import Counter
import cv2
import numpy as np
from .common import BenchmarkError
from .datasets import normalize_label


def align_mask(mask, shape, actions=None, label=""):
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise BenchmarkError(f"{label}: expected a 2D mask, got {mask.shape}")
    if tuple(mask.shape) == tuple(shape):
        return mask.astype(bool)
    if min(*mask.shape, *shape) < 1 or not np.isclose(mask.shape[1]/mask.shape[0], shape[1]/shape[0], rtol=.01):
        raise BenchmarkError(f"{label}: cannot align mask {mask.shape} to {shape}; aspect ratios differ. Cropping/rotation must be explicitly aligned, not silently resized.")
    if actions is not None:
        actions.append({"label": label, "from_shape": list(mask.shape), "to_shape": list(shape), "operation": "nearest_neighbor_scale_only"})
    return cv2.resize(mask.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)


def semantic_union(components, shape, actions=None):
    result = {}
    for component in components:
        label = normalize_label(component.label)
        if not label:
            raise BenchmarkError("Prediction contains an empty semantic label")
        mask = align_mask(component.mask, shape, actions, label)
        result[label] = result.get(label, np.zeros(shape, bool)) | mask
    return result


def binary_metrics(predicted, truth, valid=None):
    if predicted.shape != truth.shape or (valid is not None and valid.shape != truth.shape):
        raise BenchmarkError("Metric arrays must be explicitly aligned before comparison")
    valid = np.ones(truth.shape, bool) if valid is None else valid
    p, g = predicted.astype(bool) & valid, truth.astype(bool) & valid
    tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
    return {"tp": tp, "fp": fp, "fn": fn,
            "iou": tp/(tp+fp+fn) if tp+fp+fn else None,
            "dice": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            "precision": tp/(tp+fp) if tp+fp else 0.0,
            "recall": tp/(tp+fn) if tp+fn else 0.0}


def evaluate_segmentation(components, ground_truth, shape):
    valid = ground_truth.valid
    if tuple(valid.shape) != tuple(shape) or not valid.any():
        raise BenchmarkError("Ground truth has different geometry or no valid evaluation pixels")
    actions = []
    predicted = {label: mask & valid for label, mask in semantic_union(components, shape, actions).items()}
    predicted = {label: mask for label, mask in predicted.items() if mask.any()}
    truth = {}
    for label, mask in ground_truth.masks.items():
        if tuple(mask.shape) != tuple(shape):
            raise BenchmarkError(f"Ground truth {label} has mismatched geometry; fix dataset preparation/alignment")
        normalized = normalize_label(label)
        truth[normalized] = truth.get(normalized, np.zeros(shape, bool)) | (mask & valid)
    truth = {label: mask for label, mask in truth.items() if mask.any()}
    labels = sorted(set(truth) | set(predicted))
    if not labels:
        raise BenchmarkError("No visible annotated or predicted foreground class to evaluate")
    empty = np.zeros(shape, bool)
    per_class = {label: {**binary_metrics(predicted.get(label, empty), truth.get(label, empty), valid),
                         "gt_pixels": int(truth.get(label, empty).sum()),
                         "predicted_pixels": int(predicted.get(label, empty).sum())} for label in labels}
    overlap = np.zeros(shape, np.uint16)
    for mask in predicted.values():
        overlap += mask
    tp, fp, fn = (sum(m[key] for m in per_class.values()) for key in ("tp", "fp", "fn"))
    metrics = {"per_class": per_class, "num_gt_classes": len(truth), "num_predicted_classes": len(predicted),
               "mean_iou": float(np.mean([m["iou"] for m in per_class.values()])),
               "mean_iou_gt": float(np.mean([per_class[label]["iou"] for label in truth])) if truth else None,
               "mean_dice": float(np.mean([m["dice"] for m in per_class.values()])),
               "precision": float(np.mean([m["precision"] for m in per_class.values()])),
               "recall": float(np.mean([m["recall"] for m in per_class.values()])),
               "micro_precision": tp/(tp+fp) if tp+fp else 0.0,
               "micro_recall": tp/(tp+fn) if tp+fn else 0.0,
               "micro_dice": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0,
               "missed_classes": sorted(label for label in truth if per_class[label]["tp"] == 0),
               "false_classes": sorted(set(predicted)-set(truth)),
               "gt_classes_detected": sum(per_class[label]["tp"] > 0 for label in truth),
               "gt_classes_at_iou_0_5": sum(per_class[label]["iou"] >= .5 for label in truth),
               "alignment_actions": actions, "overlapping_predicted_pixels": int((overlap > 1).sum()),
               "evaluation": ground_truth.metadata,
               "metric_policy": "one-vs-rest semantic unions; foreground GT+predicted class macro average; no fuzzy matching; ignored pixels excluded"}
    return metrics, truth, predicted


def aggregate(records):
    successful = [r for r in records if r.get("status") == "ok"]
    failed = [r for r in records if r.get("status") != "ok"]
    result = {"attempted_cases": len(records), "successful_cases": len(successful), "failed_cases": len(failed),
              "failed_case_ids": [r["case_id"] for r in failed], "cases": records,
              "averaging_policy": "Reported means use successful evaluations; failures remain in cases and count. Failure-penalized mIoU assigns failed attempts zero."}
    for key in ("mean_iou", "mean_dice", "precision", "recall"):
        values = [r[key] for r in successful if r.get(key) is not None]
        result[key] = float(np.mean(values)) if values else None
    result["mean_iou_failure_penalized"] = sum(r["mean_iou"] for r in successful)/len(records) if records else None
    result["gt_classes_detected"] = sum(r["gt_classes_detected"] for r in successful)
    result["gt_class_occurrences"] = sum(r["num_gt_classes"] for r in successful)
    result["missed_labels"] = dict(Counter(label for r in successful for label in r["missed_classes"]))
    result["false_labels"] = dict(Counter(label for r in successful for label in r["false_classes"]))
    totals = {}
    for case in successful:
        for label, metric in case["per_class"].items():
            target = totals.setdefault(label, {"tp": 0, "fp": 0, "fn": 0})
            for key in target:
                target[key] += metric[key]
    result["pooled_per_class"] = {label: {**counts, "iou": counts["tp"]/sum(counts.values()) if sum(counts.values()) else None,
                                         "dice": 2*counts["tp"]/(2*counts["tp"]+counts["fp"]+counts["fn"]) if sum(counts.values()) else None}
                                  for label, counts in totals.items()}
    return result
