import csv
import json
import logging
from pathlib import Path
from .common import BenchmarkError, case_log, file_hash, load_image, package_versions, read_json, save_image, write_json
from .metrics import aggregate, evaluate_segmentation
from .visualization import save_comparison, save_predictions

LOG = logging.getLogger(__name__)
CSV_FIELDS = ["case_id", "status", "num_gt_classes", "num_predicted_classes", "mean_iou", "mean_dice",
              "precision", "recall", "missed_classes", "false_classes", "inference_time_seconds",
              "execution_time_seconds", "device", "cache_hit", "error"]


def save_summary(root, records, config, name="summary"):
    summary = aggregate(records)
    summary.update(config=config, environment=package_versions(),
                   notice="Oracle candidate labels derived from annotations; no GT masks enter inference. No claims about real sampling or molecular sensing.")
    manifest_path = Path(config["dataset"]["root"]) / config["dataset"]["name"] / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        summary["dataset_manifest"] = {"path": str(manifest_path), "sha256": file_hash(manifest_path),
            "preparation": {key: manifest.get(key) for key in ["dataset", "source", "preparation_key", "selection", "requested_cases", "prepared_cases", "class_map_hash", "license_status"]}}
    summary["quality_review_case_ids"] = [r["case_id"] for r in records if r.get("quality_failure_reasons")]
    write_json(root / f"{name}.json", summary)
    temp = root / f"{name}.csv.tmp"
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for record in records:
            row = {key: record.get(key) for key in CSV_FIELDS}
            for key in ("missed_classes", "false_classes"):
                row[key] = json.dumps(row[key]) if row[key] is not None else ""
            writer.writerow(row)
    temp.replace(root / f"{name}.csv")
    return summary


def print_report(summary, title="FoodSeg103 semantic benchmark"):
    def value(key):
        return f"{summary[key]:.6f}" if summary.get(key) is not None else "N/A (no successful evaluations)"
    print(f"\n{title}\n" + "-"*len(title))
    print(f"Cases attempted: {summary['attempted_cases']}; successful: {summary['successful_cases']}; failed: {summary['failed_cases']}")
    print(f"Mean IoU: {value('mean_iou')}\nMean Dice: {value('mean_dice')}")
    print(f"Failure-penalized mean IoU: {value('mean_iou_failure_penalized')}")
    print(f"GT class occurrences with any correctly labeled overlap: {summary['gt_classes_detected']} / {summary['gt_class_occurrences']}")
    for title, key in [("Missed labels", "missed_labels"), ("Unexpected labels", "false_labels")]:
        print(title + ": " + (", ".join(f"{label}: {count}" for label, count in sorted(summary[key].items())) or "none"))
    for record in summary["cases"]:
        if record.get("status") != "ok":
            print(f"FAILED {record['case_id']}: {record.get('error', 'unknown error')}")


def run_static(dataset, cases, config, inference):
    root = Path(config["benchmark"]["output_dir"]) / config["dataset"]["name"]
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for case in cases:
        directory = root / case.case_id
        directory.mkdir(parents=True, exist_ok=True)
        # Clear only known rendered artifacts; a failed rerun cannot display an older comparison as current.
        for name in ("prediction_overlay.png", "ground_truth_overlay.png", "comparison.png"):
            (directory / name).unlink(missing_ok=True)
        with case_log(directory / "logs.txt"):
            LOG.info("Starting static case %s", case.case_id)
            try:
                image = load_image(case.directory / "source.jpg")
                labels = dataset.get_labels(case)
                components, info = inference.predict(image, labels)
                # Ground-truth pixels are opened ONLY AFTER predictions have been obtained.
                ground_truth = dataset.get_masks(case)
                metrics, truth, predicted = evaluate_segmentation(components, ground_truth, image.shape[:2])
                record = {**metrics, "case_id": case.case_id, "status": "ok", **info,
                          "device": info["model"].get("device", "unknown"), "candidate_labels": labels,
                          "source_id": case.metadata.get("source_id"), "num_instances": len(components)}
                record.update(case_metadata=case.metadata, ground_truth_hash=file_hash(case.directory / "ground_truth.png"),
                              input_file_hash=file_hash(case.directory / "source.jpg"),
                              uncertain_components=[c.component_id for c in components if c.uncertain])
                reasons = []
                if metrics["mean_iou"] < config["benchmark"]["failure_iou"]:
                    reasons.append("low_iou")
                if metrics["missed_classes"]:
                    reasons.append("missed_classes")
                if record["uncertain_components"]:
                    reasons.append("uncertain_model_masks")
                record["quality_failure_reasons"] = reasons
                if config["benchmark"]["save_masks"]:
                    save_predictions(directory / "predicted_masks", components, predicted)
                if config["benchmark"]["save_visualizations"] or (config["benchmark"]["save_failure_cases"] and reasons):
                    save_comparison(directory, image, truth, predicted, metrics)
                LOG.info("IoU %.6f Dice %.6f; %d predicted classes; cache=%s", record["mean_iou"], record["mean_dice"], record["num_predicted_classes"], info["cache_hit"])
            except Exception as exc:
                record = {"case_id": case.case_id, "status": "error", "error": str(exc), "error_type": type(exc).__name__,
                          "mean_iou": None, "mean_dice": None,
                          "action": "Check case logs/data; install requirements-benchmark.txt and ensure model weights are available. Re-run with --force to regenerate predictions."}
                LOG.error("Case %s failed: %s", case.case_id, exc)
            write_json(directory / "metrics.json", record)
            records.append(record)
        # Persist partial progress after every case, not only at the end of a slow run.
        save_summary(root, records, config)
    if not records:
        raise BenchmarkError("No cases to benchmark. Run tools.prepare_test_data first.")
    summary = save_summary(root, records, config)
    print_report(summary)
    return summary
