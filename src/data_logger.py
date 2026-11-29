import csv
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
import json
import os
from pathlib import Path
import platform

import cv2
import numpy as np
from .local_ground_truth import AUDIT_FIELDS


CSV_FIELDS = ["trial_id", "sample_id", "timestamp", "frame_index", "x", "y", "component_id",
              "component_label", "sensor_result", "change_detected", "change_score", "status",
              "after_frame_index", "after_timestamp", "association_status", "tracking_uncertain",
              "comparison_valid", "comparison_note", "before_frame_reference", "after_frame_reference",
              "before_mask_reference", "after_mask_reference", "changed_region_mask_reference"]
CSV_FIELDS += ["meal_state_before", "meal_state_after", "sample_origin_region_reference",
               "sample_origin_region_after_reference", "origin_confidence", "ambiguity_state", "origin_method"]
CSV_FIELDS += ["timestamp_start", "timestamp_complete", "detection_status", "researcher_confirmed",
               "researcher_corrected", "review_decision", "coordinate_frame", "normalized_frame_xy",
               "component_relative_xy", "component_reference_bbox"]
CSV_FIELDS += AUDIT_FIELDS


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class TrialLogger:
    """Durable event snapshots. A reset creates a new directory; no trial is overwritten."""
    def __init__(self, output_root, config, model_info=None):
        root = Path(output_root)
        root.mkdir(parents=True, exist_ok=True)
        number = 1
        while True:
            self.path = root / f"trial_{number:03d}"
            try:
                self.path.mkdir()
                break
            except FileExistsError:
                number += 1
        self.trial_id = self.path.name
        for name in ("frames", "masks", "change_masks", "tracking_cache", "meal_states"):
            (self.path / name).mkdir()
        versions = {}
        for name in ("numpy", "opencv-python", "torch", "torchvision", "transformers", "PyYAML"):
            try:
                versions[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                pass
        self.state = {"schema_version": 2, "trial_id": self.trial_id, "created_at": utc_now(),
                      "status": "active", "config": config, "model": model_info or {},
                      "environment": {"python": platform.python_version(), "platform": platform.platform(),
                                      "packages": versions},
                      "coordinate_system": "native source-image pixels; x right, y down; historical regions/coordinates belong only to their referenced state",
                      "timestamp_definition": "source seconds = zero-based frame_index / source_fps; wall-clock events in events.jsonl",
                      "sensor_notice": "SIMULATED molecular results. RGB provides no allergen safety determination.",
                      "components": [], "component_snapshots": [], "meal_states": [], "samples": []}
        self.closed = False
        self.flush()
        self.update_samples([])

    @staticmethod
    def _json(path, value):
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        os.replace(temp, path)

    def flush(self):
        self._json(self.path / "trial.json", self.state)

    def event(self, kind, **fields):
        with (self.path / "events.jsonl").open("a") as stream:
            stream.write(json.dumps({"wall_time": utc_now(), "event": kind, **fields}, allow_nan=False) + "\n")
            stream.flush()

    def save_image(self, reference, image):
        path = self.path / reference
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), image):
            raise OSError(f"Could not write {path}")
        return reference

    def save_mask(self, reference, mask):
        return self.save_image(reference, np.asarray(mask, dtype=np.uint8) * 255)

    def save_components(self, components, frame_index, kind="accepted"):
        serial = []
        revision = len(self.state["component_snapshots"])
        for component in components:
            data = asdict(component)
            del data["mask"]
            data["mask_reference"] = self.save_mask(
                f"masks/{kind}_{revision:03d}_{component.component_id}_f{frame_index:06d}.png", component.mask)
            data["frame_index"] = frame_index
            serial.append(data)
        snapshot = {"kind": kind, "frame_index": frame_index, "components": serial}
        self.state["component_snapshots"].append(snapshot)
        self.state["components"] = serial
        self.flush()
        self.event("components_saved", snapshot_kind=kind, frame_index=frame_index, component_ids=[c.component_id for c in components])

    def update_samples(self, samples):
        self.state["samples"] = [sample.to_dict() if sample.detection_status is not None else asdict(sample) for sample in samples]
        self.flush()
        path = self.path / "samples.csv"
        temp = path.with_suffix(".csv.tmp")
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for sample in self.state["samples"]:
                row = {**sample, "trial_id": self.trial_id,
                       "component_id": sample["food_component_id"], "component_label": sample["food_component_label"]}
                writer.writerow({key: json.dumps(row.get(key)) if isinstance(row.get(key),(dict,list)) and key in AUDIT_FIELDS else row.get(key) for key in CSV_FIELDS})
        os.replace(temp, path)

    def save_meal_state(self, state, frame):
        state.rgb_frame_reference = self.save_image(f"meal_states/{state.meal_state_id}/frame.png", frame.image)
        references = {c.component_id: self.save_mask(f"meal_states/{state.meal_state_id}/{c.component_id}.png", c.mask)
                      for c in state.components}
        record = state.to_dict(references)
        self._json(self.path / "meal_states" / state.meal_state_id / "state.json", record)
        self.state["meal_states"].append(record)
        self.flush()
        self.event("meal_state_created", meal_state_id=state.meal_state_id, frame_index=state.frame_index,
                   segmentation=state.segmentation)
        return record

    def close(self, reason="closed"):
        if not self.closed:
            self.state.update(status=reason, ended_at=utc_now())
            self.flush()
            self.event("trial_closed", reason=reason)
            self.closed = True
