"""Run the existing pipeline on an unannotated recording, without invented scores/samples."""
from collections.abc import Mapping
import csv
import logging
from pathlib import Path
import time

import numpy as np

from ..tracking import OpticalFlowFoodTracker
from ..video_source import FileVideoSource
from .common import BenchmarkError, digest, file_hash, package_versions, read_json, save_image, write_json
from .inference import HeadlessInference, PredictionCache
from .metrics import semantic_union
from .tracking_rendering import annotate_tracking_frame, render_tracking_video
from .visualization import save_predictions

LOG = logging.getLogger(__name__)


class DiskTrackingFrames(Mapping):
    """Keep one frame's masks in memory; long phone recordings need not fit in RAM."""
    def __init__(self, directory, context):
        self.directory = Path(directory)
        self.cache = PredictionCache(self.directory)
        self.context_hash = digest(context)
        path = self.directory / "manifest.json"
        existing = read_json(path) if path.exists() else {}
        self.indices = existing.get("indices", []) if existing.get("context_hash") == self.context_hash else []
        self.complete = bool(existing.get("complete") and existing.get("context_hash") == self.context_hash)

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        return iter(self.indices)

    def _identity(self, index):
        fingerprint = {"format": 1, "context_hash": self.context_hash, "frame_index": index}
        return digest(fingerprint), fingerprint

    def __getitem__(self, index):
        if index not in self.indices:
            raise KeyError(index)
        key, fingerprint = self._identity(index)
        item = self.cache.load(key, fingerprint)
        if item is None:
            raise BenchmarkError(f"Missing/corrupt tracking frame {index}. Re-run the real-video test with --force.")
        return item[0][index]

    def reset(self):
        self.indices, self.complete = [], False
        self.flush()

    def save(self, index, components):
        key, fingerprint = self._identity(index)
        self.cache.save(key, fingerprint, {index: components}, {})
        self.indices.append(index)
        if index % 30 == 0:
            self.flush()

    def flush(self, complete=False):
        self.complete = complete
        write_json(self.directory / "manifest.json", {"format": 1, "context_hash": self.context_hash,
                   "complete": complete, "indices": self.indices, "frame_count": len(self.indices)})


def describe_components(components):
    result = []
    for component in components:
        ys, xs = np.nonzero(component.mask)
        result.append({"component_id": component.component_id, "label": component.label,
                       "confidence": component.confidence, "uncertain": component.uncertain,
                       "reason": component.reason, "mask_pixels": int(component.mask.sum()),
                       "centroid_x": float(xs.mean()) if len(xs) else None,
                       "centroid_y": float(ys.mean()) if len(ys) else None})
    return result


def run_video_test(app, output, cache_dir, original=None, reviewed_components=None,
                   force=False, max_frames=None, inference=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    source = FileVideoSource(app["video"], app["sequence_fps"])
    started = time.perf_counter()
    try:
        count = min(source.frame_count, max_frames or source.frame_count)
        context = {"input_hash": file_hash(source.path), "labels": app["food_labels"],
                   "model": app["model"], "device": app["device"], "tracking": app["tracking"],
                   "reviewed_components": reviewed_components, "processed_frames": count,
                   "versions": package_versions(), "tracker_hash": file_hash(Path(__file__).resolve().parents[1] / "tracking.py"),
                   "driver_hash": file_hash(__file__)}
        context_hash = digest(context)
        frames = DiskTrackingFrames(output / "tracking_frames", context)
        summary_path = output / "summary.json"
        if frames.complete and not force and summary_path.exists():
            summary = read_json(summary_path)
            if summary.get("context_hash") != context_hash:
                raise BenchmarkError("Saved run context differs. Use a new output directory or --force.")
            LOG.info("Reusing all %d persisted tracking frames; no model or tracking rerun", len(frames))
        else:
            inference = inference or HeadlessInference(app, cache_dir, force)
            first = source.read(0)
            proposals, initial_info = inference.predict(first.image, app["food_labels"])
            save_image(output / "initial_frame.png", first.image)
            save_predictions(output / "initial_proposals", proposals, semantic_union(proposals, first.image.shape[:2]))
            registry = {c.component_id: c.label for c in proposals}
            save_image(output / "initial_raw.jpg", annotate_tracking_frame(first.image, proposals, registry, {}, 0, count, source.fps, "raw proposals"))
            components = [c.copy() for c in proposals]
            review = None
            if reviewed_components is not None:
                missing = set(reviewed_components)-set(registry)
                if missing:
                    raise BenchmarkError(f"Unknown reviewed component IDs: {sorted(missing)}")
                components = [c for c in components if c.component_id in set(reviewed_components)]
                if not components:
                    raise BenchmarkError("A reviewed initialization must retain at least one component")
                for component in components:
                    component.uncertain, component.reason = False, ""
                review = {"operation": "researcher-selected model proposals, then accepted initial masks",
                          "kept_ids": reviewed_components, "rejected_ids": [key for key in registry if key not in reviewed_components],
                          "mask_geometry_changed": False,
                          "uncertainty_reset": "Explicit initial acceptance, matching the existing UI's A action; later uncertainty is never reset automatically"}
            save_predictions(output / "initial_tracking_masks", components, semantic_union(components, first.image.shape[:2]))
            registry = {c.component_id: c.label for c in components}
            save_image(output / "initial_tracking.jpg", annotate_tracking_frame(first.image, components, registry, {}, 0, count, source.fps, "reviewed initialization" if review else "raw initialization"))
            initial = describe_components(components)
            frames.reset()
            tracker = OpticalFlowFoodTracker(app["tracking"])
            tracker.initialize(first, components)
            first_uncertain, uncertain_counts, lost_counts = {}, {}, {}
            component_ids = list(registry)
            events = []
            fields = ["frame_index", "timestamp", "component_id", "label", "confidence", "uncertain", "reason", "mask_pixels", "centroid_x", "centroid_y"]
            with (output / "tracking_diagnostics.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for index in range(count):
                    frame = first if index == 0 else source.read(index)
                    if index:
                        components = tracker.update(frame)
                    frames.save(index, components)
                    for description in describe_components(components):
                        identifier = description["component_id"]
                        writer.writerow({"frame_index": index, "timestamp": frame.timestamp, **description})
                        if description["uncertain"]:
                            uncertain_counts[identifier] = uncertain_counts.get(identifier, 0)+1
                            if identifier not in first_uncertain:
                                first_uncertain[identifier] = {"frame_index": index, "timestamp": frame.timestamp,
                                    "reason": description["reason"], "confidence": description["confidence"]}
                                events.append({"kind": "first_uncertain_flag", "component_id": identifier, **first_uncertain[identifier]})
                        if description["mask_pixels"] == 0:
                            lost_counts[identifier] = lost_counts.get(identifier, 0)+1
                    if index % 90 == 0 or index == count-1:
                        stream.flush()
                        LOG.info("Tracked frame %d/%d (%.2f seconds)", index, count-1, frame.timestamp)
            frames.flush(complete=True)
            summary = {"status": "ok", "context_hash": context_hash, "context": context,
                       "video": str(source.path), "fps": source.fps, "source_frame_count": source.frame_count,
                       "processed_frames": count, "duration_seconds": count/source.fps,
                       "processing_size": [first.image.shape[1], first.image.shape[0]],
                       "candidate_labels": app["food_labels"], "initial_inference": initial_info,
                       "initial_proposal_count": len(proposals), "tracking_component_count": len(initial),
                       "initialization_review": review, "initial_components": initial,
                       "final_components": describe_components(components), "first_uncertain": first_uncertain,
                       "uncertain_frame_counts": {key: uncertain_counts.get(key, 0) for key in component_ids},
                       "empty_mask_frame_counts": {key: lost_counts.get(key, 0) for key in component_ids},
                       "events": events, "tracking_elapsed_seconds": time.perf_counter()-started,
                       "accuracy_metrics": None, "ground_truth_available": False,
                       "sample_events_created": 0, "molecular_results": [],
                       "notice": "Unannotated real-video test. Confidence/uncertainty are algorithm diagnostics, not accuracy. No automatic sample inference or allergen determination."}
            if original:
                original_path = Path(original).resolve()
                summary["original_recording"] = {"path": str(original_path), "sha256": file_hash(original_path),
                                                  "unchanged": True, "processing": "Working video provided separately; original recording is read-only"}
            write_json(summary_path, summary)
        rendered = render_tracking_video(source, frames, output / "tracking.mp4",
                                         "lunch reviewed" if reviewed_components is not None else "lunch raw", [])
        summary["rendering"] = rendered
        summary["total_elapsed_seconds"] = time.perf_counter()-started
        write_json(summary_path, summary)
        return summary
    finally:
        source.close()
