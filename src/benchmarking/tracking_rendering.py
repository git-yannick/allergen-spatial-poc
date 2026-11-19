"""Visualization-only MP4 export. No model loading, ground truth, or metric calculation."""
import hashlib
import json
import logging
from pathlib import Path
import re
from zipfile import BadZipFile

import cv2
import numpy as np

from ..models import FoodComponent
from ..tracking import OpticalFlowFoodTracker
from .common import BenchmarkError, digest, file_hash, package_versions, read_json, write_json
from .config import application_config
from .inference import PredictionCache, cache_key
from .visualization import color_for

LOG = logging.getLogger(__name__)


def source_hash(source):
    if getattr(source, "files", None):
        return digest([(str(path.name), file_hash(path)) for path in source.files])
    return file_hash(source.path)


def _load_archive(path):
    """Read the existing pickle-free cache format without constructing HeadlessInference."""
    try:
        with np.load(path, allow_pickle=False) as data:
            fingerprint = json.loads(str(data["metadata"]))["fingerprint"]
        result = PredictionCache(path.parent).load(path.stem, fingerprint)
        if result is None:
            raise ValueError("invalid archive/fingerprint")
        return result, fingerprint
    except (OSError, ValueError, KeyError, EOFError, BadZipFile) as exc:
        raise BenchmarkError(f"Cannot read tracking archive {path}: {exc}. Re-run the temporal benchmark with --render-videos.") from exc


def load_checkpoints(directory, record, cache_dir, input_hash):
    key = record.get("cache_key")
    if key and re.fullmatch(r"[0-9a-f]{64}", key):
        path = Path(cache_dir) / f"{key}.npz"
        if path.exists():
            (frames, info), fingerprint = _load_archive(path)
            if fingerprint.get("input_hash") != input_hash or info.get("input_hash") != input_hash:
                raise BenchmarkError("Tracking cache input does not match the source video. Re-run the temporal benchmark.")
            return frames, "benchmark_prediction_cache"
    # Supports unpinned/uncached models and moved/deleted global caches. These are
    # prediction masks written by the benchmark, never ground-truth masks.
    frames = {}
    for row in record.get("per_frame", []):
        index = row["frame_index"]
        root = directory / f"frame_{index:06d}" / "predicted_masks"
        if not (root / "index.json").exists():
            continue
        components = []
        for item in read_json(root / "index.json")["instances"]:
            mask = cv2.imread(str(root / item["mask"]), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise BenchmarkError(f"Missing predicted mask {root / item['mask']}; re-run with --render-videos.")
            components.append(FoodComponent(item["component_id"], item["label"], mask > 0,
                                            confidence=item["confidence"], uncertain=item["uncertain"],
                                            provenance=item.get("provenance", "saved_prediction")))
        frames[index] = components
    if 0 not in frames:
        raise BenchmarkError("No cached frame-zero tracking prediction is available. Run tools.run_benchmark --temporal --render-videos first; the standalone renderer never runs model inference.")
    return frames, "saved_prediction_pngs"


def _snapshot_hash(frames):
    return digest({str(index): [{"component_id": c.component_id, "label": c.label,
                                "confidence": c.confidence, "uncertain": c.uncertain,
                                "shape": list(c.mask.shape),
                                "mask": hashlib.sha256(c.mask.tobytes()).hexdigest()}
                               for c in components] for index, components in sorted(frames.items())})


def _check_checkpoint(actual, expected, index):
    current = {c.component_id: c for c in actual}
    if len(current) != len(actual) or set(current) != {c.component_id for c in expected}:
        raise BenchmarkError(f"Tracking replay differs from cached IDs at frame {index}. Re-run the temporal benchmark with --render-videos.")
    for old in expected:
        new = current[old.component_id]
        if (new.label != old.label or new.uncertain != old.uncertain or
                not np.isclose(new.confidence, old.confidence, rtol=1e-6, atol=1e-7) or
                not np.array_equal(new.mask, old.mask)):
            raise BenchmarkError(f"Tracking replay differs from cached {old.component_id} at frame {index}. Check the original tracking config/library versions and rerun the benchmark; masks are not interpolated.")


def complete_tracking_frames(source, checkpoints, count, tracking_settings):
    """Replay the original tracker only when old caches lack intermediate frames."""
    if 0 not in checkpoints or count < 1 or count > source.frame_count:
        raise BenchmarkError("Tracking snapshots do not cover a valid source-frame range.")
    if all(index in checkpoints for index in range(count)):
        return {i: checkpoints[i] for i in range(count)}, "complete_cached_predictions"
    tracker = OpticalFlowFoodTracker(tracking_settings)
    tracker.initialize(source.read(0), checkpoints[0])
    frames = {0: [c.copy() for c in checkpoints[0]]}
    for index in range(1, count):
        components = tracker.update(source.read(index))
        if index in checkpoints:
            _check_checkpoint(components, checkpoints[index], index)
        frames[index] = components
    return frames, "original_tracker_replay_checked_against_cached_frames"


def _fit_text(text, width, scale=.5):
    size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    return min(scale, scale*max(1, width-12)/max(size[0], 1))


def _label(image, text, point, color, occupied):
    scale = _fit_text(text, image.shape[1], max(.45, min(.7, image.shape[0]/850)))
    (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    candidates = []
    step = height+baseline+7
    for dy in (0, -step, step, -2*step, 2*step, -3*step, 3*step):
        for dx in (0, -width//2, width//2):
            x = min(max(3, point[0]+dx-width//2), max(3, image.shape[1]-width-4))
            y = min(max(height+4, point[1]+dy), max(height+4, image.shape[0]-baseline-3))
            box = (x-2, y-height-3, x+width+2, y+baseline+2)
            overlap = sum(max(0, min(box[2], other[2])-max(box[0], other[0])) *
                          max(0, min(box[3], other[3])-max(box[1], other[1])) for other in occupied)
            distance = (x+width/2-point[0])**2 + (y-height/2-point[1])**2
            candidates.append((overlap, distance, x, y, box))
    _, distance, x, y, box = min(candidates)
    occupied.append(box)
    if distance > 20**2:
        anchor = (int(x+width/2), int(y-height/2))
        cv2.line(image, point, anchor, color, 1, cv2.LINE_AA)
        cv2.circle(image, point, 2, color, -1)
    cv2.rectangle(image, (x-2, y-height-3), (x+width+2, y+baseline+2), (20, 20, 20), -1)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def annotate_tracking_frame(image, components, registry, last_positions, index, count, fps, variant, score=None, show_iou=True, frame_offset=0):
    """Paint stored tracking states; uncertainty is not inferred from IoU/confidence."""
    output = image.copy()
    current = {component.component_id: component for component in components}
    for component in components:
        if component.mask.shape != image.shape[:2]:
            raise BenchmarkError(f"Tracked mask {component.component_id} has different geometry; refusing a misaligned overlay.")
        if not component.mask.any():
            continue
        color = color_for(component.component_id)
        output[component.mask] = (output[component.mask]*.70 + np.array(color)*.30).astype(np.uint8)
        contours, _ = cv2.findContours(component.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output, contours, -1, color, 2)
    states = []
    occupied = []
    for identifier, label in registry.items():
        component = current.get(identifier)
        color = color_for(identifier)
        if component is None or not component.mask.any():
            state, status_color = "LOST", (80, 80, 255)
            if identifier in last_positions:
                point = last_positions[identifier]
                cv2.drawMarker(output, point, status_color, cv2.MARKER_TILTED_CROSS, 15, 2)
                _label(output, f"{label} [{identifier}] LOST", point, status_color, occupied)
        else:
            ys, xs = np.nonzero(component.mask)
            center = np.array([xs.mean(), ys.mean()])
            nearest = np.argmin((xs-center[0])**2+(ys-center[1])**2)
            point = int(xs[nearest]), int(ys[nearest])
            last_positions[identifier] = point
            label = component.label
            state = component.tracking_status or ("UNCERTAIN" if component.uncertain else "TRACKED")
            status_color = (50, 205, 255) if component.uncertain else (220, 220, 220)
            _label(output, f"{label} [{identifier}]" + (" ?" if component.uncertain else ""), point, color, occupied)
        states.append((identifier, label, state, status_color, color))
    # Keep status text outside the original image so no food is cropped or hidden.
    header, footer = 54, max(32, 12+22*len(states))
    h, w = image.shape[:2]
    canvas = np.full((h+header+footer+(h+header+footer)%2, w+w%2, 3), 24, np.uint8)
    canvas[header:header+h, :w] = output
    title = f"{variant} | Frame {index+frame_offset}/{count-1+frame_offset} | {(index+frame_offset)/fps:.3f} s"
    cv2.putText(canvas, title, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, _fit_text(title, w, .55), (240, 240, 240), 1, cv2.LINE_AA)
    score_text = f"IoU {score:.3f} (scored frame)" if score is not None else "IoU -- (frame not scored)"
    if not show_iou:
        score_text = "Tracking diagnostics; no ground-truth accuracy"
    cv2.putText(canvas, score_text, (6, 43), cv2.FONT_HERSHEY_SIMPLEX, _fit_text(score_text, w, .44), (180, 180, 180), 1, cv2.LINE_AA)
    if not states:
        cv2.putText(canvas, "NO TRACKED COMPONENTS", (6, header+h+22), cv2.FONT_HERSHEY_SIMPLEX,
                    _fit_text("NO TRACKED COMPONENTS", w, .5), (80, 80, 255), 1, cv2.LINE_AA)
    for row, (identifier, label, state, status_color, color) in enumerate(states):
        y = header+h+20+row*22
        cv2.rectangle(canvas, (6, y-10), (15, y), color, -1)
        text = f"{identifier} | {label} | {state}"
        cv2.putText(canvas, text, (22, y), cv2.FONT_HERSHEY_SIMPLEX, _fit_text(text, w-22, .46), status_color, 1, cv2.LINE_AA)
    return canvas


def render_tracking_video(source, frames, output_path, variant, per_frame, show_iou=True, frame_offset=0):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = len(frames)
    if set(frames) != set(range(count)) or count < 1:
        raise BenchmarkError("A video requires an exact tracking snapshot for every frame; sparse masks are not held/interpolated.")
    registry = {}
    for components in frames.values():
        for component in components:
            registry.setdefault(component.component_id, component.label)
    scores = {row["frame_index"]: row["mean_iou"] for row in per_frame if row.get("status") == "ok" and row.get("mean_iou") is not None}
    positions = {}
    first = annotate_tracking_frame(source.read(0).image, frames[0], registry, positions, 0, count, source.fps, variant, scores.get(0), show_iou, frame_offset)
    size = (first.shape[1], first.shape[0])
    temp = output_path.with_name(output_path.stem+".tmp.mp4")
    writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), source.fps, size)
    if not writer.isOpened():
        writer.release()
        raise BenchmarkError("MP4/mp4v encoder unavailable. Install the project's opencv-python build with MP4 support.")
    try:
        writer.write(first)
        for index in range(1, count):
            annotated = annotate_tracking_frame(source.read(index).image, frames[index], registry, positions, index, count, source.fps, variant, scores.get(index), show_iou, frame_offset)
            writer.write(annotated)
    finally:
        writer.release()
    # Decode every output frame, including the end, before publishing the file.
    capture = cv2.VideoCapture(str(temp))
    decoded = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if (frame.shape[1], frame.shape[0]) != size:
                raise BenchmarkError("Annotated MP4 contains inconsistent frame dimensions")
            decoded += 1
        actual_fps = capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()
    if decoded != count or not np.isclose(actual_fps, source.fps, atol=.01):
        temp.unlink(missing_ok=True)
        raise BenchmarkError(f"Annotated MP4 validation failed: {decoded}/{count} readable frames, FPS {actual_fps}.")
    temp.replace(output_path)
    return {"video": str(output_path.resolve()), "codec": "mp4v", "frame_count": count, "fps": source.fps,
            "source_start_frame": frame_offset, "source_end_frame": frame_offset+count-1,
            "frame_size": list(size), "component_colors_bgr": {key: list(color_for(key)) for key in registry},
            "iou_policy": ("Only existing scored-frame IoU shown; intervening frames show not scored" if show_iou else
                           "No IoU displayed; unannotated tracking-only visualization"),
            "lost_marker": "Last known position; not an inferred current component location"}


def render_trajectory(dataset, case, variant, config):
    root = Path(config["benchmark"]["output_dir"]) / config["dataset"]["name"] / case.case_id / "temporal"
    directory = root / variant
    record = read_json(directory / "metrics.json")
    if not record.get("tracking_frames_processed") or not record.get("input_hash"):
        raise BenchmarkError(f"{case.case_id}/{variant} has no completed tracking data. Run the temporal benchmark first.")
    source = dataset.get_frames(case, variant)
    try:
        input_hash = source_hash(source)
        if record["input_hash"] != input_hash:
            raise BenchmarkError("Source frames changed since this benchmark; rerun the temporal benchmark before rendering.")
        count = record["tracking_frames_processed"]
        if count < 1 or count > source.frame_count:
            raise BenchmarkError("Saved tracking frame count does not match this source.")
        archive = PredictionCache(directory / "tracking_frames")
        archive_manifest = directory / "tracking_frames" / "manifest.json"
        score_signature = digest(record.get("per_frame", []))
        frames = None
        if archive_manifest.exists():
            saved = read_json(archive_manifest)
            if (saved.get("input_hash") == input_hash and saved.get("benchmark_cache_key") == record.get("cache_key")
                    and saved.get("frame_count") == count and saved.get("score_signature") == score_signature
                    and re.fullmatch(r"[0-9a-f]{64}", saved.get("key", ""))):
                try:
                    key = saved["key"]
                    (frames, details), _ = _load_archive(directory / "tracking_frames" / f"{key}.npz")
                    checkpoint_source = details["checkpoint_source"]
                    verified = details["verified_checkpoint_frames"]
                    # A forced benchmark run can replace masks under the same cache key.
                    # Validate against any current snapshots before reusing a full archive.
                    original = Path(config["benchmark"]["cache_dir"]) / f"{record.get('cache_key')}.npz"
                    if original.exists() or (directory / "frame_000000/predicted_masks/index.json").exists():
                        checkpoints, checkpoint_source = load_checkpoints(directory, record, config["benchmark"]["cache_dir"], input_hash)
                        for index, expected in checkpoints.items():
                            _check_checkpoint(frames[index], expected, index)
                        verified = sorted(checkpoints)
                    mode = "persisted_full_frame_masks"
                except BenchmarkError as exc:
                    frames = None
                    LOG.warning("Full-frame archive unavailable; trying original checkpoints: %s", exc)
        if frames is None:
            checkpoints, checkpoint_source = load_checkpoints(directory, record, config["benchmark"]["cache_dir"], input_hash)
            settings = application_config(config)["tracking"]
            tracker_path = Path(__file__).resolve().parents[1] / "tracking.py"
            provenance = {"format": 1, "input_hash": input_hash, "frame_count": count, "fps": source.fps,
                          "score_signature": score_signature,
                          "benchmark_cache_key": record.get("cache_key"),
                          "checkpoint_hash": _snapshot_hash(checkpoints), "tracking_settings": settings,
                          "tracker_hash": file_hash(tracker_path)}
            key, fingerprint = cache_key(input_hash, [], record.get("model", {}), provenance, package_versions())
            frames, mode = complete_tracking_frames(source, checkpoints, count, settings)
            verified = sorted(checkpoints)
            archive.save(key, fingerprint, frames, {"mode": mode, "provenance": provenance,
                         "checkpoint_source": checkpoint_source, "verified_checkpoint_frames": verified})
            write_json(archive_manifest, {"key": key, "input_hash": input_hash, "frame_count": count,
                                         "score_signature": score_signature,
                                         "benchmark_cache_key": record.get("cache_key")})
        output = render_tracking_video(source, frames, root / f"{variant}_tracking.mp4", variant, record.get("per_frame", []))
        report = {"status": "ok", **output, "tracking_data_mode": mode,
                  "tracking_archive": str((directory / "tracking_frames" / f"{key}.npz").resolve()),
                  "checkpoint_source": checkpoint_source, "verified_checkpoint_frames": verified,
                  "source_input_hash": input_hash, "benchmark_cache_key": record.get("cache_key"),
                  "model_inference_run": False, "metrics_recomputed": False,
                  "notice": "Visualization only. Existing masks/states and scored-frame IoU; no tracking/metric algorithm changes."}
        write_json(directory / "tracking_render.json", report)
        return report
    finally:
        source.close()


def render_results(dataset, cases, config, variants=None, records=None):
    """Render current trajectories, or discover existing results for a standalone call."""
    reports = []
    for case in cases:
        root = Path(config["benchmark"]["output_dir"]) / config["dataset"]["name"] / case.case_id / "temporal"
        selected = variants
        if selected is None:
            selected = ([record["variant"] for record in records if record.get("source_case_id") == case.case_id]
                        if records is not None else [path.parent.name for path in root.glob("*/metrics.json")])
        selected = sorted(set(selected), key=lambda v: (["static", "pan", "zoom", "rotation", "occlusion", "sequence"].index(v)
                                                       if v in ["static", "pan", "zoom", "rotation", "occlusion", "sequence"] else 99, v))
        if not selected:
            raise BenchmarkError(f"No temporal results for {case.case_id}. Run tools.run_benchmark --temporal --render-videos first.")
        for variant in selected:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", variant):
                raise BenchmarkError("Invalid trajectory name")
            try:
                report = render_trajectory(dataset, case, variant, config)
                print(f"Tracking MP4: {report['video']} ({report['frame_count']} frames; {report['tracking_data_mode']})")
            except (BenchmarkError, OSError, ValueError, KeyError) as exc:
                report = {"status": "error", "case_id": case.case_id, "variant": variant, "error": str(exc)}
                LOG.error("Cannot render %s/%s: %s", case.case_id, variant, exc)
                directory = root / variant
                directory.mkdir(parents=True, exist_ok=True)
                write_json(directory / "tracking_render.json", report)
            reports.append(report)
    return reports
