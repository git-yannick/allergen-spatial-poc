"""Render held meal-state snapshots over RGB video. No inference or motion estimation."""
from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import logging
import math
from pathlib import Path

import cv2
import numpy as np

from .benchmarking.common import read_json, write_json
from .benchmarking.visualization import color_for
from .models import MealState

LOG = logging.getLogger(__name__)
HEADER, FOOTER = 132, 112


def frame_digest(image):
    """Same RGB-buffer fingerprint as the existing semantic prediction cache."""
    return hashlib.sha256(str((image.shape, image.dtype.str)).encode()+image.tobytes()).hexdigest()


def load_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Missing/corrupt saved mask: {path}. Supply completed meal-state results; rendering never runs inference.")
    return mask > 0


@dataclass
class Snapshot:
    number: int
    state: MealState


@dataclass
class SavedEvent:
    number: int
    sample_id: int
    before_frame: int
    after_frame: int
    sensor_result: str
    origin_status: str
    uncertain: bool
    changed_region: np.ndarray


@dataclass
class MealVideoTimeline:
    snapshots: list[Snapshot]
    events: list[SavedEvent]
    fingerprints: dict
    results_dir: Path

    def view(self, index, highlight_frames):
        position = bisect_right([s.state.frame_index for s in self.snapshots], index)-1
        snapshot = self.snapshots[position] if position >= 0 else None
        confirmed = [event for event in self.events if event.after_frame <= index]
        latest = confirmed[-1] if confirmed else None
        pending = next((e for e in self.events if e.before_frame <= index < e.after_frame), None)
        highlight = latest if latest and index-latest.after_frame < highlight_frames else None
        return snapshot, latest, pending, highlight

    def intervals(self, count):
        return [{"meal_state_number": s.number, "meal_state_id": s.state.meal_state_id,
                 "start_frame": s.state.frame_index,
                 "end_frame_exclusive": self.snapshots[i+1].state.frame_index if i+1 < len(self.snapshots) else count}
                for i, s in enumerate(self.snapshots)]


def load_timeline(results_dir, explicit_pairs, source):
    root = Path(results_dir).resolve()
    summary_path = root/"summary.json"
    if not summary_path.exists():
        raise ValueError(f"No saved meal-state run at {root}. Run tools.test_meal_states on the explicit pairs first; this renderer cannot compute missing states.")
    run = read_json(summary_path)
    if run.get("explicit_pairs") != explicit_pairs or len(run.get("events", [])) != len(explicit_pairs):
        raise ValueError("Events do not match the completed saved run. Provide its matching --events and --results-dir; no inference is performed.")
    snapshots, events, fingerprints = [], [], {}
    for i, pair in enumerate(explicit_pairs):
        before, after = pair["before_frame"], pair["after_frame"]
        if not 0 <= before < after < source.frame_count or (i and before < events[-1].after_frame):
            raise ValueError("Video rendering requires chronological, nonoverlapping explicit event pairs within the source")
        directory = root/f"event_{i+1:03d}"
        path = directory/"summary.json"
        if not path.exists():
            raise ValueError(f"Missing saved event {path}; the renderer never generates predictions")
        record = read_json(path)
        sample = record.get("sample_event", {})
        if sample.get("status") != "completed" or sample.get("sensor_result") in {None, "PENDING"}:
            raise ValueError(f"Event {i+1} has no completed saved SampleEvent/sensor result")
        for key, expected in [("before_state", before), ("after_state", after)]:
            state_record = record[key]
            if (state_record["frame_index"] != expected or
                not math.isclose(state_record["timestamp"], expected/source.fps, abs_tol=.01/source.fps)):
                raise ValueError(f"Saved {key} frame/time differs from the configured video/event {i+1}")
            sample_key = "meal_state_before" if key == "before_state" else "meal_state_after"
            if sample.get(sample_key) != state_record["meal_state_id"]:
                raise ValueError(f"Sample {i+1} references a different saved {key}")
            expected_hash = state_record.get("segmentation", {}).get("input_hash")
            if expected_hash:
                if expected in fingerprints and fingerprints[expected] != expected_hash:
                    raise ValueError("Saved endpoint fingerprints disagree")
                fingerprints[expected] = expected_hash
        if not snapshots:
            state = MealState.from_dict(record["before_state"], lambda ref: load_mask(directory/ref))
            snapshots.append(Snapshot(0, state))
        state = MealState.from_dict(record["after_state"], lambda ref: load_mask(directory/ref))
        snapshots.append(Snapshot(i+1, state))
        artifact = record.get("artifacts", {}).get("changed_region", "changed_region.png")
        events.append(SavedEvent(i+1, sample["sample_id"], before, after, sample["sensor_result"],
                                sample.get("ambiguity_state", record["sample_origin"]["status"]),
                                bool(record.get("uncertain", True)), load_mask(directory/artifact)))
    if len({e.sample_id for e in events}) != len(events):
        raise ValueError("Saved sample IDs must be unique")
    return MealVideoTimeline(snapshots, events, fingerprints, root)


def _text(image, text, x, y, color=(230, 230, 230), scale=.48, width=None):
    width = width or image.shape[1]-x-6
    length = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
    scale = min(scale, scale*max(width, 1)/max(length, 1))
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _label(image, text, point, color, occupied):
    scale = min(.48, .48*max(image.shape[1]-12, 1)/max(cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .48, 1)[0][0], 1))
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    choices = []
    for dy in [0, -22, 22, -44, 44, -66, 66]:
        for dx in [0, -w//2, w//2]:
            x = min(max(3, point[0]-w//2+dx), max(3, image.shape[1]-w-4))
            y = min(max(h+4, point[1]+dy), image.shape[0]-base-4)
            box = (x-2, y-h-3, x+w+2, y+base+2)
            overlap = sum(max(0, min(box[2], b[2])-max(box[0], b[0]))*max(0, min(box[3], b[3])-max(box[1], b[1])) for b in occupied)
            distance = (x+w/2-point[0])**2+(y-h/2-point[1])**2
            choices.append((overlap, distance, x, y, box))
    _, distance, x, y, box = min(choices)
    occupied.append(box)
    if distance > 20**2:
        cv2.line(image, point, (int(x+w/2), int(y-h/2)), color, 1, cv2.LINE_AA)
    cv2.rectangle(image, box[:2], box[2:], (20, 20, 20), -1)
    _text(image, text, x, y, color, scale)


class SnapshotPainter:
    """Precompute only saved-mask colors/labels; intermediate RGB is never analyzed."""
    def __init__(self, snapshot, shape):
        self.snapshot = snapshot
        self.colors = np.zeros((*shape, 3), np.uint8)
        self.mask = np.zeros(shape, bool)
        self.stencil = np.zeros_like(self.colors)
        occupied = []
        for component in snapshot.state.components:
            if component.mask.shape != shape:
                raise ValueError("Saved masks and background have different geometry; use the same video as the meal-state run")
            if not component.mask.any():
                continue
            color = color_for(" ".join(component.label.casefold().split()))
            self.colors[component.mask] = color
            self.mask |= component.mask
            contours, _ = cv2.findContours(component.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(self.stencil, contours, -1, color, 1)
            point = tuple(int(v) for v in component.centroid)
            text = f"{component.label} [{component.component_id}]"+(" ?" if component.uncertain else "")
            _label(self.stencil, text, point, color, occupied)
        self.stencil_mask = self.stencil.any(axis=2)

    def paint(self, image, highlight=None):
        result = image.copy()
        result[self.mask] = (image[self.mask]*.70+self.colors[self.mask]*.30).astype(np.uint8)
        if highlight is not None:
            result[highlight] = (result[highlight]*.6+np.array([190, 65, 240])*.4).astype(np.uint8)
        result[self.stencil_mask] = self.stencil[self.stencil_mask]
        return result


def annotate_video_frame(frame, timeline, painters, count, fps, highlight_frames):
    snapshot, latest, pending, highlight = timeline.view(frame.index, highlight_frames)
    image = painters[snapshot.number].paint(frame.image, highlight.changed_region if highlight else None) if snapshot else frame.image
    h, w = image.shape[:2]
    canvas = np.full((h+HEADER+FOOTER+(h+HEADER+FOOTER)%2, w+w%2, 3), 24, np.uint8)
    canvas[HEADER:HEADER+h, :w] = image
    state_name = f"Meal State {snapshot.number}" if snapshot else "Awaiting Meal State 0"
    _text(canvas, f"{state_name} | Frame {frame.index}/{count-1} | {frame.timestamp:.2f} s", 6, 21, width=w-12)
    if snapshot:
        state = snapshot.state
        uncertain = any(c.uncertain for c in state.components) or not state.components or bool(latest and latest.uncertain)
        status = "UNCERTAIN" if uncertain else "SAVED SEGMENTATION"
        _text(canvas, f"{state.meal_state_id} @ frame {state.frame_index} | {status}", 6, 43, (50, 205, 255) if uncertain else (220, 220, 220), width=w-12)
        _text(canvas, "HELD SNAPSHOT: masks stay at saved image coordinates", 6, 64, (180, 180, 180), .42, w-12)
    else:
        _text(canvas, f"First saved segmentation becomes available at frame {timeline.snapshots[0].state.frame_index}", 6, 43, width=w-12)
    if latest:
        _text(canvas, f"Sample {latest.sample_id} | sensor {latest.sensor_result} (SIMULATED)", 6, 85, width=w-12)
        _text(canvas, f"Origin: {latest.origin_status}"+(" | CHANGED REGION" if highlight else ""), 6, 106,
              (50, 205, 255) if latest.origin_status in {"UNCERTAIN", "AMBIGUOUS", "UNKNOWN"} else (220, 220, 220), width=w-12)
    else:
        _text(canvas, "No confirmed sample yet", 6, 85, width=w-12)
    if pending:
        _text(canvas, f"Sample {pending.sample_id} pending | AFTER confirmation at frame {pending.after_frame}", 6, 125, (180, 180, 180), .4, w-12)
    elif highlight:
        _text(canvas, f"Sample {latest.sample_id} confirmed at frame {latest.after_frame}", 6, 125, (220, 220, 220), .4, w-12)
    y = HEADER+h
    _text(canvas, "SAMPLE CONFIRMATIONS", 6, y+17, scale=.4, width=w-12)
    left, right, line_y = 16, max(17, w-16), y+34
    cv2.line(canvas, (left, line_y), (right, line_y), (95, 95, 95), 1)
    project = lambda index: int(left+(right-left)*index/max(count-1, 1))
    for event in timeline.events:
        x = project(event.after_frame)
        color = (50, 205, 255) if event.origin_status in {"AMBIGUOUS", "UNCERTAIN", "UNKNOWN"} else (100, 220, 120)
        cv2.circle(canvas, (x, line_y), 4, color, -1 if frame.index >= event.after_frame else 1)
        _text(canvas, f"S{event.sample_id}", max(2, min(x-8, w-28)), line_y+18, color, .37, w-12)
    cv2.drawMarker(canvas, (project(frame.index), line_y), (255, 255, 255), cv2.MARKER_TRIANGLE_DOWN, 10, 1)
    _text(canvas, "? = uncertain proposal | magenta = saved AFTER change", 6, y+78, (180, 180, 180), .38, w-12)
    _text(canvas, "Sensor results are simulated | colors follow semantic labels", 6, y+100, (180, 180, 180), .38, w-12)
    return canvas


def render_meal_state_video(source, timeline, output, highlight_seconds=1.5):
    if not math.isfinite(highlight_seconds) or highlight_seconds < 0:
        raise ValueError("--highlight-seconds must be finite and nonnegative")
    output = Path(output).resolve()
    if output.suffix.lower() != ".mp4":
        raise ValueError("Use an .mp4 output path")
    if output == source.path.resolve():
        raise ValueError("Output must differ from the source video")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.stem+".tmp.mp4")
    writer = None
    painters = None
    size = None
    checked = []
    highlight_frames = int(math.ceil(highlight_seconds*source.fps))
    try:
        for index in range(source.frame_count):
            frame = source.read(index)  # RGB decoding for background composition only.
            if index in timeline.fingerprints:
                if frame_digest(frame.image) != timeline.fingerprints[index]:
                    raise ValueError(f"Background frame {index} differs from the saved segmentation input; use matching source/results")
                checked.append(index)
            if painters is None:
                shape = frame.image.shape[:2]
                if any(event.changed_region.shape != shape for event in timeline.events):
                    raise ValueError("Saved changed-region masks differ from the background geometry")
                painters = {snapshot.number: SnapshotPainter(snapshot, shape) for snapshot in timeline.snapshots}
            annotated = annotate_video_frame(frame, timeline, painters, source.frame_count, source.fps, highlight_frames)
            if writer is None:
                size = (annotated.shape[1], annotated.shape[0])
                writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), source.fps, size)
                if not writer.isOpened():
                    raise ValueError("OpenCV MP4/mp4v encoder unavailable")
            writer.write(annotated)
            if index % 150 == 0 or index == source.frame_count-1:
                LOG.info("Composed background frame %d/%d; saved masks only", index, source.frame_count-1)
        writer.release()
        writer = None
        capture = cv2.VideoCapture(str(temp))
        decoded = 0
        try:
            actual_fps = capture.get(cv2.CAP_PROP_FPS)
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                if (image.shape[1], image.shape[0]) != size:
                    raise ValueError("Output MP4 frame geometry changed")
                decoded += 1
        finally:
            capture.release()
        if decoded != source.frame_count or not np.isclose(actual_fps, source.fps, atol=.01):
            raise ValueError(f"MP4 validation failed: decoded {decoded}/{source.frame_count} frames at {actual_fps} FPS")
        temp.replace(output)
    finally:
        if writer is not None:
            writer.release()
        temp.unlink(missing_ok=True)
    report = {"video": str(output), "source_video": str(source.path), "results_dir": str(timeline.results_dir),
              "codec": "mp4v", "frame_count": decoded, "fps": source.fps, "frame_size": list(size),
              "duration_seconds": decoded/source.fps, "highlight_seconds": highlight_seconds,
              "state_intervals": timeline.intervals(source.frame_count),
              "background_only_before_frame": timeline.snapshots[0].state.frame_index,
              "checked_endpoint_fingerprints": checked,
              "model_inference_run": False, "optical_flow_run": False, "alignment_run": False,
              "sensor_results_generated": False, "metrics_recomputed": False,
              "state_policy": "First saved BEFORE, then confirmed AFTER states only; later BEFORE refreshes do not replace the displayed confirmed state",
              "mask_policy": "Saved image coordinates held fixed; no motion compensation or marker transfer",
              "events": [{"sample_id": e.sample_id, "before_frame": e.before_frame, "after_frame": e.after_frame,
                          "sensor_result": e.sensor_result, "origin_status": e.origin_status} for e in timeline.events]}
    write_json(output.with_suffix(".render.json"), report)
    return report
