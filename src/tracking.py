"""CPU baseline: component-local Lucas-Kanade flow + robust affine mask propagation."""
import json
from pathlib import Path
import cv2
import numpy as np
from .models import FoodComponent


class OpticalFlowFoodTracker:
    def __init__(self, config):
        self.config = config
        self.components = []
        self.frame = None

    def initialize(self, frame, components):
        self.frame = frame
        self.components = [component.copy() for component in components]

    def update(self, frame):
        if self.frame is None or frame.index != self.frame.index + 1:
            raise ValueError("Tracking requires sequential frames; use TrackingTimeline for seeks")
        previous = cv2.cvtColor(self.frame.image, cv2.COLOR_BGR2GRAY)
        current = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        updated = []
        for component in self.components:
            item = component.copy()
            if np.array_equal(previous, current):
                updated.append(item)
                continue
            mask = cv2.erode(component.mask.astype(np.uint8), np.ones((3, 3), np.uint8)) * 255
            points = cv2.goodFeaturesToTrack(previous, maxCorners=150, qualityLevel=.01,
                                           minDistance=4, mask=mask, blockSize=5)
            confidence, reason, transform = 0.0, "Insufficient texture/flow points", None
            if points is not None and len(points) >= self.config["min_points"]:
                next_points, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None,
                                                                winSize=(25, 25), maxLevel=3)
                if next_points is not None:
                    back_points, back_status, _ = cv2.calcOpticalFlowPyrLK(current, previous, next_points, None,
                                                                         winSize=(25, 25), maxLevel=3)
                    if back_points is not None:
                        good = (status.ravel() == 1) & (back_status.ravel() == 1)
                        good &= np.linalg.norm(back_points-points, axis=2).ravel() < 1.5
                        source, target = points[good], next_points[good]
                        if len(source) >= self.config["min_points"]:
                            cv2.setRNGSeed(7)
                            transform, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC,
                                                                          ransacReprojThreshold=2)
                            if transform is not None:
                                scale = float(np.linalg.norm(transform[:, 0]))
                                motion = float(np.linalg.norm(np.median(target-source, axis=0)))
                                if .85 <= scale <= 1.18 and motion <= self.config["max_motion_pixels"]:
                                    h, w = current.shape
                                    propagated = cv2.warpAffine(component.mask.astype(np.uint8), transform, (w, h), flags=cv2.INTER_NEAREST).astype(bool)
                                    warped = cv2.warpAffine(previous, transform, (w, h))
                                    if propagated.any():
                                        residual = float(np.abs(warped.astype(float)-current.astype(float))[propagated].mean())
                                        confidence = float(inliers.mean() * (len(source)/len(points)) * np.exp(-residual/40))
                                        item.mask = propagated
                                        reason = "Flow/appearance confidence below threshold"
                                else:
                                    reason = "Implausible component motion/scale"
            item.confidence = confidence
            item.uncertain = component.uncertain or confidence < self.config["confidence_threshold"]
            item.reason = component.reason if component.uncertain else (reason if item.uncertain else "")
            updated.append(item)
        self.components = updated
        self.frame = frame
        return [component.copy() for component in updated]


class TrackingTimeline:
    """Disk snapshots make backward stepping deterministic without unbounded mask RAM."""
    def __init__(self, source, tracker, logger):
        self.source = source
        self.tracker = tracker
        self.logger = logger
        self.cache = logger.path / "tracking_cache"
        self.indices = set()

    def _path(self, index):
        return self.cache / f"f{index:08d}.npz"

    def _save(self, index, components):
        arrays, metadata = {}, []
        for i, component in enumerate(components):
            arrays[f"mask_{i}"] = np.packbits(component.mask.reshape(-1))
            metadata.append({"component_id": component.component_id, "label": component.label,
                             "shape": component.mask.shape, "confidence": component.confidence,
                             "uncertain": component.uncertain, "provenance": component.provenance,
                             "reason": component.reason})
        arrays["metadata"] = np.array(json.dumps(metadata))
        np.savez_compressed(self._path(index), **arrays)
        self.indices.add(index)

    def _load(self, index):
        with np.load(self._path(index), allow_pickle=False) as data:
            result = []
            for i, meta in enumerate(json.loads(str(data["metadata"]))):
                shape = meta.pop("shape")
                mask = np.unpackbits(data[f"mask_{i}"])[:int(np.prod(shape))].reshape(shape).astype(bool)
                result.append(FoodComponent(mask=mask, **meta))
        return result

    def initialize(self, frame, components):
        # Editing a checkpoint invalidates predictions from that frame onward.
        for index in sorted(self.indices):
            if index >= frame.index:
                self._path(index).unlink(missing_ok=True)
                self.indices.remove(index)
        self.tracker.initialize(frame, components)
        self._save(frame.index, components)

    def seek(self, index):
        if index < 0 or (self.source.frame_count is not None and index >= self.source.frame_count):
            raise IndexError(index)
        if index in self.indices:
            frame, components = self.source.read(index), self._load(index)
            self.tracker.initialize(frame, components)
            return frame, components
        candidates = [i for i in self.indices if i < index]
        if not candidates:
            raise ValueError("No accepted tracking checkpoint before this frame")
        start = max(candidates)
        components = self._load(start)
        self.tracker.initialize(self.source.read(start), components)
        for next_index in range(start+1, index+1):
            frame = self.source.read(next_index)
            previous = {c.component_id: c.uncertain for c in components}
            components = self.tracker.update(frame)
            for component in components:
                if component.uncertain and not previous.get(component.component_id, False):
                    self.logger.event("tracking_uncertain", frame_index=next_index,
                                      component_id=component.component_id, confidence=component.confidence,
                                      reason=component.reason)
            self._save(next_index, components)
        return frame, components
