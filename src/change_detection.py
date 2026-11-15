"""Neutral RGB difference baseline. No manipulation, ingredient, or safety inference."""
import cv2
import numpy as np
from .models import ChangeResult


class RGBChangeDetector:
    def __init__(self, config):
        self.config = config

    def _translation(self, before, after, excluded):
        previous = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
        current = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
        if np.array_equal(previous, current):
            return (0.0, 0.0), "identical_frames"
        background = (~excluded).astype(np.uint8)*255
        points = cv2.goodFeaturesToTrack(previous, maxCorners=300, qualityLevel=.01, minDistance=6, mask=background)
        if points is None or len(points) < 8:
            return None, "insufficient_background_features"
        next_points, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None, winSize=(25, 25), maxLevel=3)
        if next_points is None:
            return None, "background_flow_failed"
        back, back_status, _ = cv2.calcOpticalFlowPyrLK(current, previous, next_points, None, winSize=(25, 25), maxLevel=3)
        if back is None:
            return None, "background_flow_failed"
        good = (status.ravel() == 1) & (back_status.ravel() == 1)
        good &= np.linalg.norm(points-back, axis=2).ravel() < 1.5
        deltas = (next_points-points).reshape(-1, 2)[good]
        if len(deltas) < 8:
            return None, "insufficient_background_matches"
        delta = np.median(deltas, axis=0)
        inliers = np.linalg.norm(deltas-delta, axis=1) < 2
        if inliers.mean() < .7:
            return None, "background_motion_inconsistent"
        delta = np.median(deltas[inliers], axis=0)
        if np.linalg.norm(delta) > self.config["max_alignment_pixels"]:
            return None, "background_translation_exceeds_limit"
        return (float(delta[0]), float(delta[1])), "background_translation"

    def compare(self, before, after, before_mask, after_mask):
        if before.shape != after.shape or before.shape[:2] != before_mask.shape or before_mask.shape != after_mask.shape:
            raise ValueError("Frames and masks must have matching dimensions")
        h, w = before.shape[:2]
        margin = self.config["margin_pixels"]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*margin+1, 2*margin+1))
        excluded = cv2.dilate((before_mask | after_mask).astype(np.uint8), kernel).astype(bool)
        delta, alignment = ((0.0, 0.0), "disabled")
        if self.config["align"]:
            delta, alignment = self._translation(before, after, excluded)
        valid = delta is not None
        dx, dy = delta if delta is not None else (0.0, 0.0)
        transform = np.float32([[1, 0, dx], [0, 1, dy]])
        aligned_before = cv2.warpAffine(before, transform, (w, h))
        aligned_mask = cv2.warpAffine(before_mask.astype(np.uint8), transform, (w, h), flags=cv2.INTER_NEAREST).astype(bool)
        valid_pixels = cv2.warpAffine(np.ones((h, w), np.uint8), transform, (w, h), flags=cv2.INTER_NEAREST).astype(bool)
        region = cv2.dilate((aligned_mask | after_mask).astype(np.uint8), kernel).astype(bool) & valid_pixels
        blur = self.config["blur_kernel"]
        a = cv2.GaussianBlur(aligned_before, (blur, blur), 0)
        b = cv2.GaussianBlur(after, (blur, blur), 0)
        difference = cv2.absdiff(a, b).max(axis=2)
        changed = ((difference > self.config["pixel_threshold"]) & region).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(changed, connectivity=8)
        keep = np.zeros(count, bool)
        if count > 1:
            keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= self.config["min_region_area"]
        changed = keep[labels]
        denominator = int(np.count_nonzero(region))
        score = float(changed.sum() / denominator) if denominator else 0.0
        valid = valid and denominator > 0
        note = "VISUAL CHANGE DETECTED" if score >= self.config["threshold"] and changed.any() else "No visual change above threshold"
        if not denominator:
            note = "No component/local region available for comparison"
        elif delta is None:
            note += "; alignment unavailable: raw difference requires review"
        metadata = {"alignment": alignment, "before_to_after_translation": [dx, dy],
                    "changed_pixels": int(changed.sum()), "evaluated_pixels": denominator,
                    "mask_coordinates": "after frame native image pixels",
                    "mask_symmetric_difference_pixels": int(np.count_nonzero(aligned_mask ^ after_mask)),
                    "meaning": "Visible appearance difference only; does not establish exposed food or molecular content"}
        return ChangeResult(bool(score >= self.config["threshold"] and changed.any()), score, changed, valid, note, metadata)
