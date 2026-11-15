import cv2
import numpy as np
from .models import SampleEvent, Frame


class MousePositionProvider:
    def __init__(self):
        self._position = None

    def set_position(self, x, y):
        self._position = (int(x), int(y))

    def position(self):
        return self._position

    def clear(self):
        self._position = None


class KeyboardSampleTrigger:
    def action(self, key):
        return {32: "sample", 13: "confirm", 10: "confirm"}.get(key)


def component_at(components, x, y):
    """No nearest-neighbor inference. Overlapping labels remain ambiguous."""
    hits = [c for c in components if 0 <= y < c.mask.shape[0] and
            0 <= x < c.mask.shape[1] and c.mask[y, x]]
    return (hits[0] if len(hits) == 1 else None), hits


class SampleController:
    def __init__(self, position_provider, sensor, logger, change_detector=None, unknown_radius=40):
        self.position_provider = position_provider
        self.sensor = sensor
        self.logger = logger
        self.samples = []
        self.pending = None
        self.change_detector = change_detector
        self.unknown_radius = unknown_radius
        self.before = None
        self.before_mask = None
        self.last_change = None

    def start(self, frame, components):
        if self.pending is not None:
            raise ValueError("A sample is pending. Advance to a clean frame, then press ENTER.")
        position = self.position_provider.position()
        if position is None:
            raise ValueError("Click a sample position first.")
        x, y = position
        height, width = frame.image.shape[:2]
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("Sample position is outside the video.")
        component, hits = component_at(components, x, y)
        label = component.label if component else "UNKNOWN"
        sample = SampleEvent(
            sample_id=len(self.samples)+1, timestamp=frame.timestamp, frame_index=frame.index,
            x=x, y=y, food_component_id=component.component_id if component else "UNKNOWN",
            food_component_label=label, sensor_result=self.sensor.result(label),
            association_status=("uncertain" if component.uncertain else "matched") if component else
                               ("ambiguous" if hits else "unknown"),
            association_candidates=[c.component_id for c in hits],
            tracking_uncertain=bool(component and component.uncertain),
        )
        sample.before_frame_reference = self.logger.save_image(f"frames/sample_{sample.sample_id:03d}_before.png", frame.image)
        self.before = Frame(frame.image.copy(), frame.index, frame.timestamp)
        self.before_mask = component.mask.copy() if component else np.zeros((height, width), np.uint8)
        if component is None:
            cv2.circle(self.before_mask, (x, y), self.unknown_radius, 1, -1)
            self.before_mask = self.before_mask.astype(bool)
        sample.before_mask_reference = self.logger.save_mask(f"masks/sample_{sample.sample_id:03d}_before.png", self.before_mask)
        self.samples.append(sample)
        self.pending = sample
        self.logger.update_samples(self.samples)
        self.logger.event("sample_started", sample_id=sample.sample_id, frame_index=frame.index,
                          association=sample.association_status)
        return sample

    def confirm(self, frame, components):
        if self.pending is None:
            raise ValueError("No pending sample. SPACE captures the before state.")
        if frame.index <= self.pending.frame_index:
            raise ValueError("Advance at least one frame after SPACE before confirming the clean after state.")
        if self.change_detector is None:
            raise RuntimeError("Change detector has not been configured")
        sample = self.pending
        component = next((c for c in components if c.component_id == sample.food_component_id), None)
        after_mask = component.mask.copy() if component else self.before_mask.copy()
        result = self.change_detector.compare(self.before.image, frame.image, self.before_mask, after_mask)
        sample.after_frame_reference = self.logger.save_image(f"frames/sample_{sample.sample_id:03d}_after.png", frame.image)
        sample.after_mask_reference = self.logger.save_mask(f"masks/sample_{sample.sample_id:03d}_after.png", after_mask)
        sample.changed_region_mask_reference = self.logger.save_mask(f"change_masks/sample_{sample.sample_id:03d}.png", result.mask)
        sample.after_frame_index, sample.after_timestamp = frame.index, frame.timestamp
        sample.change_detected, sample.change_score = result.detected, result.score
        sample.tracking_uncertain |= bool(component and component.uncertain)
        sample.comparison_valid = result.valid and not sample.tracking_uncertain
        sample.comparison_note = result.note
        if sample.tracking_uncertain:
            sample.comparison_note += "; component tracking uncertain"
        if component is None and sample.food_component_id != "UNKNOWN":
            sample.comparison_valid = False
            sample.comparison_note += "; sampled component missing in after state"
        sample.comparison_metadata = {**result.metadata, "operator_confirmed_after": True,
                                      "region_type": "local_circle" if sample.food_component_id == "UNKNOWN" else "sampled_component"}
        sample.status = "completed"
        self.last_change = result
        self.pending = None
        self.logger.update_samples(self.samples)
        self.logger.event("sample_completed", sample_id=sample.sample_id, frame_index=frame.index,
                          change_score=result.score, comparison_valid=sample.comparison_valid)
        self.before = self.before_mask = None
        return sample

    def abort_pending(self, reason):
        if self.pending:
            self.pending.status = "aborted"
            self.pending.comparison_note = reason
            self.logger.event("sample_aborted", sample_id=self.pending.sample_id, reason=reason)
            self.pending = None
            self.logger.update_samples(self.samples)
