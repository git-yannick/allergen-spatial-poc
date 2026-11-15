"""Explicit sample lifecycle using immutable, freshly segmented meal endpoints."""
import cv2
import numpy as np
from .meal_analysis import MealStateAnalyzer
from .models import ChangeResult, Frame, MealState, SampleEvent
from .sampling import SampleController, component_at


class MealStateSampleController(SampleController):
    def __init__(self, position_provider, sensor, logger, segment_frame, config):
        super().__init__(position_provider, sensor, logger)
        self.segment_frame = segment_frame
        self.analyzer = MealStateAnalyzer(config["meal_states"], config["change_detection"])
        self.current_state = None
        self.current_frame = None
        self.states = {}
        self.last_comparison = None
        self.before_state = None

    def capture_state(self, frame, components=None, segmentation=None):
        if components is None:
            try:
                prediction = self.segment_frame(frame)
                components, segmentation = prediction if isinstance(prediction, tuple) else (prediction, {"source": "fresh_segmentation"})
            except Exception as exc:
                self.logger.event("meal_segmentation_failed", frame_index=frame.index, error=str(exc))
                raise ValueError(f"Fresh segmentation failed; event remains pending for retry: {exc}") from exc
        components = [c.copy() for c in components]
        if len({c.component_id for c in components}) != len(components):
            raise ValueError("Meal-state component IDs must be unique within a state")
        if any(c.mask.shape != frame.image.shape[:2] for c in components):
            raise ValueError("Fresh segmentation masks do not match the selected frame")
        state = MealState(f"meal_state_{len(self.states):03d}", frame.index, frame.timestamp, "", components,
                          segmentation or {"source": "explicitly_reviewed_segmentation"})
        self.logger.save_meal_state(state, frame)
        self.states[state.meal_state_id] = state
        self.current_state = state
        self.current_frame = Frame(frame.image.copy(), frame.index, frame.timestamp)
        return state

    def start(self, frame, components=None):
        if self.pending:
            raise ValueError("A sample is pending. Advance to a clean frame, then press ENTER.")
        if (self.current_state is None or self.current_state.frame_index != frame.index or
                not np.array_equal(self.current_frame.image, frame.image)):
            self.capture_state(frame)  # Never trust propagated playback masks as a new BEFORE.
        self.before_state = self.current_state
        self.before = Frame(frame.image.copy(), frame.index, frame.timestamp)
        position = self.position_provider.position()
        x, y = position if position is not None else (None, None)
        if x is not None and not (0 <= x < frame.image.shape[1] and 0 <= y < frame.image.shape[0]):
            x = y = None
        sample = SampleEvent(len(self.samples)+1, frame.timestamp, frame.index, x, y,
                             "UNKNOWN", "UNKNOWN", "PENDING", origin_method="meal_state_change",
                             meal_state_before=self.before_state.meal_state_id,
                             before_frame_reference=self.before_state.rgb_frame_reference)
        self.samples.append(sample)
        self.pending = sample
        self.logger.update_samples(self.samples)
        self.logger.event("sample_started", sample_id=sample.sample_id, frame_index=frame.index,
                          meal_state_before=sample.meal_state_before, origin="pending_endpoint_analysis")
        return sample

    def confirm(self, frame, components=None):
        if not self.pending:
            raise ValueError("No pending sample. SPACE preserves the before state.")
        if frame.index <= self.pending.frame_index:
            raise ValueError("Advance at least one frame after SPACE before confirming the clean after state.")
        # ALWAYS request endpoint inference, including after manual playback-mask
        # edits. The supplied playback components are deliberately not used.
        after = self.capture_state(frame)
        result = self.analyzer.compare(self.before, frame, self.before_state, after)
        sample = self.pending
        summary, origin = result.summary, result.summary["sample_origin"]
        sample.meal_state_after = after.meal_state_id
        sample.after_frame_reference = after.rgb_frame_reference
        sample.after_frame_index, sample.after_timestamp = frame.index, frame.timestamp
        sample.food_component_id, sample.food_component_label = origin["component_id"], origin["label"]
        sample.origin_confidence, sample.ambiguity_state = origin["confidence"], origin["status"]
        sample.association_status = origin["status"].lower()
        sample.origin_candidates = summary["sample_origin_candidates"]
        sample.association_candidates = [c["component_id"] for c in sample.origin_candidates]
        sample.change_detected, sample.change_score = summary["change_detected"], summary["change_score"]
        sample.comparison_valid = summary["alignment"]["status"] == "ok" and not summary["uncertain"]
        sample.comparison_note = "; ".join(summary["uncertainty_reasons"]) or "VISUAL CHANGE; plausible origin from endpoint evidence"
        sample.comparison_metadata = {**summary, "operator_confirmed_after": True,
                                      "mouse_position_role": "optional historical validation/fallback only"}
        key = f"sample_{sample.sample_id:03d}"
        sample.changed_region_mask_reference = self.logger.save_mask(f"change_masks/{key}.png", result.changed_region)
        sample.sample_origin_region_reference = self.logger.save_mask(f"masks/{key}_origin_before.png", result.origin_before)
        sample.sample_origin_region_after_reference = self.logger.save_mask(f"masks/{key}_origin_aligned_after.png", result.origin_after)
        # Legacy mask-reference columns remain meaningful: these are historical
        # origin masks, not an old component shape propagated into AFTER.
        sample.before_mask_reference = sample.sample_origin_region_reference
        sample.after_mask_reference = sample.sample_origin_region_after_reference
        for candidate in sample.origin_candidates:
            region_after = result.candidate_regions[candidate["component_id"]]
            candidate["region_after_reference"] = self.logger.save_mask(
                f"masks/{key}_candidate_{candidate['component_id']}.png", region_after)
            inverse = cv2.invertAffineTransform(np.asarray(summary["alignment"]["matrix"], np.float32))
            h, w = frame.image.shape[:2]
            candidate["region_before_reference"] = self.logger.save_mask(
                f"masks/{key}_candidate_{candidate['component_id']}_before.png",
                cv2.warpAffine(region_after.astype(np.uint8), inverse, (w, h), flags=cv2.INTER_NEAREST).astype(bool))
        # One sensor draw only, after confirmation and visual origin inference.
        # Ambiguous/uncertain candidates do not select a label-specific sequence.
        sensor_label = sample.food_component_label if sample.ambiguity_state == "INFERRED" else "UNKNOWN"
        sample.sensor_result = self.sensor.result(sensor_label)
        sample.status = "completed"
        self.pending = None
        self.last_comparison = result
        self.last_change = ChangeResult(summary["change_detected"], summary["change_score"], result.changed_region,
                                        sample.comparison_valid, sample.comparison_note, summary)
        self.logger.update_samples(self.samples)
        self.logger.event("sample_completed", sample_id=sample.sample_id, frame_index=frame.index,
                          meal_state_before=sample.meal_state_before, meal_state_after=sample.meal_state_after,
                          origin_status=sample.ambiguity_state, change_score=sample.change_score,
                          sensor_notice="Simulated result, drawn once at explicit confirmation")
        self.before = None
        return sample

    def manual_fallback(self):
        """Explicit use of the optional click saved in the BEFORE coordinate system."""
        if self.pending or not self.samples or self.samples[-1].status != "completed":
            raise ValueError("Complete an event before applying a manual fallback")
        sample = self.samples[-1]
        if sample.ambiguity_state == "INFERRED":
            raise ValueError("The last event already has an inferred origin")
        if sample.x is None:
            raise ValueError("No historical BEFORE click was saved for this event; review its saved meal state manually")
        state = self.states[sample.meal_state_before]
        component, hits = component_at(state.components, sample.x, sample.y)
        if component is None:
            raise ValueError("Historical BEFORE click has ambiguous/unknown component membership")
        sample.food_component_id, sample.food_component_label = component.component_id, component.label
        sample.origin_method, sample.ambiguity_state, sample.association_status = "manual_before_click", "MANUAL", "manual"
        sample.origin_confidence = None
        region = np.zeros(component.mask.shape, np.uint8)
        cv2.circle(region, (sample.x, sample.y), 8, 1, -1)
        region = region.astype(bool) & component.mask
        sample.sample_origin_region_reference = self.logger.save_mask(f"masks/sample_{sample.sample_id:03d}_manual_before.png", region)
        # Preserve the automatic result and sensor draw. Never copy a manual old
        # pixel onto any current/split piece or invent an AFTER correspondence.
        sample.comparison_metadata["manual_fallback"] = {"source": "historical_before_click", "component_id": component.component_id,
                                                        "does_not_resolve_after_correspondence": True}
        self.logger.event("manual_origin_fallback", sample_id=sample.sample_id, component_id=component.component_id,
                          meal_state_before=sample.meal_state_before)
        self.logger.update_samples(self.samples)
        return sample
