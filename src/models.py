from dataclasses import asdict, dataclass, field, replace
from typing import Optional

import numpy as np


@dataclass
class Frame:
    image: np.ndarray  # OpenCV BGR, uint8; coordinates always native image pixels
    index: int
    timestamp: float  # source seconds; frame zero is t=0


@dataclass
class FoodComponent:
    component_id: str
    label: str
    mask: np.ndarray  # bool H x W; disconnected regions may share one identity
    confidence: float = 1.0
    uncertain: bool = False
    provenance: str = "manual"
    reason: str = ""
    tracking_status: Optional[str] = None

    def copy(self):
        return replace(self, mask=self.mask.copy())

    @property
    def area(self):
        return int(np.count_nonzero(self.mask))

    @property
    def bbox(self):
        ys, xs = np.nonzero(self.mask)
        return [int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1] if len(xs) else None

    @property
    def centroid(self):
        ys, xs = np.nonzero(self.mask)
        return [float(xs.mean()), float(ys.mean())] if len(xs) else None


@dataclass
class MealState:
    meal_state_id: str
    frame_index: int
    timestamp: float
    rgb_frame_reference: str
    components: list[FoodComponent]
    segmentation: dict = field(default_factory=dict)

    def to_dict(self, mask_references):
        return {"meal_state_id": self.meal_state_id, "frame_index": self.frame_index,
                "timestamp": self.timestamp, "rgb_frame_reference": self.rgb_frame_reference,
                "segmentation": self.segmentation,
                "components": [{"component_id": c.component_id, "label": c.label,
                    "mask_reference": mask_references[c.component_id], "bbox": c.bbox,
                    "centroid": c.centroid, "area": c.area, "confidence": c.confidence,
                    "uncertain": c.uncertain, "provenance": c.provenance, "reason": c.reason}
                    for c in self.components]}

    @classmethod
    def from_dict(cls, data, load_mask):
        components = [FoodComponent(c["component_id"], c["label"], load_mask(c["mask_reference"]).astype(bool),
                      c["confidence"], c["uncertain"], c.get("provenance", "saved_meal_state"), c.get("reason", ""))
                      for c in data["components"]]
        return cls(data["meal_state_id"], data["frame_index"], data["timestamp"],
                   data["rgb_frame_reference"], components, data.get("segmentation", {}))


@dataclass
class ChangeRegion:
    component_id: str
    semantic_label: str
    centroid_x: float
    centroid_y: float
    bounding_box: list[int]
    area_px: int
    relative_area: float
    change_score: float  # Ranking evidence, not a calibrated probability.
    status: str = "DETECTED"
    mask_reference: Optional[str] = None


@dataclass
class SampleEvent:
    sample_id: int
    timestamp: float
    frame_index: int
    x: Optional[int]
    y: Optional[int]
    food_component_id: str
    food_component_label: str
    sensor_result: Optional[str]
    before_frame_reference: Optional[str] = None
    after_frame_reference: Optional[str] = None
    change_detected: Optional[bool] = None
    change_score: Optional[float] = None
    changed_region_mask_reference: Optional[str] = None
    before_mask_reference: Optional[str] = None
    after_mask_reference: Optional[str] = None
    after_frame_index: Optional[int] = None
    after_timestamp: Optional[float] = None
    status: str = "pending"
    association_status: str = "unknown"
    association_candidates: list[str] = field(default_factory=list)
    tracking_uncertain: bool = False
    comparison_valid: Optional[bool] = None
    comparison_note: str = ""
    comparison_metadata: dict = field(default_factory=dict)
    meal_state_before: Optional[str] = None
    meal_state_after: Optional[str] = None
    sample_origin_region_reference: Optional[str] = None
    sample_origin_region_after_reference: Optional[str] = None
    origin_confidence: Optional[float] = None
    ambiguity_state: str = "UNKNOWN"
    origin_candidates: list[dict] = field(default_factory=list)
    origin_method: str = "legacy_position"
    timestamp_start: Optional[float] = None
    timestamp_complete: Optional[float] = None
    detection_status: Optional[str] = None
    researcher_confirmed: bool = False
    researcher_corrected: bool = False
    review_decision: Optional[str] = None
    change_region: Optional[ChangeRegion] = None
    normalized_frame_xy: Optional[list[float]] = None
    component_relative_xy: Optional[list[float]] = None
    component_reference_bbox: Optional[list[int]] = None
    coordinate_frame: str = "before_source"

    def to_dict(self):
        """Keep legacy field names; expose explicit event/coordinate aliases."""
        final_component={'id':self.food_component_id,'label':self.food_component_label}
        final_position=[self.x,self.y] if self.x is not None and self.y is not None else None
        review=self.comparison_metadata.get('researcher_review',{})
        sensor=self.comparison_metadata.get('simulated_sensor',{})
        return {**asdict(self), "component_id": self.food_component_id,
                "semantic_label": self.food_component_label, "sample_x": self.x, "sample_y": self.y,
                'semantic_component':self.food_component_label,
                'automatic_component':review.get('automatic_component',final_component),
                'final_component':final_component,
                'automatic_position':review.get('automatic_position',final_position),
                'automatic_position_evidence':review.get('automatic_position_evidence','after'),
                'final_position':final_position,
                'assignment_source':review.get('assignment_source','location_corrected' if self.researcher_corrected else 'automatic_confirmed' if self.researcher_confirmed else 'automatic_unreviewed'),
                'researcher_intervention':review.get('researcher_intervention',self.researcher_corrected),
                'assignment_evidence':self.comparison_metadata.get('assignment_evidence','after'),
                'review_required':review.get('review_required',False),
                'assignment_status':review.get('assignment_status'),
                'identity_resolution':review.get('identity_resolution'),
                'ground_truth_component':sensor.get('ground_truth_component'),
                'ground_truth_region_id':sensor.get('ground_truth_region_id'),
                'sample_inside_contaminated_region':sensor.get('sample_inside_contaminated_region'),
                'true_sensor_state':sensor.get('expected_sensor_result'),
                'final_sensor_result':self.sensor_result,
                'ground_truth_status':sensor.get('ground_truth_status'),
                'subregion_id':sensor.get('final_subregion_id'),
                'ground_truth_subregion_id':sensor.get('ground_truth_subregion_id'),
                'ground_truth_tracking_status':sensor.get('ground_truth_tracking_status'),
                'automatic_subregion_id':review.get('automatic_subregion_id',sensor.get('final_subregion_id')),
                'final_subregion_id':sensor.get('final_subregion_id'),
                'subregion_source':'researcher_override' if self.comparison_metadata.get('subregion_override') else 'from_position',
                'component_source':review.get('component_source','researcher_override' if self.researcher_corrected else 'automatic'),
                'position_source':review.get('position_source','researcher_override' if self.researcher_corrected else 'automatic')}


@dataclass
class ChangeResult:
    detected: bool
    score: float
    mask: np.ndarray
    valid: bool = True
    note: str = ""
    metadata: dict = field(default_factory=dict)
