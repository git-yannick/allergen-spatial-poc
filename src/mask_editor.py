"""Model-independent polygon correction; preserves semantic IDs when editing masks."""
import cv2
import numpy as np
from .models import FoodComponent


class MaskEditor:
    def __init__(self, components):
        numbers = [c.component_id.rsplit("_", 1)[-1] for c in components]
        self.next_id = max([int(n) for n in numbers if n.isdigit()] or [0])+1
        self.vertices = []
        self.mode = None
        self.target_id = None
        self.label = None

    @property
    def active(self):
        return self.mode is not None

    def begin(self, mode, selected_id, label, components):
        if self.active:
            raise ValueError("Finish this polygon with ENTER, or cancel with X.")
        if mode not in {'new','replace','append','subtract'}:
            raise ValueError('Choose a valid mask edit operation.')
        if mode != "new" and selected_id not in {c.component_id for c in components}:
            raise ValueError("Select a component with TAB or click its mask first.")
        self.mode, self.target_id, self.label = mode, selected_id, label
        self.vertices = []

    def cancel(self):
        self.vertices = []
        self.mode = self.target_id = self.label = None

    def commit(self, components, shape, logger, frame_index):
        if len(self.vertices) < 3:
            raise ValueError("A polygon needs at least three vertices.")
        mask = np.zeros(shape, np.uint8)
        cv2.fillPoly(mask, [np.array(self.vertices, np.int32)], 1)
        if not mask.any():
            raise ValueError("Polygon is empty.")
        if self.mode == "new":
            existing_ids = {c.component_id for c in components}
            while f"component_{self.next_id:02d}" in existing_ids:
                self.next_id += 1
            component = FoodComponent(f"component_{self.next_id:02d}", self.label, mask.astype(bool))
            self.next_id += 1
            components.append(component)
        else:
            component = next(c for c in components if c.component_id == self.target_id)
            if self.mode == 'subtract':
                if not (component.mask & mask.astype(bool)).any():
                    raise ValueError('The selected area does not overlap this food mask. Adjust the polygon or cancel.')
                component.mask = component.mask & ~mask.astype(bool)
            else:
                component.mask = (component.mask | mask.astype(bool)) if self.mode == "append" else mask.astype(bool)
            component.confidence, component.uncertain = 1.0, False
            component.provenance, component.reason = "manual_polygon", ""
        component.provenance = "manual_polygon"
        logger.event("mask_corrected", frame_index=frame_index, component_id=component.component_id,
                     operation=self.mode, label=component.label, vertices=self.vertices)
        logger.save_components(components, frame_index, "edited")
        component_id = component.component_id
        self.cancel()
        return component_id

    def reject(self, components, component_id, logger, frame_index):
        if self.active:
            raise ValueError("Finish or cancel the polygon first.")
        component = next((c for c in components if c.component_id == component_id), None)
        if component:
            components.remove(component)
            logger.event("component_rejected", frame_index=frame_index,
                         component_id=component.component_id, label=component.label)
            logger.save_components(components, frame_index, "edited")
