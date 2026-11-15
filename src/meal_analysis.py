"""Event endpoint analysis. Visible changes are evidence, never an action/safety label."""
from dataclasses import dataclass, field
import cv2
import numpy as np
from .meal_matching import align_states, label_key, match_components, union_masks, warp_components


@dataclass
class MealComparison:
    summary: dict
    changed_region: np.ndarray
    removed_region: np.ndarray
    newly_visible_region: np.ndarray
    origin_before: np.ndarray
    origin_after: np.ndarray
    candidate_regions: dict = field(default_factory=dict)


def clean_regions(mask, min_area):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels]


class MealStateAnalyzer:
    def __init__(self, config, change_config):
        self.config, self.change_config = config, change_config

    def compare(self, before_frame, after_frame, before_state, after_state):
        before, after = before_frame.image, after_frame.image
        shape = before.shape[:2]
        if before.shape != after.shape or any(c.mask.shape != shape for c in before_state.components+after_state.components):
            raise ValueError("Meal-state frame/mask geometry does not agree")
        matrix, alignment = align_states(before, after, before_state.components, after_state.components, self.config)
        h, w = shape
        aligned_image = cv2.warpAffine(before, matrix, (w, h))
        bc = warp_components(before_state.components, matrix, shape)
        ac = after_state.components
        valid = cv2.warpAffine(np.ones(shape, np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST).astype(bool)
        correspondence = match_components(bc, ac, shape, self.config)
        bm, am = union_masks(bc, shape), union_masks(ac, shape)
        margin = self.change_config["margin_pixels"]
        region = cv2.dilate((bm | am).astype(np.uint8), np.ones((2*margin+1, 2*margin+1), np.uint8)).astype(bool) & valid
        blur = self.change_config["blur_kernel"]
        rgb = (cv2.absdiff(cv2.GaussianBlur(aligned_image, (blur, blur), 0),
                          cv2.GaussianBlur(after, (blur, blur), 0)).max(axis=2) > self.change_config["pixel_threshold"]) & region
        removed, new = np.zeros(shape, bool), np.zeros(shape, bool)
        labels = {label_key(c.label) for c in bc+ac}
        before_labels, after_labels = {}, {}
        for label in labels:
            b = union_masks([c for c in bc if label_key(c.label) == label], shape)
            a = union_masks([c for c in ac if label_key(c.label) == label], shape)
            before_labels[label], after_labels[label] = b, a
            removed |= b & ~a
            new |= a & ~b
        # Geometry also exposes within-class instance rearrangement, even if the
        # semantic union stays constant. Duplicate/ambiguous correspondences are
        # recorded but do not invent a geometric assignment.
        geometry = np.zeros(shape, bool)
        geometry_changes = []
        bdict, adict = {c.component_id: c for c in bc}, {c.component_id: c for c in ac}
        for match in correspondence["matches"]:
            b = union_masks([bdict[key] for key in match["before_ids"]], shape)
            a = union_masks([adict[key] for key in match["after_ids"]], shape)
            delta = (b ^ a) & valid
            if match["kind"] != "ambiguous":
                geometry |= delta
            geometry_changes.append({"before_ids": match["before_ids"], "after_ids": match["after_ids"],
                "kind": match["kind"], "symmetric_difference_pixels": int(delta.sum()),
                "relative_area_change": abs(int(b.sum())-int(a.sum()))/max(int(b.sum()), 1),
                "uncertain": match["uncertain"]})
        min_area = self.change_config["min_region_area"]
        removed = clean_regions(removed & region, min_area)
        new = clean_regions(new & region, min_area)
        changed = clean_regions((rgb | removed | new | geometry) & region, min_area)
        score = float(changed.sum()/max(int(region.sum()), 1))
        detected = bool(changed.any() and score >= self.config["change_threshold"])
        changed_components, candidates, regions = [], [], {}
        uncertain_matches = {key for match in correspondence["matches"] if match["uncertain"] or match["kind"] in {"ambiguous", "one_to_many", "many_to_one"}
                             for key in match["before_ids"]}
        for c in bc:
            matched = [match for match in correspondence["matches"] if c.component_id in match["before_ids"]]
            after_ids = sorted({key for match in matched for key in match["after_ids"]})
            a = union_masks([adict[key] for key in after_ids], shape)
            # A competitive/merged group cannot attribute every AFTER pixel to
            # each BEFORE member. Score those members in their own footprint.
            shared_after = any(len(match["before_ids"]) > 1 for match in matched)
            evaluated = (c.mask if shared_after else (c.mask | a)) & valid
            component_changed = changed & evaluated
            fraction = float(component_changed.sum()/max(int(evaluated.sum()), 1))
            removed_here = clean_regions(c.mask & ~after_labels[label_key(c.label)] & valid, min_area)
            substantial = bool(component_changed.sum() >= min_area and fraction >= self.config["component_change_threshold"])
            if not substantial:
                continue
            terms = ["VISUAL CHANGE"]
            if removed_here.any(): terms.append("REMOVED REGION")
            if (a & ~before_labels[label_key(c.label)] & valid).any(): terms.append("NEWLY VISIBLE REGION")
            if np.any((c.mask ^ a) & valid): terms.append("GEOMETRY CHANGED")
            record = {"component_id": c.component_id, "label": c.label, "state": "before",
                "after_component_ids": after_ids, "changed_pixels": int(component_changed.sum()),
                "change_fraction": fraction, "removed_pixels": int(removed_here.sum()),
                "terms": terms, "uncertain": c.uncertain or c.component_id in uncertain_matches}
            changed_components.append(record)
            # Origin must have belonged to a BEFORE component. Newly visible
            # after-only pixels cannot establish where a sample came from.
            origin = removed_here if removed_here.any() else (changed & c.mask & valid)
            if not detected or origin.sum() < min_area:
                continue
            removal_fraction = float(removed_here.sum()/max(c.area, 1))
            support = float(min(1., .65*fraction+.35*removal_fraction))
            candidate = {**record, "support_score": support, "origin_pixels": int(origin.sum()),
                         "region_coordinates": "after; mapped back to before for historical origin",
                         "historical_after_correspondence": "UNCERTAIN" if any(m["kind"] != "one_to_one" for m in matched) else "not_transferred"}
            candidates.append(candidate)
            regions[c.component_id] = origin
        for key in correspondence["unmatched_after"]:
            c = adict[key]
            if (changed & c.mask).sum() >= min_area:
                changed_components.append({"component_id": key, "label": c.label, "state": "after",
                    "terms": ["NEWLY VISIBLE REGION"], "uncertain": True,
                    "note": "No before counterpart; not evidence of a sample origin"})
        reasons = []
        if not before_state.components or not ac:
            reasons.append("Empty endpoint segmentation; missing detections cannot establish food removal")
        if alignment["status"] != "ok": reasons.append("Global alignment failed")
        if any(c.uncertain for c in before_state.components+ac): reasons.append("Segmentation proposals require review")
        if any(c.get("state") == "after" for c in changed_components):
            reasons.append("Unmatched newly visible components require review")
        if any(m["kind"] == "ambiguous" or m["uncertain"] for m in correspondence["matches"]): reasons.append("Component correspondence is uncertain")
        if any(m["kind"] in {"one_to_many", "many_to_one"} for m in correspondence["matches"]): reasons.append("Split/merge: historical region transfer is uncertain")
        selected, origin = None, np.zeros(shape, bool)
        if not detected or not candidates:
            status = "UNKNOWN"
            reasons.append("No meaningful localized before-component origin evidence")
        elif len(candidates) > 1:
            status = "AMBIGUOUS"
            reasons.append("Multiple before components changed substantially")
        else:
            selected = candidates[0]
            origin = regions[selected["component_id"]]
            status = "UNCERTAIN" if reasons or selected["uncertain"] else "INFERRED"
        inverse = cv2.invertAffineTransform(matrix)
        origin_before = cv2.warpAffine(origin.astype(np.uint8), inverse, (w, h), flags=cv2.INTER_NEAREST).astype(bool)
        confidence = selected["support_score"] if selected else 0.
        summary = {"meal_state_before": before_state.meal_state_id, "meal_state_after": after_state.meal_state_id,
            "component_matches": correspondence, "geometry_changes": geometry_changes,
            "alignment": alignment, "change_detected": detected, "change_score": score,
            "changed_pixels": int(changed.sum()), "rgb_changed_pixels": int((rgb & changed).sum()),
            "semantic_changed_pixels": int((removed | new).sum()), "geometry_changed_pixels": int((geometry & valid).sum()),
            "changed_components": changed_components, "sample_origin_candidates": candidates,
            "sample_origin": {"status": status, "component_id": selected["component_id"] if selected else "UNKNOWN",
                "label": selected["label"] if selected else "UNKNOWN", "confidence": confidence,
                "confidence_meaning": "heuristic change support, not a calibrated probability",
                "region_coordinates": "before state native pixels; aligned after reference saved separately"},
            "uncertain": status != "INFERRED", "uncertainty_reasons": reasons,
            "notice": "Endpoint RGB/semantic/geometry evidence only. No action classification, automatic sample detection, or molecular inference."}
        return MealComparison(summary, changed, removed, new, origin_before, origin, regions)
