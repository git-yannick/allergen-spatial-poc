"""Small, file-based event exports shared by the headless validator."""
import json
from copy import deepcopy
from pathlib import Path
import cv2
import numpy as np


def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")


def segmentation_overlay(frame, components):
    image = frame.image.copy()
    for index, c in enumerate(components):
        color = tuple(int(v) for v in [(67+index*73)%180+60, (93+index*37)%180+60, (137+index*53)%180+60])
        image[c.mask] = (image[c.mask]*.7+np.array(color)*.3).astype(np.uint8)
        contours, _ = cv2.findContours(c.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, color, 1)
        if c.centroid:
            x, y = [int(v) for v in c.centroid]
            text = f"{c.component_id} {c.label}"+(" ?" if c.uncertain else "")
            cv2.putText(image, text, (max(2, min(x-35, image.shape[1]-220)), y), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 3)
            cv2.putText(image, text, (max(2, min(x-35, image.shape[1]-220)), y), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
    return image


def export_event(directory, before, after, before_state, after_state, comparison, sample=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    bimage, aimage = segmentation_overlay(before, before_state.components), segmentation_overlay(after, after_state.components)
    for name, image in [("before.jpg", before.image), ("after.jpg", after.image),
                        ("before_segmentation.png", bimage), ("after_segmentation.png", aimage)]:
        save_image(directory/name, image)
    matched = np.concatenate((bimage, aimage), axis=1)
    width = before.image.shape[1]
    bc, ac = {c.component_id: c for c in before_state.components}, {c.component_id: c for c in after_state.components}
    for match in comparison.summary["component_matches"]["matches"]:
        if match["kind"] == "ambiguous":
            continue  # Do not draw competitive candidates as confirmed links.
        color = (0, 180, 255) if match["uncertain"] else (70, 230, 100)
        for b in match["before_ids"]:
            for a in match["after_ids"]:
                if bc[b].centroid and ac[a].centroid:
                    cv2.line(matched, tuple(int(x) for x in bc[b].centroid),
                             (int(ac[a].centroid[0])+width, int(ac[a].centroid[1])), color, 1)
    band = np.full((55, matched.shape[1], 3), 24, np.uint8)
    cv2.putText(band, "BEFORE | AFTER: green=geometric match, amber=uncertain; ambiguous links omitted", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, .4, (230, 230, 230), 1)
    kinds = ", ".join(m["kind"] for m in comparison.summary["component_matches"]["matches"])
    cv2.putText(band, kinds[:145], (5, 43), cv2.FONT_HERSHEY_SIMPLEX, .4, (230, 230, 230), 1)
    save_image(directory/"matched_components.png", np.concatenate((band, matched), axis=0))
    for name, mask in [("changed_region", comparison.changed_region), ("removed_region", comparison.removed_region),
                       ("newly_visible_region", comparison.newly_visible_region), ("origin_before", comparison.origin_before),
                       ("origin_aligned_after", comparison.origin_after)]:
        save_image(directory/f"{name}.png", mask.astype(np.uint8)*255)
    overlay = after.image.copy()
    overlay[comparison.changed_region] = (overlay[comparison.changed_region]*.35+np.array([170, 60, 240])*.65).astype(np.uint8)
    save_image(directory/"change_overlay.png", overlay)
    def state_record(state, prefix):
        references = {}
        for c in state.components:
            references[c.component_id] = f"{prefix}_masks/{c.component_id}.png"
            save_image(directory/references[c.component_id], c.mask.astype(np.uint8)*255)
        return {**state.to_dict(references), "rgb_frame_reference": prefix+".jpg"}
    bs, ass = state_record(before_state, "before"), state_record(after_state, "after")
    summary = {**deepcopy(comparison.summary), "before_state": bs, "after_state": ass,
               "before_components": bs["components"], "after_components": ass["components"],
               "artifacts": {"changed_region": "changed_region.png", "origin_before": "origin_before.png",
                             "origin_aligned_after": "origin_aligned_after.png"}}
    inverse = cv2.invertAffineTransform(np.asarray(summary["alignment"]["matrix"], np.float32))
    h, w = before.image.shape[:2]
    for candidate in summary["sample_origin_candidates"]:
        key = candidate["component_id"]
        region = comparison.candidate_regions[key]
        candidate["region_after_reference"] = f"origin_candidates/{key}_after.png"
        candidate["region_before_reference"] = f"origin_candidates/{key}_before.png"
        save_image(directory/candidate["region_after_reference"], region.astype(np.uint8)*255)
        historical = cv2.warpAffine(region.astype(np.uint8), inverse, (w, h), flags=cv2.INTER_NEAREST)
        save_image(directory/candidate["region_before_reference"], historical*255)
    from dataclasses import asdict
    if sample is not None:
        summary["sample_event"] = asdict(sample)
        summary["sample_event_reference_base"] = "TrialLogger trial directory, recorded in the parent run summary"
    (directory/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return summary
