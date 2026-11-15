"""First-frame mask deduplication and explicit review; never relabel during tracking."""
from pathlib import Path
import cv2
import numpy as np
from .benchmarking.common import read_json, write_json
from .benchmarking.visualization import save_predictions
from .benchmarking.metrics import semantic_union
from .models import FoodComponent


def mask_quality(component):
    mask = component.mask.astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    area = component.area
    largest = int(stats[1:, cv2.CC_STAT_AREA].max()) if len(stats) > 1 else 0
    bbox = component.bbox
    compactness = area/max((bbox[2]-bbox[0])*(bbox[3]-bbox[1]), 1) if bbox else 0.
    coherence = largest/max(area, 1)
    size_penalty = min(1., .45/max(area/mask.size, 1e-6))
    score = np.sqrt(area)*(.60*coherence+.25*compactness+.15*component.confidence)*size_penalty
    return {"score": float(score), "largest_region_fraction": coherence, "bbox_fill": compactness, "area": area}


def filter_proposals(components, aliases=None):
    aliases = aliases or {}
    candidates = [c.copy() for c in components if c.area]
    for c in candidates: c.label = aliases.get(c.label, c.label)
    quality = {c.component_id: mask_quality(c) for c in candidates}
    ranked = sorted(candidates, key=lambda c: (-quality[c.component_id]["score"], c.component_id))
    retained, alternatives, removed = [], [], []
    for candidate in ranked:
        duplicate = None
        for other in retained:
            if candidate.label.casefold().strip() != other.label.casefold().strip(): continue
            intersection = int(np.count_nonzero(candidate.mask & other.mask))
            iou = intersection/max(candidate.area+other.area-intersection, 1)
            containment = intersection/max(min(candidate.area, other.area), 1)
            if iou >= .80 or containment >= .85:
                duplicate = {"component_id": candidate.component_id, "retained_id": other.component_id,
                             "mask_iou": iou, "containment": containment, "reason": "Near-duplicate/contained same-label mask"}
                break
        if duplicate:
            alternatives.append(candidate); removed.append(duplicate)
        else:
            retained.append(candidate)
    retained.sort(key=lambda c: next(i for i, old in enumerate(components) if old.component_id == c.component_id))
    conflicts = []
    for i, c in enumerate(retained):
        for other in retained[i+1:]:
            fraction = np.count_nonzero(c.mask & other.mask)/max(min(c.area, other.area), 1)
            if fraction > .25:
                conflicts.append({"ids": [c.component_id, other.component_id], "overlap_fraction": float(fraction),
                                  "reason": "Competing masks/labels; explicit review required"})
                c.uncertain = other.uncertain = True
    report = {"input_count": len(components), "retained_count": len(retained),
              "retained_ids": [c.component_id for c in retained], "alternatives": removed,
              "quality": quality, "conflicts": conflicts,
              "policy": "Same-label mask geometry/coherence and area contribute; detector confidence is not the sole rank. Cross-label conflicts remain for review."}
    return retained, alternatives, report


def load_proposals(directory):
    directory = Path(directory)
    result = []
    for item in read_json(directory/"index.json")["instances"]:
        mask = cv2.imread(str(directory/item["mask"]), cv2.IMREAD_GRAYSCALE)
        if mask is None: raise ValueError(f"Missing initial proposal mask {directory/item['mask']}")
        result.append(FoodComponent(item["component_id"], item["label"], mask > 0, item.get("confidence", 1.),
                                    item.get("uncertain", True), item.get("provenance", "saved_initial_proposal")))
    return result


def stable_initial_ids(components, config):
    aliases = config["tracking"]["label_aliases"]
    labels = config["food_labels"]
    copied = [c.copy() for c in components]
    for c in copied:
        c.label = aliases.get(c.label, c.label)
        if c.label not in labels: raise ValueError(f"Review label {c.label!r} is absent from configured food labels")
    for i, c in enumerate(copied):
        for other in copied[i+1:]:
            if np.count_nonzero(c.mask & other.mask)/max(min(c.area, other.area), 1) > .35:
                raise ValueError(f"Resolve overlapping alternatives {c.component_id}/{other.component_id} before accepting initialization")
    copied.sort(key=lambda c: labels.index(c.label))
    mapping = []
    for i, c in enumerate(copied, 1):
        old = c.component_id
        c.component_id = f"component_{i:02d}"
        c.uncertain, c.reason = False, ""
        mapping.append({"source_id": old, "component_id": c.component_id, "label": c.label})
    return copied, mapping


def export_proposal_review(source, directory, output, config):
    from .benchmarking.tracking_rendering import annotate_tracking_frame
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    frame = source.read(0)
    proposals = load_proposals(directory)
    reference = Path(directory).parent/"initial_frame.png"
    if reference.exists():
        rgb = cv2.imread(str(reference))
        if rgb is None or not np.array_equal(rgb, frame.image): raise ValueError("Proposal RGB differs from source frame zero")
    if any(c.mask.shape != frame.image.shape[:2] for c in proposals): raise ValueError("Proposal geometry differs from the current video")
    selected, alternatives, report = filter_proposals(proposals, config["tracking"]["label_aliases"])
    save_predictions(output/"filtered_proposals", selected, semantic_union(selected, frame.image.shape[:2]))
    save_predictions(output/"raw_proposals", proposals, semantic_union(proposals, frame.image.shape[:2]))
    cv2.imwrite(str(output/"initial_frame.png"), frame.image)
    image = annotate_tracking_frame(frame.image, selected, {c.component_id: c.label for c in selected}, {}, 0,
                                   source.frame_count, source.fps, "INITIALIZATION REVIEW", show_iou=False)
    cv2.imwrite(str(output/"filtered_review.jpg"), image)
    write_json(output/"proposal_selection.json", report)
    write_json(output/"review.json", {"accepted": False, "source": str(Path(directory).resolve()),
               "decisions": [{"source_id": c.component_id, "keep": True, "label": c.label} for c in selected],
               "note": "Pending researcher review. Change keep/label, or use --review UI with D, L/Y, C/B. Alternatives remain in raw_proposals."})
    return report
