"""Conservative semantic/geometric correspondence; IDs are scoped to each state."""
import cv2
import numpy as np


def union_masks(components, shape):
    result = np.zeros(shape, bool)
    for component in components:
        result |= component.mask
    return result


def align_states(before, after, before_components, after_components, config):
    """ECC estimates BEFORE -> AFTER. Failure returns identity plus an explicit flag."""
    if before.shape != after.shape:
        raise ValueError("Meal-state images must have identical geometry")
    identity = np.eye(2, 3, dtype=np.float32)
    record = {"method": "OpenCV ECC Euclidean", "coordinates": "before_to_after",
              "status": "ok", "matrix": identity.tolist(), "correlation": None, "reason": ""}
    if not config["align"] or np.array_equal(before, after):
        record["reason"] = "disabled" if not config["align"] else "identical_images"
        return identity, record
    h, w = before.shape[:2]
    scale = min(1., 512/max(h, w))
    size = (max(8, round(w*scale)), max(8, round(h*scale)))
    excluded = union_masks(before_components+after_components, (h, w)).astype(np.uint8)
    excluded = cv2.dilate(excluded, np.ones((11, 11), np.uint8))
    background = cv2.resize(1-excluded, size, interpolation=cv2.INTER_NEAREST)
    # Black decoder/warp borders otherwise bias ECC toward the edge rather than
    # the textured scene, especially for small validation fixtures.
    border = max(3, min(12, min(size)//10))
    background[:border] = 0; background[-border:] = 0
    background[:, :border] = 0; background[:, -border:] = 0
    a = cv2.resize(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY), size).astype(np.float32)/255
    b = cv2.resize(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY), size).astype(np.float32)/255
    try:
        if background.sum() < max(64, .05*background.size):
            raise ValueError("Insufficient background for global registration")
        if min(float(a[background > 0].std()), float(b[background > 0].std())) < .01:
            raise ValueError("Insufficient background texture for registration")
        correlation, matrix = cv2.findTransformECC(a, b, identity.copy(), cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), background*255, 5)
        matrix[:, 2] /= scale
        rotation = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
        if (not np.isfinite(matrix).all() or correlation < config["min_ecc"] or
            np.linalg.norm(matrix[:, 2]) > config["max_alignment_pixels"] or
            abs(rotation) > config["max_rotation_degrees"]):
            raise ValueError("ECC correlation or motion outside configured limits")
        record.update(matrix=matrix.tolist(), correlation=float(correlation), rotation_degrees=rotation)
        return matrix, record
    except (cv2.error, ValueError) as exc:
        record.update(status="failed", reason=str(exc), fallback="identity; raw differences require review")
        return identity, record


def warp_components(components, matrix, shape):
    h, w = shape
    result = []
    for component in components:
        item = component.copy()
        item.mask = cv2.warpAffine(component.mask.astype(np.uint8), matrix, (w, h),
                                  flags=cv2.INTER_NEAREST).astype(bool)
        result.append(item)
    return result


def label_key(label):
    return " ".join(label.casefold().replace("_", " ").split())


def pair_evidence(a, b, shape, config):
    intersection = int(np.count_nonzero(a.mask & b.mask))
    total = a.area+b.area-intersection
    iou = intersection/max(total, 1)
    centroid = float(np.linalg.norm(np.array(a.centroid)-b.centroid)/np.hypot(*shape)) if a.centroid and b.centroid else 1.
    aa, bb = a.bbox, b.bbox
    box_iou = 0.
    if aa and bb:
        box_intersection = max(0, min(aa[2], bb[2])-max(aa[0], bb[0]))*max(0, min(aa[3], bb[3])-max(aa[1], bb[1]))
        box_iou = box_intersection/max((aa[2]-aa[0])*(aa[3]-aa[1])+(bb[2]-bb[0])*(bb[3]-bb[1])-box_intersection, 1)
    relative_area = min(a.area, b.area)/max(a.area, b.area, 1)
    near = max(0., 1-centroid/max(config["max_centroid_distance"], 1e-6))
    return {"before_id": a.component_id, "after_id": b.component_id, "mask_iou": iou,
            "before_coverage": intersection/max(a.area, 1), "after_coverage": intersection/max(b.area, 1),
            "centroid_distance": centroid, "bbox_iou": box_iou, "relative_area": relative_area,
            "score": .45*iou+.20*box_iou+.20*near+.15*relative_area,
            "proximity_score": .50*near+.30*relative_area+.20*box_iou}


def _disjoint(components):
    return all(np.count_nonzero(a.mask & b.mask)/max(min(a.area, b.area), 1) < .1
               for i, a in enumerate(components) for b in components[i+1:])


def match_components(before, after, shape, config):
    """Overlap graph yields splits/merges; competitive or duplicate proposals stay ambiguous."""
    edges = {}
    for i, a in enumerate(before):
        for j, b in enumerate(after):
            if label_key(a.label) != label_key(b.label) or not a.area or not b.area:
                continue
            evidence = pair_evidence(a, b, shape, config)
            if max(evidence["before_coverage"], evidence["after_coverage"]) >= config["overlap_coverage"]:
                edges[(i, j)] = evidence
    used_before, used_after, matches = set(), set(), []

    def add_group(ii, jj, evidence, proximity=False):
        bc, ac = [before[i] for i in sorted(ii)], [after[j] for j in sorted(jj)]
        bm, am = union_masks(bc, shape), union_masks(ac, shape)
        overlap = int(np.count_nonzero(bm & am))
        ratio = min(int(bm.sum()), int(am.sum()))/max(int(bm.sum()), int(am.sum()), 1)
        kind, uncertain, reason = "ambiguous", True, "Competing correspondences; no forced assignment"
        if len(ii) == len(jj) == 1:
            score = evidence[0]["proximity_score" if proximity else "score"]
            if score >= config["min_match_score"]:
                kind, uncertain = "one_to_one", proximity
                reason = "Proximity-only correspondence requires review" if proximity else ""
        elif not proximity and len(ii) == 1 and _disjoint(ac) and ratio >= .4:
            if overlap/max(int(bm.sum()), 1) >= config["split_coverage"] and all(e["after_coverage"] >= .55 for e in evidence):
                kind, uncertain, reason = "one_to_many", any(c.uncertain for c in bc+ac), "Semantic split; historical marker transfer is not inferred"
        elif not proximity and len(jj) == 1 and _disjoint(bc) and ratio >= .4:
            if overlap/max(int(am.sum()), 1) >= config["split_coverage"] and all(e["before_coverage"] >= .55 for e in evidence):
                kind, uncertain, reason = "many_to_one", any(c.uncertain for c in bc+ac), "Semantic merge; historical marker transfer is not inferred"
        uncertain |= any(c.uncertain for c in bc+ac)
        matches.append({"kind": kind, "before_ids": [c.component_id for c in bc],
                        "after_ids": [c.component_id for c in ac], "label": bc[0].label,
                        "uncertain": uncertain, "reason": reason, "evidence": evidence,
                        "historical_marker_transfer": "not_inferred"})
        used_before.update(ii); used_after.update(jj)

    def groups(edge_map, proximity=False):
        pending = set(edge_map)
        while pending:
            i, j = min(pending)
            ii, jj = {i}, {j}
            while True:
                attached = {(a, b) for a, b in pending if a in ii or b in jj}
                new_ii, new_jj = ii | {a for a, _ in attached}, jj | {b for _, b in attached}
                if new_ii == ii and new_jj == jj:
                    break
                ii, jj = new_ii, new_jj
            selected = {(a, b) for a, b in pending if a in ii and b in jj}
            add_group(ii, jj, [edge_map[key] for key in sorted(selected)], proximity)
            pending -= selected

    groups(edges)
    # A displaced, nonoverlapping object may have a tentative semantic match.
    # Retain every competitive edge instead of greedily choosing the closest.
    candidates = {}
    for i, a in enumerate(before):
        for j, b in enumerate(after):
            if i in used_before or j in used_after or label_key(a.label) != label_key(b.label) or not a.area or not b.area:
                continue
            e = pair_evidence(a, b, shape, config)
            if e["centroid_distance"] <= config["max_centroid_distance"] and e["proximity_score"] >= max(.5, config["min_match_score"]):
                candidates[(i, j)] = e
    # Edges within the configured margin of either endpoint's best score compete.
    competitive = {key: value for key, value in candidates.items() if
        value["proximity_score"] >= max(e["proximity_score"] for (i, _), e in candidates.items() if i == key[0])-config["match_margin"] and
        value["proximity_score"] >= max(e["proximity_score"] for (_, j), e in candidates.items() if j == key[1])-config["match_margin"]}
    groups(competitive, True)
    return {"matches": matches, "unmatched_before": [c.component_id for i, c in enumerate(before) if i not in used_before],
            "unmatched_after": [c.component_id for j, c in enumerate(after) if j not in used_after],
            "identity_policy": "IDs are local to each MealState; semantic/geometric evidence, not ID equality"}
