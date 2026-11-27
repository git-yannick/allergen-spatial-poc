"""Classical, tracked-ID-local appearance evidence; never creates sample events."""
from dataclasses import dataclass, field
import math
import cv2
import numpy as np

from .meal_analysis import clean_regions
from .meal_matching import align_states
from .models import ChangeRegion


@dataclass
class SampleAssociation:
    status: str
    component_id: str | None
    regions: list[ChangeRegion]
    region_masks: list[np.ndarray]
    candidates: list[dict]
    metadata: dict = field(default_factory=dict)

    @property
    def selected_region_index(self):
        if self.metadata.get('location_status') == 'UNCERTAIN':
            return None
        choices = [i for i, r in enumerate(self.regions) if r.component_id == self.component_id]
        return max(choices, key=lambda i: self.regions[i].change_score, default=None)


def _warp(image, matrix, shape, mask=False):
    return cv2.warpAffine(image.astype('uint8') if mask else image, matrix, (shape[1], shape[0]),
                          flags=cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR)


def _orientation(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 5: return None
    values, vectors = np.linalg.eigh(np.cov(np.stack([xs, ys])))
    if values[-1]/max(values[0], 1e-6) < 1.25: return None
    return float(np.degrees(np.arctan2(vectors[1, -1], vectors[0, -1])))


class BeforeAfterChangeDetector:
    def __init__(self, settings):
        self.settings = settings

    def align_component(self, before, after, a, b):
        s = self.settings
        shape = before.image.shape[:2]
        rotation = 0.
        angles = _orientation(a.mask), _orientation(b.mask)
        if all(x is not None for x in angles):
            rotation = (angles[0]-angles[1]+90) % 180-90
        if abs(rotation) > s['max_rotation_degrees']:
            rotation = 0.
        matrix = cv2.getRotationMatrix2D(tuple(a.centroid), rotation, 1.).astype('float32')
        matrix[:, 2] += np.asarray(b.centroid)-a.centroid
        record = {'method': 'component_mask_geometry', 'matrix': matrix.tolist(), 'valid': True}
        before_gray = cv2.cvtColor(before.image, cv2.COLOR_BGR2GRAY).astype('float32')/255
        after_gray = cv2.cvtColor(after.image, cv2.COLOR_BGR2GRAY).astype('float32')/255
        def quality(m):
            moved = _warp(a.mask, m, shape, True).astype(bool)
            overlap = moved & b.mask
            iou = overlap.sum()/max(int((moved | b.mask).sum()), 1)
            error = float(np.median(np.abs(_warp(before_gray, m, shape)-after_gray)[overlap])) if overlap.any() else float('inf')
            return iou, error
        initial_iou, initial_error = quality(matrix)
        # Refine only this component's joint crop; no full-frame change search.
        x0, y0 = max(0, min(a.bbox[0], b.bbox[0])-8), max(0, min(a.bbox[1], b.bbox[1])-8)
        x1, y1 = min(shape[1], max(a.bbox[2], b.bbox[2])+8), min(shape[0], max(a.bbox[3], b.bbox[3])+8)
        crop_a, crop_b = before_gray[y0:y1, x0:x1], after_gray[y0:y1, x0:x1]
        if min(float(before_gray[a.mask].std()), float(after_gray[b.mask].std())) > .01:
            scale = min(1., 256/max(crop_a.shape))
            size = (max(8, round(crop_a.shape[1]*scale)), max(8, round(crop_a.shape[0]*scale)))
            local = matrix.copy(); origin = np.array([x0, y0])
            local[:, 2] = (matrix[:, :2]@origin+matrix[:, 2]-origin)*scale
            try:
                correlation, fitted = cv2.findTransformECC(cv2.resize(crop_a, size), cv2.resize(crop_b, size),
                    local, cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4),
                    cv2.resize(b.mask[y0:y1, x0:x1].astype('uint8')*255, size, interpolation=cv2.INTER_NEAREST), 3)
                fitted[:, 2] = fitted[:, 2]/scale+origin-fitted[:, :2]@origin
                iou, error = quality(fitted)
                angle = abs(np.degrees(np.arctan2(fitted[1, 0], fitted[0, 0])))
                if (np.isfinite(fitted).all() and correlation >= s['min_ecc'] and
                        angle <= s['max_rotation_degrees'] and iou >= s['min_alignment_iou'] and
                        error < initial_error-.002):
                    matrix = fitted
                    record.update(method='component_crop_ECC', correlation=float(correlation))
            except cv2.error:
                pass  # Geometry remains explicit, validated below.
        if s.get('association_strategy', 'owned_change_v2') != 'legacy':
            # Mask area/centroid changes are not necessarily object motion.
            # Verify the proposed warp against unchanged image coordinates on
            # ONE common support; clipped residuals prevent a removed bite from
            # dominating registration. This also rejects mask-only jitter.
            identity = np.eye(2, 3, dtype='float32')
            support = a.mask | b.mask | _warp(a.mask, matrix, shape, True).astype(bool)
            limit = s['intensity_threshold']/255.
            def appearance_cost(m):
                residual = np.abs(_warp(before_gray, m, shape)-after_gray)
                return float(np.minimum(residual[support], limit).mean())
            fitted_cost, identity_cost = appearance_cost(matrix), appearance_cost(identity)
            identity_iou, _ = quality(identity)
            if identity_iou >= s['min_alignment_iou'] and identity_cost < fitted_cost-.002:
                record = dict(method='identity_appearance_verified', proposed_method=record['method'],
                              proposed_matrix=matrix.tolist(), valid=True)
                matrix = identity
            record['appearance_costs'] = dict(proposed=fitted_cost, identity=identity_cost)
        iou, error = quality(matrix)
        valid = bool(iou >= s['min_alignment_iou'] and
                     np.linalg.norm(np.asarray(a.centroid)-b.centroid)/np.hypot(*shape) <= s['max_alignment_fraction'])
        record.update(matrix=matrix.tolist(), mask_iou=float(iou), median_gray_residual=error if np.isfinite(error) else None, valid=valid)
        return matrix, record

    def _pair(self, before, after, before_components, after_components):
        s = self.settings
        if before.image.shape != after.image.shape:
            raise ValueError('BEFORE/AFTER image geometry differs')
        shape = before.image.shape[:2]
        old, new = {c.component_id: c for c in before_components}, {c.component_id: c for c in after_components}
        maps, magnitudes, alignments, warnings = {}, {}, {}, []
        for identifier in sorted(set(old) | set(new)):
            a, b = old.get(identifier), new.get(identifier)
            if a is None or b is None or a.label != b.label or not a.area or not b.area:
                warnings.append(f'{identifier}: missing, empty or relabeled tracked component')
                continue
            if a.mask.shape != shape or b.mask.shape != shape:
                raise ValueError('Tracked masks must match endpoint image geometry')
            matrix, record = self.align_component(before, after, a, b)
            alignments[identifier] = record
            if not record['valid']:
                warnings.append(f'{identifier}: component alignment requires review')
            if a.uncertain or b.uncertain or a.tracking_status == 'LOST' or b.tracking_status == 'LOST':
                warnings.append(f'{identifier}: endpoint tracking is uncertain')
            moved_mask = _warp(a.mask, matrix, shape, True).astype(bool)
            valid = _warp(np.ones(shape, 'uint8'), matrix, shape, True).astype(bool)
            support = moved_mask | b.mask
            margin, border = s['margin_pixels'], s['boundary_pixels']
            if margin: support = cv2.dilate(support.astype('uint8'), np.ones((2*margin+1, 2*margin+1), 'uint8')).astype(bool)
            if border: support = cv2.erode(support.astype('uint8'), np.ones((2*border+1, 2*border+1), 'uint8')).astype(bool)
            support &= valid
            aimage = cv2.GaussianBlur(_warp(before.image, matrix, shape), (s['blur_kernel'],)*2, 0)
            bimage = cv2.GaussianBlur(after.image, (s['blur_kernel'],)*2, 0)
            lab_a, lab_b = cv2.cvtColor(aimage, cv2.COLOR_BGR2LAB).astype('float32'), cv2.cvtColor(bimage, cv2.COLOR_BGR2LAB).astype('float32')
            lab = np.linalg.norm(lab_a-lab_b, axis=2)
            ga, gb = cv2.cvtColor(aimage, cv2.COLOR_BGR2GRAY), cv2.cvtColor(bimage, cv2.COLOR_BGR2GRAY)
            intensity = cv2.absdiff(ga, gb)
            edge = cv2.absdiff(cv2.Laplacian(ga, cv2.CV_32F), cv2.Laplacian(gb, cv2.CV_32F))
            chroma = np.linalg.norm(lab_a[:, :, 1:]-lab_b[:, :, 1:], axis=2)
            changed = support & (lab > s['lab_threshold']) & ((intensity > s['intensity_threshold']) |
                         (edge > s['edge_threshold']) | (chroma > s['lab_threshold']))
            kernel = np.ones((s['morph_kernel'],)*2, 'uint8')
            changed = cv2.morphologyEx(changed.astype('uint8'), cv2.MORPH_OPEN, kernel)
            changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, kernel).astype(bool) & support
            maps[identifier] = clean_regions(changed, s['min_region_area'])
            if s.get('association_strategy', 'owned_change_v2') != 'legacy':
                # Attribute evidence to the food that owned the pixels BEFORE
                # sampling. Expanded AFTER masks can occupy a neighbour's newly
                # exposed plate and otherwise duplicate its removal evidence.
                maps[identifier] = clean_regions(maps[identifier] & moved_mask, s['min_region_area'])
            magnitudes[identifier] = np.minimum(lab/100., 1.)
        return maps, magnitudes, alignments, warnings

    def compare(self, before, after, before_components, after_components, history=()):
        s = self.settings
        maps, magnitudes, alignments, warnings = self._pair(before, after, before_components, after_components)
        old, new = {c.component_id: c for c in before_components}, {c.component_id: c for c in after_components}
        usable = [(f, c) for f, c in history if before.index < f.index < after.index]
        improved = s.get('association_strategy', 'owned_change_v2') != 'legacy'
        if improved:
            usable = [(f, c) for f, c in usable if before.timestamp < f.timestamp < after.timestamp and
                      after.timestamp-f.timestamp <= s.get('persistence_max_age_seconds', 1.5)]
            usable = sorted({f.index: (f, c) for f, c in usable}.values(), key=lambda item: item[0].index)
        usable = usable[-max(s['persistence_frames']-1, 0):] if s['persistence_frames'] > 1 else []
        votes = {key: mask.astype('int16') for key, mask in maps.items()}
        localization_valid = {key: alignments[key]['valid'] for key in maps}
        loss_votes = {key: int((old[key].area-new[key].area)/max(old[key].area, 1) >= s['min_relative_area']) for key in maps}
        for frame, components in usable:
            previous, _, prior_alignments, prior_warnings = self._pair(before, frame, before_components, components)
            earlier = {c.component_id: c for c in components}
            warnings.extend(prior_warnings)
            for identifier in votes:
                if identifier in previous and identifier in earlier and earlier[identifier].area and new[identifier].area:
                    loss_votes[identifier] += int((old[identifier].area-earlier[identifier].area)/max(old[identifier].area, 1) >= s['min_relative_area'])
                    matrix, info = self.align_component(frame, after, earlier[identifier], new[identifier])
                    localization_valid[identifier] &= prior_alignments[identifier]['valid'] and info['valid']
                    if info['valid']:
                        votes[identifier] += _warp(previous[identifier], matrix, after.image.shape[:2], True).astype('int16')
        observations = len(usable)+1
        needed = math.ceil(s['persistence_fraction']*observations)
        regions, region_masks, candidates = [], [], []
        for identifier, mask in maps.items():
            mask = clean_regions(mask & (votes[identifier] >= needed), s['min_region_area'])
            component = new[identifier]
            count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype('uint8'), 8)
            area = int(mask.sum()); relative = area/max(component.area, old[identifier].area, 1)
            score = relative*float(magnitudes[identifier][mask].mean()) if area else 0.
            indexes = []
            if area and relative >= s['min_relative_area']:
                for i in range(1, count):
                    if stats[i, cv2.CC_STAT_AREA] < s['min_region_area']: continue
                    region = labels == i
                    x, y, w, h, pixels = [int(v) for v in stats[i]]
                    indexes.append(len(regions))
                    regions.append(ChangeRegion(identifier, component.label, float(centroids[i, 0]), float(centroids[i, 1]),
                        [x, y, x+w, y+h], pixels, pixels/max(component.area, old[identifier].area, 1),
                        score*pixels/max(area, 1)))
                    region_masks.append(region)
            candidate = {'component_id': identifier, 'semantic_label': component.label, 'changed_area_px': area,
                         'relative_area': relative, 'score': score, 'region_indices': indexes}
            if improved:
                moved_mask = _warp(old[identifier].mask, np.asarray(alignments[identifier]['matrix']), mask.shape, True).astype(bool)
                removed = mask & moved_mask & ~component.mask
                lost_area = max(0, old[identifier].area-component.area)/max(old[identifier].area, 1)
                removed_fraction = int(removed.sum())/max(old[identifier].area, 1)
                removal_score = min(lost_area, removed_fraction)*float(magnitudes[identifier][removed].mean()) if removed.any() else 0.
                candidate.update(net_area_loss_fraction=lost_area, removed_changed_area_px=int(removed.sum()),
                                 area_loss_observations=loss_votes[identifier],
                                 removal_score=removal_score if loss_votes[identifier] >= needed and lost_area >= s['min_relative_area'] and removed.sum() >= s['min_region_area'] else 0.)
            candidates.append(candidate)
        # Reuse existing bounded background registration only to distinguish common
        # camera motion from independently moved foods, never to find sample pixels.
        shape = before.image.shape[:2]
        global_matrix, global_info = align_states(before.image, after.image, before_components, after_components,
            {'align': True, 'max_alignment_pixels': s['max_alignment_fraction']*np.hypot(*shape),
             'max_rotation_degrees': s['max_rotation_degrees'], 'min_ecc': s['min_ecc']})
        pairs = [(old[k], new[k]) for k in old.keys() & new.keys() if old[k].centroid and new[k].centroid]
        if global_info['status'] != 'ok' and len(pairs) >= 3:
            deltas = np.array([np.asarray(b.centroid)-a.centroid for a, b in pairs])
            common = np.median(deltas, axis=0)
            if np.max(np.linalg.norm(deltas-common, axis=1)) <= 2:
                global_matrix = np.float32([[1, 0, common[0]], [0, 1, common[1]]])
                global_info = {'status': 'ok', 'method': 'common tracked-mask translation', 'matrix': global_matrix.tolist()}
        moved = []
        for a, b in pairs:
            projected = global_matrix[:, :2]@a.centroid+global_matrix[:, 2]
            if np.linalg.norm(projected-b.centroid)/np.hypot(*shape) > s['motion_fraction']:
                moved.append(a.component_id)
        ranked = sorted((c for c in candidates if c['region_indices']), key=lambda c: c['score'], reverse=True)
        selected = None
        decision_reason = 'no_visible_change'
        location_status = 'UNAVAILABLE'
        if warnings or len(moved) > 1:
            status = 'AMBIGUOUS'
        elif not ranked:
            status = 'NO_VISIBLE_CHANGE'
        elif len(ranked) > 1 and ranked[1]['score'] >= ranked[0]['score']*s['ambiguity_ratio']:
            status = 'AMBIGUOUS'
        else:
            status, selected = 'DETECTED', ranked[0]['component_id']
        if improved:
            # A lost/uncertain identity can conceal a competing food. Keep this
            # global veto, but separate rigid registration from food identity.
            blocking = sorted(set(w for w in warnings if not w.endswith(': component alignment requires review')))
            competing = len(ranked) > 1 and ranked[1]['score'] >= ranked[0]['score']*s['ambiguity_ratio']
            removal_ranked = sorted((c for c in ranked if c['removal_score'] > 0), key=lambda c: c['removal_score'], reverse=True)
            removal_clear = (bool(removal_ranked) and
                             removal_ranked[0]['component_id'] == ranked[0]['component_id'] and
                             (len(removal_ranked) == 1 or removal_ranked[1]['removal_score'] < removal_ranked[0]['removal_score']*s['ambiguity_ratio']))
            background_verified = (global_info['status'] == 'ok' and global_info['method'] == 'OpenCV ECC Euclidean' and
                                   (global_info.get('correlation') or 0.) >= s['min_ecc'])
            if blocking or len(moved) > 1:
                status, selected, decision_reason = 'AMBIGUOUS', None, 'unreliable_tracking_or_multiple_moved_foods'
            elif not ranked:
                status, selected = 'NO_VISIBLE_CHANGE', None
            elif competing and not removal_clear:
                status, selected, decision_reason = 'AMBIGUOUS', None, 'competing_food_changes'
            else:
                top = ranked[0]; selected = top['component_id']
                aligned = localization_valid[selected]
                if not aligned and not background_verified:
                    status, selected, decision_reason = 'AMBIGUOUS', None, 'unverified_registration'
                else:
                    decision_reason = ('persistent_removal_and_appearance' if observations > 1 else 'removal_and_appearance') if competing else 'dominant_owned_appearance_change'
                    largest = max((regions[j] for j in top['region_indices']), key=lambda r: r.area_px)
                    box = largest.bounding_box
                    food_boxes = [old[selected].bbox, new[selected].bbox]
                    extent = (box[2]-box[0])*(box[3]-box[1])/max((b[2]-b[0])*(b[3]-b[1]) for b in food_boxes)
                    top['location_extent_fraction'] = extent
                    localized = (aligned and (not competing or observations > 1) and top['relative_area'] <= s.get('max_localized_fraction', .5) and
                                 extent <= s.get('max_localized_fraction', .5) and
                                 largest.area_px >= .5*top['changed_area_px'])
                    location_status = 'ESTIMATED' if localized else 'UNCERTAIN'
                    status = 'DETECTED' if localized else 'FOOD_IDENTIFIED'
            extra = {'association_strategy': 'owned_change_v2', 'decision_reason': decision_reason,
                     'food_status': 'IDENTIFIED' if selected else 'UNASSIGNED', 'location_status': location_status,
                     'blocking_warnings': blocking,
                     'background_registration_verified': background_verified,
                     'localization_alignment_valid': localization_valid,
                     'location_note': 'Appearance-region estimate, not an observed utensil contact' if location_status == 'ESTIMATED' else 'No precise sample point inferred'}
        else:
            extra = {'association_strategy': 'legacy'}
        return SampleAssociation(status, selected, regions, region_masks, sorted(candidates, key=lambda c: c['score'], reverse=True),
            {'alignments': alignments, 'global_motion': global_info, 'independently_moved_components': moved,
             'warnings': sorted(set(warnings)), 'persistence_observations': observations,
             'persistence_required_votes': needed, 'persistence_scope': 'temporal endpoint window' if observations > 1 else 'single AFTER endpoint only',
             'score_meaning': 'Uncalibrated appearance-change ranking, never molecular evidence', **extra})
