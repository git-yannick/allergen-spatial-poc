"""Researcher-only fixed 2D allergen areas, separate from semantic food masks."""
from copy import deepcopy
import hashlib
import math

import cv2
import numpy as np

LOCAL_MODE = 'local_2d'
MOVING_MODE = 'subregion_2d'
AUDIT_FIELDS = ['semantic_component', 'automatic_component', 'final_component',
    'automatic_position', 'final_position', 'ground_truth_component',
    'ground_truth_region_id', 'sample_inside_contaminated_region',
    'true_sensor_state', 'final_sensor_result', 'ground_truth_status',
    'component_source', 'position_source','subregion_id','ground_truth_subregion_id',
    'ground_truth_tracking_status','automatic_subregion_id','final_subregion_id','subregion_source',
    'assignment_source','researcher_intervention','assignment_evidence','automatic_position_evidence','review_required','assignment_status','identity_resolution']


def empty_truth(mode=LOCAL_MODE):
    return dict(mode=mode, coordinate_frame='subregion_relative' if mode==MOVING_MODE else 'full_tracking_view',
                contaminated_regions=[], contaminated_trial=False, confirmed=False)


def polygon_mask(polygon, shape):
    if not isinstance(polygon, list) or len(polygon) < 3:
        raise ValueError('Mark the area with at least three points')
    height, width = shape
    points = []
    for point in polygon:
        if (not isinstance(point, (list, tuple)) or len(point) != 2 or
            any(type(v) is not int for v in point) or not 0 <= point[0] < width or not 0 <= point[1] < height):
            raise ValueError('Every area point must be inside the meal image')
        points.append(point)
    if len(set(map(tuple, points))) < 3 or abs(cv2.contourArea(np.array(points, np.int32))) < 1:
        raise ValueError('Mark an area with a visible size')
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.array(points, np.int32)], 1)
    return mask.astype(bool)


def validate_truth(data, labels=None):
    if not isinstance(data, dict) or data.get('mode') not in {LOCAL_MODE,MOVING_MODE}:
        raise ValueError('Choose local allergen areas for this trial')
    if type(data.get('confirmed', False)) is not bool:
        raise ValueError('Ground truth confirmation must be true or false')
    coordinate='subregion_relative' if data['mode']==MOVING_MODE else 'full_tracking_view'
    if data.get('coordinate_frame',coordinate)!=coordinate:
        raise ValueError('Allergen areas must use the full meal view')
    regions = data.get('contaminated_regions', [])
    if not isinstance(regions, list):
        raise ValueError('Allergen areas must be a list')
    contaminated=data.get('contaminated_trial',bool(regions))
    if type(contaminated) is not bool or not contaminated and regions:
        raise ValueError('A clean trial cannot contain allergen areas')
    size = data.get('frame_size_wh')
    if (regions or data.get('confirmed') or size is not None) and (not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v < 1 for v in size)):
        raise ValueError('Allergen areas need the reference image size')
    ids = set()
    for region in regions:
        if (not isinstance(region, dict) or not isinstance(region.get('region_id'), str) or
            not region['region_id'] or region['region_id'] in ids):
            raise ValueError('Every allergen area needs its own region ID')
        ids.add(region['region_id'])
        if (not isinstance(region.get('component_id'), str) or not region['component_id'] or
            not isinstance(region.get('component_label'), str) or not region['component_label'].strip()):
            raise ValueError('Choose the food belonging to each allergen area')
        if labels is not None and region['component_label'].strip().casefold() not in {label.strip().casefold() for label in labels}:
            raise ValueError('An allergen area refers to an unknown food')
        if data['mode']==MOVING_MODE:
            if not isinstance(region.get('subregion_id'),str) or not region['subregion_id']:
                raise ValueError('Choose the food subregion for each allergen area')
            local=region.get('local_polygon')
            if local is not None:
                if (not isinstance(local,list) or len(local)<3 or any(not isinstance(p,list) or len(p)!=2 or
                    any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=1 for v in p) for p in local)):
                    raise ValueError('The smaller allergen area must stay inside its food region')
        else:polygon_mask(region.get('polygon'), (size[1], size[0]))
    return deepcopy(data)


def local_truth_at(data, component_label, component_id, position, reliable=True):
    """No random draw, segmentation or tracking. Boundary points count as inside."""
    regions = data['contaminated_regions']
    owners = {r['component_id'] for r in regions}
    result = dict(ground_truth_mode=LOCAL_MODE, ground_truth_status='UNRESOLVED',
        ground_truth_component=next(iter(owners)) if len(owners) == 1 else None,
        ground_truth_region_id=None, sample_inside_contaminated_region=None,
        allergen_present=None, ground_truth_reason='Sample location is unresolved')
    if not data.get('confirmed'):
        result['ground_truth_reason'] = 'Ground truth is not confirmed'
        return result
    if component_label == 'UNKNOWN' or not component_id or component_id == 'UNKNOWN':
        result['ground_truth_reason'] = 'Sample food is unresolved'
        return result
    if (not reliable or position is None or len(position) != 2 or
        any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in position)):
        return result
    width, height = data['frame_size_wh']
    if not 0 <= position[0] < width or not 0 <= position[1] < height:
        result['ground_truth_reason'] = 'Sample location is outside the reference image'
        return result
    for region in regions:
        if region['component_id'] != component_id or region['component_label'].casefold() != component_label.strip().casefold():
            continue
        contour = np.array(region['polygon'], np.float32)
        if cv2.pointPolygonTest(contour, tuple(float(v) for v in position), False) >= 0:
            result.update(ground_truth_status='RESOLVED', ground_truth_component=component_id,
                ground_truth_region_id=region['region_id'], sample_inside_contaminated_region=True,
                allergen_present=True, ground_truth_reason='Sample is inside the marked allergen area')
            return result
    result.update(ground_truth_status='RESOLVED', sample_inside_contaminated_region=False,
                  allergen_present=False, ground_truth_reason='Sample is outside the marked allergen areas')
    return result


def context_fingerprint(frame, components):
    digest = hashlib.sha256(frame.image.tobytes())
    for component in sorted(components, key=lambda c: c.component_id):
        digest.update(component.component_id.encode()); digest.update(component.label.encode())
        digest.update(component.mask.tobytes())
    return digest.hexdigest()


class LocalGroundTruthSetup:
    def __init__(self, data):
        self.data = validate_truth(data)
        # Each trial requires its own explicit review, even when based on a saved template.
        self.data['confirmed'] = False
        self.contaminated = self.data.get('contaminated_trial',bool(self.data['contaminated_regions']))
        self.data['contaminated_trial']=self.contaminated
        self.drawing = None
        self.revision = 0
        self.next_region = 1 + max((int(r['region_id'].rsplit('_', 1)[-1])
            for r in self.data['contaminated_regions'] if r['region_id'].rsplit('_', 1)[-1].isdigit()), default=0)

    def changed(self):
        self.data['confirmed'] = False
        self.revision += 1

    def invalidate(self, clear=False):
        self.changed(); self.drawing = None
        if clear: self.data['contaminated_regions'] = []

    def set_contaminated(self, value):
        if type(value) is not bool: raise ValueError('Choose a clean or contaminated trial')
        self.contaminated = value
        self.data['contaminated_trial']=value
        if not value: self.data['contaminated_regions'] = []
        self.drawing = None; self.changed()

    def begin(self, component_id, components, region_id=None):
        if self.drawing: raise ValueError('Save or cancel the current allergen area first')
        component = next((c for c in components if c.component_id == component_id and c.area), None)
        if component is None: raise ValueError('Choose a visible food before marking the allergen area')
        if region_id and region_id not in {r['region_id'] for r in self.data['contaminated_regions']}:
            raise ValueError('Choose an existing allergen area to change')
        self.contaminated = True
        self.data['contaminated_trial']=True
        self.drawing = dict(component_id=component.component_id, component_label=component.label,
                            region_id=region_id, polygon=[])
        self.changed()

    def point(self, x, y, shape):
        if self.drawing is None: raise ValueError('Select Mark allergen area first')
        if type(x) is not int or type(y) is not int or not 0 <= x < shape[1] or not 0 <= y < shape[0]:
            raise ValueError('Click inside the meal image')
        self.drawing['polygon'].append([x, y]); self.revision += 1

    def save_area(self, frame, components):
        if self.drawing is None: raise ValueError('Mark an allergen area first')
        region = deepcopy(self.drawing)
        mask = polygon_mask(region['polygon'], frame.image.shape[:2])
        component = next(c for c in components if c.component_id == region['component_id'])
        if not (mask & component.mask).any():
            raise ValueError('Mark an area that includes part of the selected food')
        if not region['region_id']:
            region['region_id'] = f'allergen_region_{self.next_region:03d}'; self.next_region += 1
        self.data['contaminated_regions'] = [r for r in self.data['contaminated_regions'] if r['region_id'] != region['region_id']] + [region]
        self.data['frame_size_wh'] = list(frame.image.shape[1::-1])
        self.drawing = None; self.changed()

    def confirm(self, frame, components):
        if self.drawing: raise ValueError('Save or cancel the current allergen area first')
        if self.contaminated and not self.data['contaminated_regions']:
            raise ValueError('Mark the allergen area before confirming this contaminated trial')
        for region in self.data['contaminated_regions']:
            component = next((c for c in components if c.component_id == region['component_id'] and c.label == region['component_label']), None)
            if component is None or not (polygon_mask(region['polygon'], frame.image.shape[:2]) & component.mask).any():
                raise ValueError('An allergen area no longer includes its selected food; change or clear it')
        self.data.update(frame_size_wh=list(frame.image.shape[1::-1]),
            reference_frame_index=frame.index, reference_timestamp=frame.timestamp,
            reference_fingerprint=context_fingerprint(frame, components), confirmed=True)
        self.revision += 1

    def ensure_ready(self, frame, components):
        if (not self.data.get('confirmed') or self.drawing or
            self.data.get('reference_fingerprint') != context_fingerprint(frame, components)):
            self.data['confirmed'] = False
            raise ValueError('Review the food masks and confirm ground truth before starting tracking')

    def state(self):
        return dict(enabled=True, confirmed=self.data['confirmed'], contaminated=self.contaminated,
            contaminated_regions=deepcopy(self.data['contaminated_regions']),
            drawing=deepcopy(self.drawing), revision=self.revision,
            coordinate_frame='full_tracking_view', frame_size_wh=self.data.get('frame_size_wh'))


def researcher_overlay(image, state):
    """Called only for researcher images. Never mutate the shared camera background."""
    output = image.copy()
    for region in state['contaminated_regions']:
        if not region.get('polygon'):continue
        points = np.array(region['polygon'], np.int32)
        layer = output.copy(); cv2.fillPoly(layer, [points], (40, 65, 200))
        output = cv2.addWeighted(output, .75, layer, .25, 0)
        cv2.polylines(output, [points], True, (80, 100, 255), 2)
    drawing = state.get('drawing')
    if drawing and drawing['polygon']:
        points = np.array(drawing['polygon'], np.int32)
        cv2.polylines(output, [points], False, (80, 220, 255), 2)
        for x, y in drawing['polygon']: cv2.circle(output, (x, y), 3, (80, 220, 255), -1)
    for region in state.get('subregions',[]):
        if not region.get('visible'):continue
        x,y=(round(v) for v in region['centroid'])
        text=region.get('display_name',f"{region['component_label']} piece {region['number']}")
        cv2.putText(output,text,(x-24,y+17),cv2.FONT_HERSHEY_SIMPLEX,.36,(15,15,15),3,cv2.LINE_AA)
        cv2.putText(output,text,(x-24,y+17),cv2.FONT_HERSHEY_SIMPLEX,.36,(255,255,255),1,cv2.LINE_AA)
    return output
