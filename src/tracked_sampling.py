"""Explicit sampling and human review on frozen tracking outputs; no model calls."""
from dataclasses import asdict, dataclass
from collections import deque
import math

import cv2
import numpy as np

from .meal_visualization import segmentation_overlay
from .models import ChangeRegion, ChangeResult, Frame, SampleEvent
from .sampling import component_at
from .tracked_change import BeforeAfterChangeDetector, SampleAssociation


@dataclass
class TrackedSnapshot:
    frame: Frame
    components: list


def freeze(frame, components):
    if frame.image.dtype != np.uint8 or frame.image.ndim != 3 or frame.image.shape[2] != 3 or not math.isfinite(frame.timestamp):
        raise ValueError('Sampling requires a uint8 BGR frame and finite source timestamp')
    if not components or len({c.component_id for c in components}) != len(components):
        raise ValueError('Sampling requires tracked components with unique IDs')
    if any(c.mask.shape != frame.image.shape[:2] or c.mask.dtype != bool for c in components):
        raise ValueError('Sampling masks must be boolean and match frame geometry')
    image = frame.image.copy(); image.setflags(write=False)
    copied = sorted((c.copy() for c in components), key=lambda c: c.component_id)
    for c in copied: c.mask.setflags(write=False)
    return TrackedSnapshot(Frame(image, frame.index, frame.timestamp), copied)


@dataclass
class PendingSample:
    sample_id: int
    before: TrackedSnapshot
    before_reference: str
    after: TrackedSnapshot | None = None
    after_reference: str | None = None
    analysis: object = None
    selected_region_index: int | None = None
    researcher_corrected: bool = False
    manual_point: tuple[int, int] | None = None
    final_event: SampleEvent | None = None
    before_ground_truth: dict | None = None
    manual_snapshot: TrackedSnapshot | None = None


def manual_region(components, component_id, point, radius):
    if point is None: raise ValueError('Click a location in the captured AFTER food first')
    x, y = (int(v) for v in point)
    component, hits = component_at(components, x, y)
    if component is None or component.component_id != component_id:
        raise ValueError('Manual location must uniquely belong to the selected tracked AFTER component')
    mask = np.zeros(component.mask.shape, 'uint8')
    cv2.circle(mask, (x, y), radius, 1, -1)
    mask = mask.astype(bool) & component.mask
    ys, xs = np.nonzero(mask)
    region = ChangeRegion(component_id, component.label, float(xs.mean()), float(ys.mean()),
        [int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1], int(mask.sum()),
        float(mask.sum()/max(component.area, 1)), 0., 'RESEARCHER_CORRECTED')
    return region,mask,(x,y)


class TrackedSamplingController:
    def __init__(self, sensor, logger, settings, detector=None):
        self.sensor, self.logger, self.settings = sensor, logger, settings
        self.detector = detector or BeforeAfterChangeDetector(settings)
        self.state = 'IDLE'
        self.samples = []
        self.pending = None
        self.ground_truth_provider = None
        self.allow_manual_fallback = False
        self.recent = deque(maxlen=settings['persistence_frames'])
        self.last_change = None
        self.logger.state['sampling_pipeline_schema_version'] = 1
        self._sync()

    def _sync(self):
        p = self.pending
        self.logger.state['sampling_state'] = self.state
        self.logger.state['active_sampling_event'] = ({'sample_id': p.sample_id,
            'timestamp_start': p.before.frame.timestamp, 'before_frame_index': p.before.frame.index,
            'before_frame_reference': p.before_reference, 'after_frame_reference': p.after_reference,
            'detection_status': p.analysis.status if p.analysis else None,
            'researcher_corrected': p.researcher_corrected,
            'regions': [asdict(r) for r in p.analysis.regions] if p.analysis else [],
            'candidates': p.analysis.candidates if p.analysis else []} if p else None)
        self.logger.flush()

    def _capture(self, snapshot, sample_id, kind):
        reference = self.logger.save_image(f'sampling/sample_{sample_id:03d}/{kind}.png', snapshot.frame.image)
        self.logger.save_components(snapshot.components, snapshot.frame.index, f'sample_{sample_id:03d}_{kind}')
        return reference

    def observe(self, frame, components, allow_frame_gaps=False):
        if self.state != 'SAMPLING_STARTED': return
        snapshot = freeze(frame, components)
        if self.recent and (frame.index <= self.recent[-1].frame.index or
                            frame.timestamp <= self.recent[-1].frame.timestamp or
                            (not allow_frame_gaps and frame.index != self.recent[-1].frame.index+1)):
            self.recent.clear()  # No future-frame leakage on seek/correction.
        if frame.index > self.pending.before.frame.index:
            self.recent.append(snapshot)

    def start(self, frame, components):
        if self.pending is not None:
            raise ValueError('One sample is active; complete/review it or cancel with ESC')
        before = freeze(frame, components)
        identifier = len(self.samples)+1
        reference = self._capture(before, identifier, 'before')
        self.pending = PendingSample(identifier, before, reference)
        if self.ground_truth_provider is not None:
            self.pending.before_ground_truth = self.ground_truth_provider.capture(before.frame, before.components)
        self.recent.clear()
        self.last_change = None
        self.state = 'SAMPLING_STARTED'
        self._sync()
        self.logger.event('tracked_sample_started', trial_id=self.logger.trial_id, sample_id=identifier,
                          frame_index=frame.index, timestamp_start=frame.timestamp, before_frame_reference=reference)
        return self.pending

    def complete(self, frame, components):
        if self.state != 'SAMPLING_STARTED' or self.pending is None:
            raise ValueError('SPACE must start a sample before ENTER captures AFTER')
        p = self.pending
        if frame.index <= p.before.frame.index or frame.timestamp <= p.before.frame.timestamp:
            raise ValueError('Advance to a later clean AFTER frame before completing')
        after = freeze(frame, components)
        history = [s for s in self.recent if p.before.frame.index < s.frame.index < frame.index]
        window = self.settings['persistence_frames']-1
        history = history[-window:] if window else []
        p.after = after
        p.after_reference = self._capture(after, p.sample_id, 'after')
        self.state = 'ANALYZING'; self._sync()
        try:
            try:
                analysis = self.detector.compare(p.before.frame, after.frame, p.before.components, after.components,
                                                [(s.frame, s.components) for s in history])
            except Exception as exc:
                if not self.allow_manual_fallback:raise
                analysis=SampleAssociation('ASSIGNMENT_UNAVAILABLE',None,[],[],[],
                    dict(warnings=['Automatic assignment failed; researcher location required'],
                         location_status='UNAVAILABLE',assignment_error=f'{type(exc).__name__}: {exc}'))
            references = []
            for snapshot in history:
                references.append({'frame_index': snapshot.frame.index,
                    'rgb_reference': self._capture(snapshot, p.sample_id, f'window_{snapshot.frame.index:06d}')})
            analysis.metadata['persistence_frame_references'] = references
            analysis.metadata['before_frame_index'] = p.before.frame.index
            analysis.metadata['after_frame_index'] = after.frame.index
            if self.ground_truth_provider is not None:
                analysis.metadata['ground_truth_snapshot']=self.ground_truth_provider.capture(after.frame,after.components)
                analysis.metadata['before_ground_truth_snapshot']=p.before_ground_truth
            for i, (region, mask) in enumerate(zip(analysis.regions, analysis.region_masks)):
                region.mask_reference = self.logger.save_mask(f'sampling/sample_{p.sample_id:03d}/region_{i:03d}.png', mask)
            p.analysis = analysis
            p.selected_region_index = analysis.selected_region_index
            self.state = 'AWAITING_REVIEW'
            self._sync()
            self.logger.event('tracked_sample_analyzed', trial_id=self.logger.trial_id, sample_id=p.sample_id,
                              detection_status=analysis.status, candidates=analysis.candidates,
                              regions=[asdict(r) for r in analysis.regions], metadata=analysis.metadata)
            self._debug()
            return analysis
        except Exception:
            self.state = 'SAMPLING_STARTED'; self._sync()
            raise

    def manual_select(self, component_id, point, snapshot=None):
        p = self._review_pending()
        if p.final_event is not None: raise ValueError('Result already drawn; retry acceptance before editing another event')
        snapshot = snapshot or p.after
        region,mask,(x,y)=manual_region(snapshot.components,component_id,point,self.settings['manual_radius'])
        region.mask_reference = self.logger.save_mask(f'sampling/sample_{p.sample_id:03d}/manual_region.png', mask)
        p.analysis.regions.append(region); p.analysis.region_masks.append(mask)
        p.selected_region_index = len(p.analysis.regions)-1
        p.researcher_corrected = True
        p.manual_point = (x, y)
        p.manual_snapshot = snapshot
        self.logger.event('tracked_sample_association_corrected', sample_id=p.sample_id, component_id=component_id,
                          point=[x, y], coordinate_frame='captured BEFORE tracking-view pixels' if snapshot is p.before else 'captured AFTER tracking-view pixels',
                          automatic_detection_status=p.analysis.status)
        self._debug(); self._sync()
        return region

    def _review_pending(self):
        if self.state != 'AWAITING_REVIEW' or self.pending is None:
            raise ValueError('No analyzed sample is awaiting researcher review')
        return self.pending

    def _event(self, p, decision):
        snapshot = p.manual_snapshot or p.after
        region = p.analysis.regions[p.selected_region_index] if p.analysis and p.selected_region_index is not None else None
        x = y = None
        box = normalized = relative = None
        if region is not None:
            mask = p.analysis.region_masks[p.selected_region_index]
            ys, xs = np.nonzero(mask)
            # A concave region's centroid may lie outside its mask. Choose an
            # actual changed/manual pixel nearest that centroid for the marker.
            nearest = np.argmin((xs-region.centroid_x)**2+(ys-region.centroid_y)**2)
            x, y = p.manual_point if p.manual_point is not None else (int(xs[nearest]), int(ys[nearest]))
            height, width = snapshot.frame.image.shape[:2]
            normalized = [x/width, y/height]
            component = next(c for c in snapshot.components if c.component_id == region.component_id)
            box = component.bbox
            if box and box[0] <= x < box[2] and box[1] <= y < box[3]:
                relative = [(x-box[0])/max(box[2]-box[0], 1), (y-box[1])/max(box[3]-box[1], 1)]
        accepted = decision in {'accepted','automatic'}
        identified = (next((c for c in p.after.components if c.component_id == p.analysis.component_id), None)
                      if p.after and p.analysis and p.analysis.component_id else None)
        identifier = region.component_id if region else identified.component_id if identified else 'UNKNOWN'
        label = region.semantic_label if region else identified.label if identified else 'UNKNOWN'
        status = ('RESEARCHER_CORRECTED' if p.researcher_corrected else p.analysis.status) if accepted else 'CANCELLED'
        event = SampleEvent(p.sample_id, p.before.frame.timestamp, p.before.frame.index, x if accepted else None, y if accepted else None,
            identifier if accepted else 'UNKNOWN', label if accepted else 'UNKNOWN', None,
            before_frame_reference=p.before_reference, after_frame_reference=p.after_reference,
            after_frame_index=p.after.frame.index if p.after else None, after_timestamp=p.after.frame.timestamp if p.after else None,
            timestamp_start=p.before.frame.timestamp, timestamp_complete=p.after.frame.timestamp if p.after else None,
            status='completed' if accepted else 'cancelled', detection_status=status,
            researcher_confirmed=accepted and decision!='automatic', researcher_corrected=p.researcher_corrected, review_decision=decision,
            change_region=region if accepted else None, normalized_frame_xy=normalized if accepted else None,
            changed_region_mask_reference=region.mask_reference if region and accepted else None,
            component_relative_xy=relative if accepted else None, component_reference_bbox=box if accepted else None,
            coordinate_frame='before_tracking_view' if p.manual_snapshot is p.before else 'after_tracking_view', origin_method='tracked_manual_review' if p.researcher_corrected else 'tracked_appearance_change',
            association_status=status.lower(), ambiguity_state=status,
            change_detected=bool(p.analysis and any(r.status == 'DETECTED' for r in p.analysis.regions)),
            change_score=region.change_score if region else 0.,
            comparison_valid=bool(p.analysis and not p.analysis.metadata['warnings']),
            comparison_note='Endpoint appearance evidence only; researcher review does not establish action or molecular content',
            comparison_metadata={**(p.analysis.metadata if p.analysis else {}), 'automatic_detection_status': p.analysis.status if p.analysis else None,
                                 'candidate_scores': p.analysis.candidates if p.analysis else [],
                                 'change_regions': [asdict(r) for r in p.analysis.regions] if p.analysis else [],
                                 'manual_region_is_visual_detection': False if p.researcher_corrected else None})
        return event

    def accept(self, automatic=False):
        p = self._review_pending()
        # Keep an already drawn result if an I/O error requires finalization retry.
        if p.final_event is None:
            p.final_event = self._event(p, 'automatic' if automatic else 'accepted')
            if hasattr(self.sensor,'result_for_sample'):
                p.final_event.sensor_result = self.sensor.result_for_sample(p.final_event)
                from copy import deepcopy
                p.final_event.comparison_metadata['simulated_sensor']=deepcopy(self.sensor.last_evaluation)
            else:p.final_event.sensor_result = self.sensor.result(p.final_event.food_component_label)
        event = p.final_event
        if not any(s.sample_id == event.sample_id for s in self.samples): self.samples.append(event)
        self.logger.update_samples(self.samples)
        self.logger.event('tracked_sample_completed', trial_id=self.logger.trial_id, sample_event=event.to_dict(),
                          sensor_notice='SIMULATED; one draw on automatic sample completion' if event.review_decision=='automatic' else 'SIMULATED; one draw after explicit researcher confirmation')
        self._debug(event)
        self.pending = None; self.recent.clear(); self.state = 'COMPLETE'; self._sync()
        return event

    def cancel(self, reason='Participant cancelled sampling', rejected=False):
        if self.pending is None: raise ValueError('No active sample to cancel')
        p = self.pending
        if p.final_event is not None:
            raise ValueError('Sensor result already drawn; retry acceptance to finish logging')
        event = self._event(p, 'rejected' if rejected else 'cancelled')
        event.comparison_note = reason
        self.samples.append(event)
        self.logger.update_samples(self.samples)
        self.logger.event('tracked_sample_cancelled', trial_id=self.logger.trial_id, sample_event=event.to_dict())
        if p.after is not None: self._debug(event)
        self.pending = None; self.recent.clear(); self.state = 'CANCELLED'; self.last_change = None; self._sync()
        return event

    def abort_pending(self, reason):
        if self.pending:
            if self.pending.final_event is not None: self.accept()
            else: self.cancel(reason)

    def _debug(self, event=None):
        p = self.pending
        if p is None or p.after is None or p.analysis is None: return
        # Enlarge small evidence frames before drawing existing labels so nearby
        # foods remain readable. Stored evidence/coordinates stay at source size.
        scale = max(1, math.ceil(640/p.before.frame.image.shape[1]))
        def preview(snapshot):
            image = cv2.resize(snapshot.frame.image, None, fx=scale, fy=scale)
            components = [c.copy() for c in snapshot.components]
            for c in components:
                c.mask = cv2.resize(c.mask.astype('uint8'), (image.shape[1], image.shape[0]),
                                    interpolation=cv2.INTER_NEAREST).astype(bool)
            return segmentation_overlay(Frame(image, snapshot.frame.index, snapshot.frame.timestamp), components)
        left, right = preview(p.before), preview(p.after)
        mask = np.zeros(p.after.frame.image.shape[:2], bool)
        for region, evidence in zip(p.analysis.region_masks, p.analysis.regions):
            if p.analysis.component_id is None or evidence.component_id == p.analysis.component_id: mask |= region
        if p.selected_region_index is not None:
            mask = p.analysis.region_masks[p.selected_region_index]
        display_mask = cv2.resize(mask.astype('uint8'), (right.shape[1], right.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        right[display_mask] = (right[display_mask]*.35+np.array([180, 70, 245])*.65).astype('uint8')
        if event and event.x is not None:
            cv2.drawMarker(right, (event.x*scale, event.y*scale), (255, 255, 255), cv2.MARKER_CROSS, 14, 2)
        for image, title in ((left, 'BEFORE'), (right, 'AFTER')):
            cv2.putText(image, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2)
        band = np.full((62, left.shape[1]*2, 3), 24, 'uint8')
        region = p.analysis.regions[p.selected_region_index] if p.selected_region_index is not None else None
        text = f'BEFORE | AFTER | sample {p.sample_id} | {event.detection_status if event else p.analysis.status}'
        identified = next((c.label for c in p.after.components if c.component_id == p.analysis.component_id), None)
        label = region.semantic_label if region else f'{identified}; location uncertain' if identified else 'UNKNOWN; no component selected'
        sensor = event.sensor_result if event and event.sensor_result is not None else 'not drawn'
        cv2.putText(band, text, (5, 22), cv2.FONT_HERSHEY_SIMPLEX, .45, (240, 240, 240), 1)
        cv2.putText(band, f'{label} | simulated sensor: {sensor}', (5, 47), cv2.FONT_HERSHEY_SIMPLEX, .45, (240, 240, 240), 1)
        self.logger.save_image(f'sampling/sample_{p.sample_id:03d}/debug.png', np.vstack([band, np.hstack([left, right])]))
        self.last_change = ChangeResult(bool(mask.any()), float(mask.sum()/max(mask.size, 1)), mask,
                                       not p.analysis.metadata['warnings'], p.analysis.status, p.analysis.metadata)

    def overlay_for(self, frame_index):
        if self.pending and self.pending.after and self.pending.after.frame.index == frame_index:
            return self.last_change.mask if self.last_change else None
        completed = [s for s in self.samples if s.status == 'completed']
        if completed and completed[-1].after_frame_index == frame_index:
            return self.last_change.mask if self.last_change else None
        return None
