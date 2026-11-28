"""Optional appearance observations on existing tracked RGB/masks; no model calls.

This detects possible surface changes, not cutting, contamination or sample need.
The worker never touches the tracker, sampling controller, sensor or trial logger.
"""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from queue import Empty, Full, Queue
import threading
import time

import cv2
import numpy as np

from .config import DEFAULTS
from .meal_analysis import clean_regions
from .models import Frame
from .tracked_change import BeforeAfterChangeDetector, _warp
from .tracked_sampling import freeze, TrackedSnapshot


SURFACE_DEFAULTS = dict(interval_seconds=.5, analysis_max_dimension=320,
    confirm_observations=3, persistence_seconds=1., max_gap_seconds=1.5,
    max_view_age_seconds=1.5, min_region_area=64, min_relative_area=.01,
    max_relative_area=.4, lab_threshold=22., chroma_threshold=8.)


@dataclass(frozen=True)
class SurfaceView:
    frame: Frame
    masks: tuple
    components: tuple
    published_at: float


class SurfaceChangeDetector:
    """Compare stable food interiors to a settled reference in reference pixels."""
    def __init__(self, settings=None):
        self.settings = {**SURFACE_DEFAULTS, **(settings or {})}
        alignment = deepcopy(DEFAULTS['sampling'])
        alignment.update(min_alignment_iou=.75, max_rotation_degrees=20., max_alignment_fraction=.15)
        self.aligner = BeforeAfterChangeDetector(alignment)
        self.reference = None
        self.warm = None
        self.stable = 0
        self.history = deque(maxlen=self.settings['confirm_observations'])
        self.evidence = deque(maxlen=self.settings['confirm_observations'])
        self.confirmed = {}
        self.last_index = -1
        self.last_time = None

    def _small(self, snapshot):
        frame, components = snapshot.frame, snapshot.components
        scale = min(1., self.settings['analysis_max_dimension']/max(frame.image.shape[:2]))
        size = (max(1, round(frame.image.shape[1]*scale)), max(1, round(frame.image.shape[0]*scale)))
        image = cv2.resize(frame.image, size, interpolation=cv2.INTER_AREA)
        copied = [c.copy() for c in components]
        for c in copied:
            c.mask = cv2.resize(c.mask.astype('uint8'), size, interpolation=cv2.INTER_NEAREST).astype(bool)
        return Frame(image, frame.index, frame.timestamp), copied, scale

    def _changes(self, reference, current):
        before, old, scale = reference
        after, components, _ = current
        previous = {c.component_id:c for c in old}
        maps, matrices = {}, {}
        for c in components:
            a = previous.get(c.component_id)
            if (a is None or a.label != c.label or not a.area or not c.area or
                a.uncertain or c.uncertain or a.tracking_status == 'LOST' or c.tracking_status == 'LOST'):
                continue
            matrix, quality = self.aligner.align_component(before, after, a, c)
            if not quality['valid']: continue
            moved = _warp(a.mask, matrix, c.mask.shape, True).astype(bool)
            support = cv2.erode((moved & c.mask).astype('uint8'), np.ones((3,3), 'uint8')).astype(bool)
            if support.sum() < 16: continue
            first = cv2.cvtColor(cv2.GaussianBlur(_warp(before.image, matrix, c.mask.shape), (3,3), 0), cv2.COLOR_BGR2LAB).astype('float32')
            second = cv2.cvtColor(cv2.GaussianBlur(after.image, (3,3), 0), cv2.COLOR_BGR2LAB).astype('float32')
            delta = second-first
            # A local minority patch is the target. Remove a component-wide
            # illumination/white-balance offset, never its spatial pattern.
            delta -= np.median(delta[support], axis=0)
            lab = np.linalg.norm(delta, axis=2)
            chroma = np.linalg.norm(delta[:,:,1:], axis=2)
            edge_a = cv2.Laplacian(first[:,:,0], cv2.CV_32F)
            edge_b = cv2.Laplacian(second[:,:,0], cv2.CV_32F)
            changed = support & (lab > self.settings['lab_threshold']) & ((chroma > self.settings['chroma_threshold']) |
                        ((np.abs(delta[:,:,0]) > 25) & (np.abs(edge_a-edge_b) > 18)))
            minimum = max(4, round(self.settings['min_region_area']*scale*scale))
            changed = cv2.morphologyEx(changed.astype('uint8'), cv2.MORPH_OPEN, np.ones((3,3), 'uint8')).astype(bool)
            changed = clean_regions(changed, minimum)
            fraction = int(changed.sum())/max(min(a.area, c.area), 1)
            if not self.settings['min_relative_area'] <= fraction <= self.settings['max_relative_area']:
                changed[:] = False
            maps[c.component_id] = changed
            matrices[c.component_id] = matrix
        return maps, matrices

    def process(self, snapshot):
        current = self._small(snapshot)
        frame, components, scale = current
        events = []
        if frame.index <= self.last_index or (self.last_time is not None and frame.timestamp-self.last_time > self.settings['max_gap_seconds']):
            self.history.clear()
            self.evidence.clear()
            self.warm = None; self.stable = 0
        self.last_index, self.last_time = frame.index, frame.timestamp
        if self.reference is None:
            if self.warm is None:
                self.warm = current; self.stable = 1
            else:
                changes, _ = self._changes(self.warm, current)
                valid_count = sum(c.area > 0 and not c.uncertain and c.tracking_status != 'LOST' for c in components)
                if len(changes) != valid_count or not changes or any(m.any() for m in changes.values()):
                    self.warm = current; self.stable = 1
                else: self.stable += 1
            if (self.stable >= self.settings['confirm_observations'] and
                frame.timestamp-self.warm[0].timestamp >= self.settings['persistence_seconds']):
                self.reference = current
                events.append(dict(kind='surface_reference_created', frame_index=frame.index, timestamp=frame.timestamp))
            return SurfaceView(snapshot.frame, (), tuple(snapshot.components), time.monotonic()), events
        maps, matrices = self._changes(self.reference, current)
        reference_maps = {key:_warp(mask, cv2.invertAffineTransform(matrices[key]), mask.shape, True).astype(bool) for key, mask in maps.items()}
        self.history.append((frame.timestamp, reference_maps))
        self.evidence.append(snapshot)
        complete = (len(self.history) == self.settings['confirm_observations'] and
                    frame.timestamp-self.history[0][0] >= self.settings['persistence_seconds'])
        active = []
        minimum = max(4, round(self.settings['min_region_area']*scale*scale))
        for component in components:
            key = component.component_id
            if key not in maps: continue
            if complete and all(key in observation for _, observation in self.history):
                persistent = np.logical_and.reduce([observation[key] for _, observation in self.history])
                persistent = clean_regions(persistent, minimum)
                old = self.confirmed.get(key, np.zeros(component.mask.shape, bool))
                novel = persistent & ~old
                if novel.sum() >= minimum:
                    self.confirmed[key] = old | persistent
                    mask = cv2.resize(_warp(novel, matrices[key], component.mask.shape, True),
                                      snapshot.frame.image.shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
                    events.append(dict(kind='surface_change_confirmed', component_id=key, label=component.label,
                        frame_index=frame.index, timestamp=frame.timestamp, area_px=int(mask.sum()), mask=mask,
                        evidence=tuple(self.evidence)))
            if key not in self.confirmed: continue
            projected = _warp(self.confirmed[key], matrices[key], component.mask.shape, True).astype(bool)
            # Reappearing reference-like pixels and occluded/uncertain geometry
            # do not keep an old cue visible. Samples/results are never inputs.
            visible = projected & maps[key]
            if visible.sum() < minimum or visible.sum()/max(int(projected.sum()), 1) < .7: continue
            restored = cv2.resize(visible.astype('uint8'), snapshot.frame.image.shape[1::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
            restored.setflags(write=False)
            active.append((key, restored))
        return SurfaceView(snapshot.frame, tuple(active), tuple(snapshot.components), time.monotonic()), events


class SurfaceChangeMonitor:
    """Latest-only CPU jobs. Only poll()/set_enabled() write trial artifacts."""
    def __init__(self, logger, settings=None):
        self.logger = logger
        self.settings = {**SURFACE_DEFAULTS, **(settings or {})}
        self.enabled = False; self.view = None; self.error = ''
        self.reference_frame = None
        self.generation = 0; self.revision = 0; self.last_index = -1; self.last_timestamp = None
        self.reference_key = None; self.accepting = False; self.event_number = 0
        self.jobs = Queue(maxsize=1); self.results = Queue(); self.stop = threading.Event(); self.thread = None
        self.saved_frames = {}

    def _reset(self, reason):
        self.generation += 1; self.view = None; self.revision += 1
        self.reference_frame = None
        self.last_index = -1; self.last_timestamp = None
        self.logger.event('surface_observation_reset', reason=reason, generation=self.generation)
        self._save_state()

    def set_enabled(self, enabled):
        if type(enabled) is not bool: raise ValueError('Surface visualization must be true or false')
        if enabled == self.enabled: return
        self.poll()
        self.enabled = enabled; self.accepting = False; self.error = ''
        self._reset('enabled' if enabled else 'disabled')
        self.logger.event('surface_visualization_changed', enabled=enabled, generation=self.generation)
        if enabled and self.thread is None:
            self.thread = threading.Thread(target=self._run, name='surface-appearance', daemon=True); self.thread.start()
        self._save_state()

    def observe(self, frame, components, valid=True, reference_key=0, source_age=0.):
        self.poll()
        if not self.enabled: return
        if not valid or source_age > self.settings['max_view_age_seconds']:
            if self.accepting: self._reset('input_unavailable_or_reviewing')
            self.accepting = False; return
        if reference_key != self.reference_key:
            self.reference_key = reference_key; self._reset('reviewed_masks_changed')
        self.accepting = True
        if frame.index == self.last_index: return
        if self.last_timestamp is not None and (frame.index < self.last_index or frame.timestamp < self.last_timestamp):
            self._reset('source_timeline_changed')
        if self.last_timestamp is not None and frame.timestamp-self.last_timestamp < self.settings['interval_seconds']: return
        self.last_index, self.last_timestamp = frame.index, frame.timestamp
        snapshot = freeze(frame, components)
        job = (self.generation, snapshot, time.monotonic()-max(0., source_age))
        try: self.jobs.put_nowait(job)
        except Full:
            try: self.jobs.get_nowait(); self.jobs.task_done()
            except Empty: pass
            self.jobs.put_nowait(job)

    def _run(self):
        generation = None; detector = None
        while not self.stop.is_set():
            try: incoming, snapshot, captured_at = self.jobs.get(timeout=.1)
            except Empty: continue
            if incoming != self.generation or not self.enabled:
                self.jobs.task_done(); continue
            if incoming != generation:
                generation = incoming; detector = SurfaceChangeDetector(self.settings)
            try:
                view, events = detector.process(snapshot)
                view = SurfaceView(view.frame, view.masks, view.components, min(view.published_at, captured_at))
                self.results.put((incoming, (view, events), None))
            except Exception as exc: self.results.put((incoming, None, f'{type(exc).__name__}: {exc}'))
            finally:self.jobs.task_done()

    def poll(self):
        while True:
            try: generation, result, error = self.results.get_nowait()
            except Empty: break
            if generation != self.generation or not self.enabled: continue
            self.error = error or ''; self.revision += 1
            if error:
                self.view = None; self.logger.event('surface_observation_error', error=error); continue
            view, events = result
            self.view = view
            for event in events:
                event = dict(event); kind = event.pop('kind'); self.event_number += 1
                if kind == 'surface_reference_created': self.reference_frame = event['frame_index']
                directory = f'surface_changes/generation_{generation:03d}'
                if 'mask' in event:
                    event['mask_reference'] = self.logger.save_mask(f'{directory}/change_{self.event_number:04d}.png', event.pop('mask'))
                evidence = event.pop('evidence', ())
                if evidence: event['temporal_observations'] = [self._save_snapshot(snapshot, generation) for snapshot in evidence]
                saved = self._save_snapshot(TrackedSnapshot(view.frame,view.components),generation)
                event.update(rgb_reference=saved['rgb_reference'],component_snapshot_kind=saved['component_snapshot_kind'])
                self.logger.event(kind, generation=generation, **event)
            self._save_state()

    def _save_snapshot(self, snapshot, generation):
        key = (generation, snapshot.frame.index)
        if key not in self.saved_frames:
            kind = f'surface_observation_g{generation:03d}_f{snapshot.frame.index:08d}'
            self.logger.save_components(snapshot.components,snapshot.frame.index,kind)
            rgb = self.logger.save_image(f'surface_changes/generation_{generation:03d}/frame_{snapshot.frame.index:08d}.png',snapshot.frame.image)
            self.saved_frames[key] = dict(frame_index=snapshot.frame.index,timestamp=snapshot.frame.timestamp,
                                         rgb_reference=rgb,component_snapshot_kind=kind)
        return dict(self.saved_frames[key])

    def _save_state(self):
        self.logger.state['surface_changes'] = self.state()
        self.logger.flush()

    def state(self):
        return dict(enabled=self.enabled, generation=self.generation,
            reference_frame=self.reference_frame,
            reference_policy='settled tracked appearance after enabling or mask review',
            visible_regions=len(self.view.masks) if self.view else 0,
            observation_frame=self.view.frame.index if self.view else None,
            error=self.error, settings=self.settings, meaning='Possible visible appearance change; no sampling recommendation or sensor interpretation')

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(3.)
            if self.thread.is_alive(): raise RuntimeError('Surface observation worker did not stop')
        self.poll(); self.view = None


def visible_surface_masks(image, view, components, max_age=SURFACE_DEFAULTS['max_view_age_seconds']):
    """Suppress stale/unmapped/occluded cues against the actual preview RGB."""
    if view is None or time.monotonic()-view.published_at > max_age or image.shape != view.frame.image.shape: return []
    current = {c.component_id:c for c in components}
    visible = []
    for key, mask in view.masks:
        component = current.get(key)
        if component is None or component.uncertain or component.tracking_status == 'LOST' or not component.area: continue
        if np.count_nonzero(mask & component.mask)/max(int(mask.sum()), 1) < .85: continue
        ys, xs = np.nonzero(mask)
        if not len(xs): continue
        box = slice(ys.min(), ys.max()+1), slice(xs.min(), xs.max()+1)
        # Cheap RGB evidence check, not flow or a new track. A new hand/camera
        # movement must not leave hatching painted on stale screen coordinates.
        first = cv2.cvtColor(cv2.resize(view.frame.image[box], (48,48)), cv2.COLOR_BGR2LAB).astype('float32')
        second = cv2.cvtColor(cv2.resize(image[box], (48,48)), cv2.COLOR_BGR2LAB).astype('float32')
        support = cv2.resize(mask[box].astype('uint8'), (48,48), interpolation=cv2.INTER_NEAREST).astype(bool)
        changed = np.linalg.norm(second-first, axis=2) > 24
        if np.mean(changed[support]) > .25: continue
        visible.append(mask & component.mask)
    return visible


def hatch_surfaces(image, masks):
    """Neutral, sparse texture. Existing result markers remain separate."""
    output = image.copy()
    if not masks: return output
    combined = np.logical_or.reduce(masks)
    yy, xx = np.indices(combined.shape)
    hatch = combined & ((xx+yy) % 12 < 2)
    output[hatch] = (output[hatch]*.45+np.array([48,48,48])*.55).astype('uint8')
    contours, _ = cv2.findContours(combined.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        for start in range(0, len(contour)-1, 12):
            segment = contour[start:start+6]
            cv2.polylines(output, [segment], False, (245,245,245), 3, cv2.LINE_AA)
            cv2.polylines(output, [segment], False, (60,60,60), 1, cv2.LINE_AA)
    return output
