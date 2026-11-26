"""Webcam study adapter; study, sensor and sampling controllers stay unchanged."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .camera_source import CameraSource
from .config import DEFAULTS
from .live_cutie import LiveCutieTracker, live_channels, load_live_config
from .live_tracking import AsyncTrackingWorker
from .mask_editor import MaskEditor
from .meal_visualization import segmentation_overlay
from .models import FoodComponent, Frame
from .proposal_selection import load_proposals
from .sampling import component_at
from .tracked_sampling import TrackedSamplingController
from .tracking_roi import FixedTrackingROI, b10_roi


class CameraRuntime:
    live_preview = True

    def __init__(self, scenario, sensor, logger, source=None, tracker_factory=None, live_config=None):
        self.config = deepcopy(live_config or load_live_config(scenario.get('camera_config', Path(__file__).resolve().parent.parent/'configs/live_camera.yaml')))
        self.config['camera'].update(scenario.get('camera_overrides', {}))
        if 'record_camera' in scenario: self.config['record_camera'] = scenario['record_camera']
        self.logger = logger
        logger.state['timestamp_definition'] = 'Live source seconds are elapsed monotonic capture time, independent of frame_index / requested FPS; wall events remain UTC'
        logger.state['coordinate_system'] = 'Full aspect-preserving camera tracking-view pixels, x right, y down; fixed ROI outputs restored before sampling. Native capture and view dimensions are in live_camera/metadata.json'
        self.directory = logger.path/'live_camera'
        self.directory.mkdir(parents=True, exist_ok=True)
        self.source = source or CameraSource(self.config['camera'])
        self.worker = AsyncTrackingWorker(self.source, tracker_factory or (lambda: LiveCutieTracker(self.config, self.roi)), self.directory/'tracking_timing.csv')
        self.sampler = TrackedSamplingController(sensor, logger, deepcopy(DEFAULTS['sampling']))
        self.labels = list(scenario['components'])
        self.frozen = None
        self.review_components = []
        self.editor = MaskEditor([])
        self.selected = 0
        self.review = False
        self.stage = 'POSITION MEAL'
        self.message = 'Position the meal, then Freeze setup. Define the fixed workspace and draw/review each food mask.'
        self.roi = deepcopy(self.config.get('roi'))
        self.roi_locked = False
        self.correction_number = 0
        self.observed_id = -1
        self.seen_result = None
        self.awaited_command = 0
        self.endpoints = {}
        self.warning = ''
        self.recorder = None
        self.closed = False
        try:
            self.source.start()
        except OSError as exc:
            self.message = str(exc) + '; use Reopen camera to retry.'
        self.worker.start()
        if self.config.get('record_camera', False):
            from .camera_recording import CameraRecorder
            self.recorder = CameraRecorder(self.source, self.directory/'recording').start()
        # No sample columns or log schema changes: camera details are sidecars.
        self._write_metadata()

    @property
    def frame(self):
        packet = self.source.latest()
        return packet.frame if packet else Frame(np.zeros((360, 640, 3), np.uint8), -1, 0.)

    @property
    def components(self):
        result = self.worker.latest()
        return list(result.components) if result else self.review_components

    @property
    def ready(self):
        return bool(self.worker.initialized and not self.review and self.stage == 'TRACKING'
                    and self.source.healthy and not self.worker.error)

    def _require_camera(self):
        if not self.source.healthy:
            raise ValueError(self.source.error or 'Camera frames are unavailable/stale; check the connection and Reopen camera')
        return self.source.latest()

    def freeze_setup(self):
        if self.sampler.pending: raise ValueError('Confirm or cancel the active sample before editing tracking masks')
        if self.stage in {'INITIALIZING', 'CORRECTING'}: raise ValueError('Wait for the tracking command to complete')
        stable = self.worker.request_pause()
        if self.worker.initialized:
            if not stable:
                self.stage = 'FREEZING CORRECTION'
                self.message = 'Waiting for the current tracking step to finish before freezing its exact RGB/masks. Camera preview remains live.'
                return
            result = self.worker.latest()
            self.frozen = result.packet  # Corrections belong to this exact predicted RGB.
            self.review_components = [c.copy() for c in result.components]
            self.stage = 'CORRECTION REVIEW'
        else:
            self.frozen = self._require_camera()
            self.review_components = [FoodComponent(f'component_{i+1:02d}', label,
                np.zeros(self.frozen.frame.image.shape[:2], bool), tracking_status='UNINITIALIZED') for i, label in enumerate(self.labels)]
            self.stage = 'INITIAL MASK REVIEW'
            if self.roi is None:
                shape = self.frozen.frame.image.shape[:2]
                workspace = self.config.get('workspace_xywh') or [0, 0, shape[1], shape[0]]
                self.roi = b10_roi(workspace, shape)
            FixedTrackingROI.from_config(self.roi, self.frozen.frame.image.shape[:2])
            self.logger.save_image('live_camera/setup/initial_frame.png', self.frozen.frame.image)
        self.review = True
        self.editor = MaskEditor(self.review_components)
        self.selected = 0
        self.message = 'TAB selects food; C replaces, B appends; click polygon vertices, ENTER commits; A accepts the complete reviewed state.'

    def define_workspace(self, xywh):
        if self.roi_locked: raise ValueError('ROI is fixed for the entire trial; prepare a new trial to change it')
        if not self.frozen or not self.review: raise ValueError('Freeze setup before defining the workspace')
        self.roi = b10_roi(xywh, self.frozen.frame.image.shape[:2])
        self.config['workspace_xywh'] = list(xywh)
        self.message = f'Fixed B_10 ROI: {self.roi}. Check it covers all movement and masks.'
        self._write_metadata()

    def load_masks(self, directory):
        if not self.review or not self.frozen: raise ValueError('Freeze a frame before loading reviewed masks')
        directory = Path(directory)
        reference = cv2.imread(str(directory/'initial_frame.png'))
        if reference is None or not np.array_equal(reference, self.frozen.frame.image):
            raise ValueError('Saved mask RGB must exactly match this frozen full-view frame; draw masks for a new live meal')
        components = load_proposals(directory)
        if [(c.component_id, c.label) for c in sorted(components, key=lambda c:c.component_id)] != [(c.component_id, c.label) for c in self.review_components]:
            raise ValueError('Loaded semantic IDs/labels differ from this study scenario')
        if any(c.mask.shape != self.frozen.frame.image.shape[:2] for c in components):
            raise ValueError('Loaded masks must use full tracking-view coordinates')
        self.review_components = components

    def accept_masks(self):
        if not self.review or self.editor.active: raise ValueError('Finish the polygon and review all masks first')
        ordered, _ = live_channels(self.review_components, allow_empty=self.worker.initialized)
        roi = FixedTrackingROI.from_config(self.roi, self.frozen.frame.image.shape[:2])
        if roi is None: raise ValueError('The live candidate requires a fixed setup ROI')
        if any(roi.mask_to_local(c.mask).sum() != c.area for c in ordered):
            raise ValueError('A reviewed mask leaves the fixed ROI')
        for c in ordered:
            c.uncertain = not bool(c.area); c.confidence = 1. if c.area else 0.; c.tracking_status = 'TRACKING' if c.area else 'LOST'
        correction = self.worker.initialized
        kind = 'correct' if correction else 'initialize'
        name = f'correction_{self.correction_number+1:03d}' if correction else 'setup'
        self.logger.save_image(f'live_camera/{name}/initial_frame.png', self.frozen.frame.image)
        self.logger.save_components(ordered, self.frozen.frame.index, f'live_{name}')
        review = dict(accepted=True, packet=self.frozen.metadata(), roi=self.roi,
                      reviewed_at_wall_time=time.time(), coordinate_frame='full tracking-view pixels',
                      masks=[dict(component_id=c.component_id, label=c.label,
                          sha256=hashlib.sha256(c.mask.tobytes()).hexdigest()) for c in ordered])
        self.logger._json(self.directory/name/'review.json', review)
        self.awaited_command = self.worker.completed_commands+1
        self.worker.submit(kind, self.frozen, ordered)
        self.correction_number += int(correction)
        self.roi_locked = True
        self.stage = 'CORRECTING' if correction else 'INITIALIZING'
        self.message = 'Applying reviewed masks in the tracking worker; camera preview remains live.'
        self._write_metadata()

    def tick(self):
        if self.stage == 'FREEZING CORRECTION' and not self.worker.in_flight:
            self.freeze_setup()
        result = self.worker.latest()
        if self.worker.error:
            self.message = self.worker.error
        if self.stage in {'INITIALIZING', 'CORRECTING'} and result is not None:
            # A propagation already in flight before correction was submitted is
            # not the correction acknowledgment. Wait for the explicit command.
            if self.worker.completed_commands >= self.awaited_command:
                self.review = False
                self.frozen = None
                self.stage = 'TRACKING'
                self.message = 'Live tracking active. SPACE captures BEFORE; ENTER captures AFTER. E freezes a permanent correction.'
                self._write_metadata()
        self.seen_result = result
        packet = self.source.latest()
        if packet and packet.frame.index != self.observed_id and result and self.source.healthy:
            self.observed_id = packet.frame.index
            # Existing controller handles nonconsecutive camera observations by
            # clearing its persistence window. Never invent intervening frames.
            self.sampler.observe(packet.frame, list(result.components))

    def _endpoint(self, kind):
        if not self.ready: raise ValueError('Connect the camera and accept initialization/correction before sampling')
        result = self.worker.latest()
        # Read the result first so its source can never be newer than the RGB
        # endpoint selected immediately afterwards.
        packet = self._require_camera()
        stale = not result.fresh(self.config.get('stale_seconds', 1.))
        self.warning = ('TRACKING STALE: endpoint uses the recorded older mask state. Researcher must review; wait for a fresh result before capturing if needed.' if stale else '')
        number = self.sampler.pending.sample_id if self.sampler.pending else len(self.sampler.samples)+1
        reference = self.logger.save_image(f'live_camera/samples/sample_{number:03d}_{kind}_tracking_rgb.png', result.packet.frame.image)
        metadata = dict(camera_frame=packet.metadata(), tracking=result.metadata(), tracking_rgb_reference=reference,
                        stale=stale, stale_threshold_seconds=self.config.get('stale_seconds', 1.),
                        notice='RGB endpoint is the latest camera frame; masks belong to the explicitly recorded tracking source frame')
        self.logger._json(self.directory/'samples'/f'sample_{number:03d}_{kind}.json', metadata)
        self.logger.event('live_camera_endpoint', sample_id=number, endpoint=kind, **metadata)
        self.endpoints[kind] = metadata
        self.message = self.warning or f'{kind.upper()} captured with an associated fresh tracking state.'
        return packet.frame, list(result.components)

    def start(self):
        if self.sampler.pending: raise ValueError('A sample is already active')
        self.endpoints = {}
        frame, components = self._endpoint('before')
        return self.sampler.start(frame, components)

    def complete(self):
        if self.sampler.state != 'SAMPLING_STARTED': raise ValueError('Start a sample before capturing AFTER')
        frame, components = self._endpoint('after')
        result = self.sampler.complete(frame, components)
        result.metadata['live_camera'] = deepcopy(self.endpoints)
        for kind, endpoint in self.endpoints.items():
            if endpoint['stale']: result.metadata['warnings'].append(f'{kind.upper()}: live tracking state exceeded freshness threshold')
        self._write_metadata()
        return result

    def pause(self): self.worker.request_pause()

    def key(self, key):
        if key in {ord('q'), ord('r'), 27}: raise ValueError('Use study controls to cancel a sample/trial')
        if key in {ord('f'), ord('e')}:
            return self.freeze_setup()
        if key == ord('p') and self.worker.initialized and not self.review:
            if self.worker.paused.is_set(): self.worker.paused.clear()
            else: self.worker.request_pause()
            return
        if not self.review: raise ValueError('Freeze setup (F) or a correction (E) before editing masks')
        if self.stage in {'INITIALIZING', 'CORRECTING'}: raise ValueError('Wait for tracking initialization/correction')
        if key == 9:
            self.selected = (self.selected+1) % len(self.review_components)
        elif key in {ord('c'), ord('b')}:
            c = self.review_components[self.selected]
            self.editor.begin('replace' if key == ord('c') else 'append', c.component_id, c.label, self.review_components)
        elif key in {10, 13} and self.editor.active:
            self.editor.commit(self.review_components, self.frozen.frame.image.shape[:2], self.logger, self.frozen.frame.index)
        elif key == ord('x'): self.editor.cancel()
        elif key == ord('a'): self.accept_masks()
        else: raise ValueError('Live mask review: TAB, C/B, click vertices, ENTER, X, A')

    def mouse(self, x, y):
        if not self.review or not self.editor.active: raise ValueError('Start a C/B polygon before clicking')
        h, w = self.frozen.frame.image.shape[:2]
        if not 0 <= x < w or not 0 <= y < h: raise ValueError('Click inside the full-view image')
        self.editor.vertices.append((x, y))

    def research_position(self, x, y): return x, y

    def manual(self, x, y):
        p = self.sampler.pending
        if not p or not p.after: raise ValueError('Capture AFTER before manual association')
        component, _ = component_at(p.after.components, x, y)
        if component is None: raise ValueError('Click within exactly one captured AFTER component')
        return self.sampler.manual_select(component.component_id, (x, y))

    def research_image(self):
        p = self.sampler.pending
        if p and p.after:
            frame, components = p.after.frame, p.after.components
        elif self.review and self.frozen:
            frame, components = self.frozen.frame, self.review_components
        else:
            result = self.worker.latest()
            components = list(result.components) if result else []
            frame = self.frame
        image = segmentation_overlay(frame, components)
        if self.roi:
            r = self.roi
            cv2.rectangle(image, (r['x'], r['y']), (r['x']+r['width']-1, r['y']+r['height']-1), (0, 210, 255), 1)
        if self.editor.vertices:
            cv2.polylines(image, [np.array(self.editor.vertices, np.int32)], False, (255, 255, 255), 1)
        return image

    def diagnostics(self):
        return dict(camera=self.source.metadata(), tracking=self.worker.diagnostics(self.config.get('stale_seconds', 1.)),
                    stage=self.stage, roi=self.roi, roi_locked=self.roi_locked,
                    selected_component=self.review_components[self.selected].label if self.review_components else None,
                    sampling_state=self.sampler.state, warning=self.warning,
                    recording=self.recorder.metadata() if self.recorder else {'enabled': False})

    def _write_metadata(self):
        self.config['roi'] = deepcopy(self.roi)
        self.logger._json(self.directory/'config.json', self.config)
        if self.worker.tracker_metadata:
            self.logger._json(self.directory/'tracker.json', self.worker.tracker_metadata)
        self.logger._json(self.directory/'metadata.json', dict(config=self.config, **self.diagnostics(),
            tracker_backend='cutie_small', max_internal_size=288,
            coordinate_frame='full aspect-preserving camera tracking view; ROI masks restored by FixedTrackingROI',
            timestamp_definition='elapsed monotonic capture time; camera and tracker source IDs are recorded separately'))

    def reopen(self):
        self.worker.request_pause()
        self.source.reopen()
        self.message = 'Camera reopened. Verify its pose/ROI; E freezes a correction if it moved, P resumes tracking.'
        self._write_metadata()

    def close(self):
        if self.closed: return
        self.closed = True
        errors = []
        for close in (self.worker.close, self.recorder.close if self.recorder else lambda:None, self.source.close):
            try: close()
            except Exception as exc: errors.append(str(exc))
        self.sampler.abort_pending('Study camera runtime closed')
        self._write_metadata()
        self.logger.close('study_runtime_closed')
        if errors: raise OSError('; '.join(errors))
