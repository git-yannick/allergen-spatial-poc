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
from .models import FoodComponent, Frame
from .proposal_selection import load_proposals
from .sampling import component_at
from .tracked_sampling import TrackedSamplingController
from .tracking_roi import FixedTrackingROI, b10_roi
from .food_initialization import FrozenFoodDetector, map_proposals, reviewed_overlay, REVIEW_COLORS


class CameraRuntime:
    live_preview = True

    def __init__(self, scenario, sensor, logger, source=None, tracker_factory=None, live_config=None, initializer_factory=None):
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
        self.food_detector = FrozenFoodDetector(scenario, initializer_factory)
        self.detection = dict(state='NOT_STARTED', error='', labels=[])
        self.automatic_masks = {}
        self.mask_reviewed = {}
        self.proposal_revision = 0
        self.reference_revision = 0
        self.detection_reference_revision = None
        self.redetect_requested = False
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
        if self.food_detector.busy or self.stage in {'INITIALIZING', 'CORRECTING'}: raise ValueError('Wait for the current detection/tracking command to complete')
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
            self._freeze_initial_reference(self._require_camera())
            return
        self.review = True
        self.editor = MaskEditor(self.review_components)
        self.selected = 0
        self.mask_reviewed = {c.component_id:False for c in self.review_components}
        self.message = 'Detect Food Components to propose regions, then review each food. Missing regions can be drawn manually.'

    def _freeze_initial_reference(self, packet):
        shape=packet.frame.image.shape[:2]
        roi=self.roi
        if roi is None:
            workspace=self.config.get('workspace_xywh') or [0,0,shape[1],shape[0]]
            roi=b10_roi(workspace,shape)
        FixedTrackingROI.from_config(roi,shape)
        self.roi=roi;self.frozen=packet;self.reference_revision+=1
        self.automatic_masks={};self.mask_reviewed={};self.redetect_requested=False
        self.review_components=[FoodComponent(f'component_{i+1:02d}',label,np.zeros(shape,bool),
            tracking_status='UNINITIALIZED') for i,label in enumerate(self.labels)]
        self.mask_reviewed={c.component_id:False for c in self.review_components}
        self.review=True;self.editor=MaskEditor(self.review_components);self.selected=0
        self.stage='INITIAL MASK REVIEW'
        self.detection=dict(state='NOT_STARTED',error='',labels=[],reference_revision=self.reference_revision,
            reference_frame_index=packet.frame.index)
        reference=f'live_camera/setup/references/reference_{self.reference_revision:03d}/initial_frame.png'
        self.logger.save_image(reference,packet.frame.image)
        self.logger.save_image('live_camera/setup/initial_frame.png',packet.frame.image)
        self.logger.event('food_initialization_reference',reference_revision=self.reference_revision,
            frame_index=packet.frame.index,reference=reference,packet=packet.metadata())
        self.message='Detect Food Components to propose regions, then review each food. Missing regions can be drawn manually.'

    def restart_food_detection(self):
        """Explicit fresh-frame restart, with a single serial detection worker."""
        if self.worker.initialized or self.stage in {'INITIALIZING','CORRECTING','FREEZING CORRECTION'}:
            raise ValueError('Restart food detection before tracking starts; use mask corrections during tracking')
        if self.sampler.pending:raise ValueError('Finish or cancel the active sample first')
        packet=self._require_camera()
        if packet is None:raise ValueError('Wait for a camera frame before detecting again')
        if self.frozen and (packet.frame.index<=self.frozen.frame.index or packet.frame.timestamp<=self.frozen.frame.timestamp):
            raise ValueError('Wait for a newer camera frame before detecting again')
        previous=self.frozen.frame.index if self.frozen else None
        busy=self.food_detector.busy
        self.worker.request_pause()
        self._freeze_initial_reference(packet)
        self.logger.event('food_detection_restarted',previous_frame_index=previous,frame_index=packet.frame.index,
            reference_revision=self.reference_revision,previous_detection_running=busy)
        if busy:
            self.redetect_requested=True;self.stage='DETECTING FOOD'
            self.detection.update(state='RESTARTING',labels=list(self.labels))
            self.message='New frame frozen. Waiting for the previous detection to finish; its result will be discarded.'
        else:self.detect_foods()

    def detect_foods(self, component_id=None):
        if self.worker.initialized: raise ValueError('Automatic detection is for initial setup only; use the existing mask correction tools during tracking')
        if not self.review or not self.frozen: raise ValueError('Prepare masks by freezing a clear meal frame first')
        if self.editor.active: raise ValueError('Save or cancel the current drawing first')
        labels=self.labels
        if component_id is not None:
            component=next((c for c in self.review_components if c.component_id==component_id),None)
            if component is None: raise ValueError('Select a food from this scenario')
            labels=[component.label]
        self.food_detector.start(self.frozen.frame,labels)
        self.detection_reference_revision=self.reference_revision
        self.detection=dict(state='DETECTING',error='',labels=list(labels),reference_revision=self.reference_revision,
            reference_frame_index=self.frozen.frame.index)
        self.stage='DETECTING FOOD'
        self.message='Detecting food regions. Camera capture continues; review the proposals when ready.'
        self.logger.event('food_detection_requested',labels=list(labels),frame_index=self.frozen.frame.index)

    def _apply_food_detection(self):
        result=self.food_detector.take()
        if result is None:return
        if self.detection_reference_revision!=self.reference_revision:
            self.logger.event('food_detection_result_discarded',reference_revision=self.detection_reference_revision,
                current_reference_revision=self.reference_revision,reason='A new frozen reference superseded this detection')
            if self.redetect_requested:
                self.redetect_requested=False;self.detect_foods()
            return
        self.stage='INITIAL MASK REVIEW'
        if not result['error']:
            try:proposed,report=map_proposals(result['proposals'],self.labels,self.frozen.frame.image.shape[:2])
            except Exception as exc:result['error']=f'{type(exc).__name__}: {exc}'
        if result['error']:
            self.detection=dict(state='FAILED',labels=result['labels'],error=result['error'],
                reference_revision=self.reference_revision,reference_frame_index=self.frozen.frame.index)
            self.message='Food detection could not finish. Retry detection or draw only the missing food regions manually.'
            self.logger.event('food_detection_failed',**self.detection)
            return
        for i,component in enumerate(proposed):
            if component.label in result['labels']:
                self.review_components[i]=component
                self.automatic_masks[component.component_id]=component.mask.copy()
                self.mask_reviewed[component.component_id]=False
        self.proposal_revision+=1
        directory=self.directory/'proposals'/f'round_{self.proposal_revision:03d}'
        from .benchmarking.visualization import save_predictions
        from .benchmarking.metrics import semantic_union
        save_predictions(directory,result['proposals'],semantic_union(result['proposals'],self.frozen.frame.image.shape[:2]))
        self.logger.save_image(str((directory/'initial_frame.png').relative_to(self.logger.path)),self.frozen.frame.image)
        self.logger._json(directory/'proposal_selection.json',report)
        self.detection=dict(state='REVIEW',error='',labels=result['labels'],model=result['model'],proposal_directory=str(directory),
            reference_revision=self.reference_revision,reference_frame_index=self.frozen.frame.index)
        self.logger.save_components(self.review_components,self.frozen.frame.index,'automatic_live_proposals')
        self.logger.event('food_masks_proposed',frame_index=self.frozen.frame.index,model=result['model'],selection=report)
        missing=[c.label for c in self.review_components if not c.area]
        self.message=('Mask missing: '+', '.join(missing)+'. Draw only the missing regions manually; keep the other proposals.') if missing else 'Review each proposed food region, then accept the masks to start tracking.'

    def edit_component(self, component_id, mode='replace'):
        if not self.review or self.food_detector.busy: raise ValueError('Freeze the frame and wait for food detection before editing')
        if mode not in {'replace','append','subtract'}: raise ValueError('Choose Edit, Add region or Remove area')
        ids=[c.component_id for c in self.review_components]
        if component_id not in ids: raise ValueError('Select a food from this scenario')
        if self.editor.active: raise ValueError('Save or cancel the current drawing first')
        self.selected=ids.index(component_id)
        self.key(ord({'replace':'c','append':'b','subtract':'s'}[mode]))

    def review_masks(self, component_id=None):
        if not self.review or self.editor.active or self.food_detector.busy: raise ValueError('Finish detection/drawing before accepting food regions')
        components=[c for c in self.review_components if component_id is None or c.component_id==component_id]
        if not components or any(not c.area for c in components): raise ValueError('Draw the missing food region before accepting it')
        for c in components:self.mask_reviewed[c.component_id]=True
        self.message='Food regions accepted. Start tracking when the whole meal has been reviewed.'

    def initialization_state(self):
        components=self.review_components if self.review else self.components
        return dict(detection=deepcopy(self.detection),reference=dict(revision=self.reference_revision,
            frame_index=self.frozen.frame.index,timestamp=self.frozen.frame.timestamp) if self.frozen else None,foods=[dict(id=c.component_id,label=c.label,
            color=REVIEW_COLORS[i%len(REVIEW_COLORS)],present=bool(c.area),accepted=self.mask_reviewed.get(c.component_id,False),
            region_count=cv2.connectedComponents(c.mask.astype('uint8'))[0]-1 if self.review else None,
            status='Missing' if not c.area else 'Accepted' if self.mask_reviewed.get(c.component_id) else
                'Needs review' if c.uncertain else 'Drawn',reason=c.reason)
            for i,c in enumerate(components)],selected_id=self.review_components[self.selected].component_id if self.review_components else None)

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
        if self.food_detector.busy: raise ValueError('Wait for food detection before accepting masks')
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
        automatic=any(mask.any() for mask in self.automatic_masks.values())
        corrected=any(c.component_id not in self.automatic_masks or not np.array_equal(c.mask,self.automatic_masks[c.component_id]) for c in ordered)
        initialization_source='automatic_corrected' if automatic and corrected else 'automatic' if automatic else 'manual'
        self.mask_reviewed={c.component_id:True for c in ordered}
        review = dict(accepted=True, packet=self.frozen.metadata(), roi=self.roi,mask_initialization_source=initialization_source,
                      initialization=deepcopy(self.detection),
                      reviewed_at_wall_time=time.time(), coordinate_frame='full tracking-view pixels',
                      masks=[dict(component_id=c.component_id, label=c.label,
                          sha256=hashlib.sha256(c.mask.tobytes()).hexdigest()) for c in ordered])
        self.logger._json(self.directory/name/'review.json', review)
        self.food_detector.release()
        self.awaited_command = self.worker.completed_commands+1
        self.worker.submit(kind, self.frozen, ordered)
        self.correction_number += int(correction)
        self.roi_locked = True
        self.stage = 'CORRECTING' if correction else 'INITIALIZING'
        self.message = 'Applying reviewed masks in the tracking worker; camera preview remains live.'
        self._write_metadata()

    def tick(self):
        if self.food_detector.busy:self._apply_food_detection()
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
        if result and result.packet.frame.index != self.observed_id and self.source.healthy:
            self.observed_id = result.packet.frame.index
            # Camera IDs naturally skip at the lower tracking rate. Retain real
            # tracked observations, with the RGB that actually owns each mask.
            self.sampler.observe(result.packet.frame, list(result.components), allow_frame_gaps=True)

    def _endpoint(self, kind):
        if not self.ready: raise ValueError('Connect the camera and accept initialization/correction before sampling')
        result = self.worker.latest()
        # Read the result first so its source can never be newer than the RGB
        # endpoint selected immediately afterwards.
        packet = self._require_camera()
        if kind == 'after' and self.sampler.pending and result.packet.frame.index <= self.sampler.pending.before.frame.index:
            raise ValueError('Wait for a newer tracking result before Finish Sample. Resume tracking if it is paused.')
        stale = not result.fresh(self.config.get('stale_seconds', 1.))
        self.warning = ('TRACKING STALE: endpoint uses the recorded older mask state. Researcher must review; wait for a fresh result before capturing if needed.' if stale else '')
        number = self.sampler.pending.sample_id if self.sampler.pending else len(self.sampler.samples)+1
        reference = self.logger.save_image(f'live_camera/samples/sample_{number:03d}_{kind}_tracking_rgb.png', result.packet.frame.image)
        metadata = dict(camera_frame=packet.metadata(), tracking=result.metadata(), tracking_rgb_reference=reference,
                        analysis_frame=result.packet.metadata(), analysis_rgb_mask_synchronized=True,
                        stale=stale, stale_threshold_seconds=self.config.get('stale_seconds', 1.),
                        notice='Analysis RGB and masks share the tracking source frame; camera_frame records the button-time live capture')
        self.logger._json(self.directory/'samples'/f'sample_{number:03d}_{kind}.json', metadata)
        self.logger.event('live_camera_endpoint', sample_id=number, endpoint=kind, **metadata)
        self.endpoints[kind] = metadata
        self.message = self.warning or f'{kind.upper()} captured with an associated fresh tracking state.'
        return result.packet.frame, list(result.components)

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
        if any(endpoint['stale'] for endpoint in self.endpoints.values()):
            result.status = 'AMBIGUOUS'; result.component_id = None
            self.sampler.pending.selected_region_index = None
            result.metadata.update(food_status='UNASSIGNED', location_status='UNAVAILABLE', decision_reason='stale_live_endpoint')
            result.metadata.setdefault('blocking_warnings', []).append('Live endpoint tracking exceeded freshness threshold')
            self.sampler._debug(); self.sampler._sync()
        self.logger.event('live_sample_endpoint_quality', sample_id=self.sampler.pending.sample_id,
                          detection_status=result.status, metadata=deepcopy(result.metadata['live_camera']),
                          blocking_warnings=result.metadata.get('blocking_warnings', []))
        self._write_metadata()
        return result

    def pause(self): self.worker.request_pause()

    def key(self, key):
        if self.food_detector.busy: raise ValueError('Food detection is running; please wait before editing')
        if key in {ord('q'), ord('r'), 27}: raise ValueError('Use study controls to cancel a sample/trial')
        if key in {ord('i'),ord('k')}:
            raise ValueError('Live CUTIE does not use SAM2 point prompts. Freeze the frame, select a component, then use C/B/S polygons and A to accept.')
        if key == ord('.'):
            raise ValueError('Step applies to recorded video. Live CUTIE reads the latest camera frame; initialize masks, then P pauses/resumes tracking.')
        if key == ord('e') and self.review:
            self.message='Editing the existing frozen frame. TAB selects food; C replaces, B adds or S removes an area; ENTER commits and A accepts.'
            return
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
            self.message=f'Selected {self.review_components[self.selected].label}. C replaces, B adds or S removes an area.'
        elif key in {ord('c'), ord('b'), ord('s')}:
            c = self.review_components[self.selected]
            mode={ord('c'):'replace',ord('b'):'append',ord('s'):'subtract'}[key]
            self.editor.begin(mode, c.component_id, c.label, self.review_components)
            self.message=(f'Removing from {c.label}: outline the unwanted area with at least three points, then Save removal. Other foods are preserved; X cancels.'
                          if mode=='subtract' else f'Drawing {c.label}: click at least three vertices, ENTER commits; X cancels.')
        elif key in {10, 13} and self.editor.active:
            target=self.editor.target_id
            removing=self.editor.mode=='subtract'
            self.editor.commit(self.review_components, self.frozen.frame.image.shape[:2], self.logger, self.frozen.frame.index)
            self.mask_reviewed[target]=False
            self.message=('Area removed. Review the remaining mask; draw or redetect it if no area remains.' if removing else
                          'Polygon saved. TAB selects the next food; complete every initial mask, then A accepts.')
        elif key == ord('x'):
            self.editor.cancel();self.message='Polygon cancelled; previously committed masks are preserved.'
        elif key == ord('a'): self.accept_masks()
        else: raise ValueError('Live mask review: TAB, C/B/S, click vertices, ENTER, X, A')

    def mouse(self, x, y):
        if not self.review or not self.editor.active: raise ValueError('Choose Edit, Add region or Remove area before clicking')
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

    def research_image(self, surfaces=None):
        p = self.sampler.pending
        if p and p.after:
            frame, components = p.after.frame, p.after.components
        elif self.review and self.frozen:
            frame, components = self.frozen.frame, self.review_components
        else:
            result = self.worker.latest()
            components = list(result.components) if result else []
            frame = self.frame
            if surfaces is not None:
                from .surface_changes import hatch_surfaces, visible_surface_masks
                frame = Frame(hatch_surfaces(frame.image, visible_surface_masks(frame.image,surfaces,components)),frame.index,frame.timestamp)
        # Normal researcher images identify foods by name; internal object IDs
        # remain available in Advanced / Diagnostics rather than on the meal.
        image = reviewed_overlay(frame, components)
        if self.sampler.pending and self.sampler.pending.after:
            review=self.sampler.pending.analysis.metadata.get('researcher_review',{}) if self.sampler.pending.analysis else {}
            point=review.get('final_position')
            if point:
                cv2.circle(image,tuple(point),9,(210,120,155),2,cv2.LINE_AA)
                cv2.drawMarker(image,tuple(point),(245,245,245),cv2.MARKER_CROSS,12,1)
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
        for close in (self.worker.close, self.food_detector.close, self.recorder.close if self.recorder else lambda:None, self.source.close):
            try: close()
            except Exception as exc: errors.append(str(exc))
        self.sampler.abort_pending('Study camera runtime closed')
        self._write_metadata()
        self.logger.close('study_runtime_closed')
        if errors: raise OSError('; '.join(errors))
