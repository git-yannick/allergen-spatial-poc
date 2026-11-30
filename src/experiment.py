"""Study/session orchestration around the existing sample controller and logger."""
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time
import uuid

import yaml

from .config import DEFAULTS
from .local_ground_truth import AUDIT_FIELDS
from .data_logger import TrialLogger, utc_now
from .sensor_simulation import ConfigurableSensorSimulator, RESULTS


WORDING = {
    'title': 'Meal sampling', 'target': 'Target allergen',
    'start': 'Start sample', 'finish': 'Finish sampling',
    'decision': 'Would you eat this meal?', 'eat': 'Eat', 'do_not_eat': 'Do not eat',
    'confidence': 'How confident are you that this decision is correct?',
    'submit': 'Submit confidence', 'complete': 'Trial complete. Please wait.',
    'waiting': 'Please wait for the researcher.', 'sampling': 'Sampling in progress.',
    'available': 'Sampling available', 'notice': 'Sensor results are simulated.',
    'sample': 'Sample', 'history': 'Sample history', 'latest': 'Latest result',
    'meal': 'Current meal', 'confidence_range': '0–100%',
    'NEGATIVE': 'Negative', 'POSITIVE': 'Positive', 'INVALID': 'Invalid',
}
DECISIONS = {'EAT', 'DO_NOT_EAT'}


def identifier(value, name):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', value):
        raise ValueError(f'{name} must contain 1–80 letters, digits, underscores or hyphens')
    return value


def load_study(path):
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict): raise ValueError('Study configuration must be a mapping')
    config = deepcopy(raw)
    config['config_path'] = str(path)
    config['config_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    config['output_dir'] = str((path.parent/config.get('output_dir', '../results/study')).resolve())
    config['wording'] = {**WORDING, **config.get('wording', {})}
    if type(config.get('surface_changes_enabled', False)) is not bool:
        raise ValueError('surface_changes_enabled must be boolean')
    if any(not isinstance(v, str) or not v.strip() for v in config['wording'].values()):
        raise ValueError('Participant wording must contain nonempty strings')
    scenarios = config.get('scenarios')
    if not isinstance(scenarios, dict) or not scenarios: raise ValueError('Define scenarios')
    for key, scenario in scenarios.items():
        identifier(key, 'scenario_id')
        if not isinstance(scenario, dict): raise ValueError('Each scenario must be a mapping')
        if 'ground_truth' in scenario:
            from .local_ground_truth import validate_truth
            validate_truth(scenario['ground_truth'],scenario.get('components',[]))
        if not isinstance(scenario.get('target_allergen'), str) or not scenario['target_allergen'].strip():
            raise ValueError('Each scenario needs a target_allergen')
        if not isinstance(scenario.get('components'), list) or not scenario['components'] or any(not isinstance(x,str) or not x for x in scenario['components']):
            raise ValueError('Each scenario needs component labels')
        if scenario.get('ground_truth_decision') not in DECISIONS:
            raise ValueError('ground_truth_decision must be EAT or DO_NOT_EAT')
        sequence = scenario.get('sensor_sequence')
        if not isinstance(sequence, list) or any(x not in RESULTS for x in sequence):
            raise ValueError('sensor_sequence must be a list of NEGATIVE/POSITIVE/INVALID')
        if scenario.get('exhausted_result', 'INVALID') not in RESULTS: raise ValueError('Invalid exhausted_result')
        if scenario.get('sensor_mode', 'predefined') not in {'predefined', 'random'}: raise ValueError('Invalid sensor_mode')
        for name in ('tracking_config', 'initial_masks', 'image', 'camera_config', 'initialization_config'):
            if scenario.get(name): scenario[name] = str((path.parent/scenario[name]).resolve())
        for point in scenario.get('dry_run_positions', []):
            if not isinstance(point, list) or len(point)!=2 or any(type(v) is not int or v<0 for v in point):
                raise ValueError('dry_run_positions must contain nonnegative integer [x,y] pairs')
        if scenario.get('image'):
            boxes=scenario.get('dry_run_boxes',[])
            if len(boxes)!=len(scenario['components']):raise ValueError('Custom dry-run image needs one dry_run_box per component')
            for box in boxes:
                if (not isinstance(box,list) or len(box)!=4 or any(type(v)is not int or v<0 for v in box)
                        or box[2]<=box[0] or box[3]<=box[1]):raise ValueError('dry_run_boxes must be nonempty [x0,y0,x1,y1] rectangles')
    validate_order(config.get('order'), scenarios)
    for order in config.get('participant_orders', {}).values(): validate_order(order, scenarios)
    return config


def validate_order(order, scenarios):
    if not isinstance(order, list) or not order: raise ValueError('Define a nonempty trial order')
    for row in order:
        if not isinstance(row, dict) or row.get('condition') not in {'A', 'B'} or row.get('scenario_id') not in scenarios:
            raise ValueError('Each order entry needs condition A/B and an existing scenario_id')


def scenario_sensor(scenario):
    if scenario.get('ground_truth',{}).get('mode') in {'local_2d','subregion_2d'}:
        from .sensor_simulation import FoodRegionSensorSimulator
        truth={label:dict(allergen_present=False) for label in scenario['components']}
        return FoodRegionSensorSimulator(truth,scenario['target_allergen'],scenario.get('seed',7),
            scenario.get('sensor_plan'),ground_truth=scenario['ground_truth'])
    if scenario.get('food_truth') is not None:
        from .sensor_simulation import FoodRegionSensorSimulator
        return FoodRegionSensorSimulator(scenario['food_truth'],scenario['target_allergen'],scenario.get('seed',7),scenario.get('sensor_plan'))
    # A single wildcard cursor gives an identical chronological sequence regardless
    # of which component vision/researcher associates with the sample.
    config = deepcopy(DEFAULTS['sensor'])
    config.update(mode=scenario.get('sensor_mode', 'predefined'), seed=scenario.get('seed', 7),
                  sequences={'*': list(scenario['sensor_sequence'])},
                  exhausted_result=scenario.get('exhausted_result', 'INVALID'))
    return ConfigurableSensorSimulator(config)


@dataclass
class FinalDecision:
    final_decision: str
    ground_truth_decision: str
    decision_correct: int
    confidence_percent: float
    confidence: float
    brier_score: float
    recorded_at: str


@dataclass
class Trial:
    trial_id: str
    scenario_id: str
    condition: str
    target_allergen: str
    scenario: dict
    order_index: int
    mode: str
    phase: str = 'PREPARING'
    start_time: str | None = None
    stop_time: str | None = None
    sampling_duration: float | None = None
    trial_duration: float | None = None
    final_decision: str | None = None
    final: dict | None = None
    sample_timings: dict = field(default_factory=dict)
    surface_changes_enabled: bool = False


@dataclass
class ExperimentSession:
    participant_id: str
    session_id: str
    timestamp: str
    order: list
    mode: str
    config: dict
    software_version: str
    software_source_sha256: str = ''
    researcher_notes: str = ''
    trials: list = field(default_factory=list)
    next_order_index: int = 0
    status: str = 'active'
    schema_version: int = 1


class StudySession:
    """One writer; each trial reuses TrialLogger and TrackedSamplingController."""
    def __init__(self, config, participant_id, mode='dry-run', output=None, session_id=None,
                 order=None, notes='', runtime_factory=None, clock=time.monotonic):
        from .experiment_runtime import create_runtime
        if mode not in {'dry-run', 'live', 'webcam'}: raise ValueError('mode must be dry-run, live (recorded video), or webcam')
        participant_id = identifier(participant_id, 'participant_id')
        session_id = identifier(session_id or f'session_{uuid.uuid4().hex[:12]}', 'session_id')
        order = deepcopy(order or config.get('participant_orders', {}).get(participant_id, config['order']))
        validate_order(order, config['scenarios'])
        self.path = Path(output or config['output_dir'])/participant_id/session_id
        self.path.mkdir(parents=True, exist_ok=False)
        self._lock = (self.path/'.session.lock').open('w')
        fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            version = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parent,
                                              stderr=subprocess.DEVNULL, text=True).strip()
        except (OSError, subprocess.CalledProcessError): version = 'unknown'
        source_root=Path(__file__).resolve().parent.parent
        fingerprint=hashlib.sha256()
        for directory in ('src','tools'):
            for file in sorted((source_root/directory).glob('*')):
                if file.suffix in {'.py','.html'}:
                    fingerprint.update(str(file.relative_to(source_root)).encode());fingerprint.update(file.read_bytes())
        self.record = ExperimentSession(participant_id, session_id, utc_now(), order, mode, deepcopy(config), version,
                                        software_source_sha256=fingerprint.hexdigest(),researcher_notes=notes)
        self.runtime_factory, self.clock = runtime_factory or create_runtime, clock
        self.runtime = self.logger = self.trial = None
        self.sample_correction = None
        self.sample_assignment = None
        self.surface_monitor = None
        self.ground_truth_setup = None
        self.ground_truth_review = False
        self._started = None
        self.save()
        self.event('session_created')

    @classmethod
    def resume(cls, path, runtime_factory=None, clock=time.monotonic):
        from .experiment_runtime import create_runtime
        self = cls.__new__(cls)
        self.path = Path(path).resolve().parent if Path(path).name=='session.json' else Path(path).resolve()
        self._lock = (self.path/'.session.lock').open('a')
        try: fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise ValueError('This session is already open') from None
        self.record = ExperimentSession(**json.loads((self.path/'session.json').read_text()))
        self.runtime_factory, self.clock = runtime_factory or create_runtime, clock
        self.runtime = self.logger = self.trial = None
        self.sample_correction = None
        self.sample_assignment = None
        self.surface_monitor = None
        self.ground_truth_setup = None
        self.ground_truth_review = False
        self._started = None
        # Vision memory cannot be reconstructed safely mid-manipulation. Preserve
        # the interrupted attempt, then let the researcher retry that order entry.
        for entry in self.record.trials:
            record_path = self.path/entry['path']/'trial.json'
            data = json.loads(record_path.read_text())
            study = data['experiment']
            if study['phase'] not in {'COMPLETE', 'CANCELLED', 'INTERRUPTED'}:
                study['phase'] = entry['phase'] = 'INTERRUPTED'
                data['status'] = 'study_interrupted'
                TrialLogger._json(record_path, data)
                self.record.next_order_index = study['order_index']
            elif study['phase']=='COMPLETE':
                entry['phase'] = 'COMPLETE'
                self.record.next_order_index = max(self.record.next_order_index, study['order_index']+1)
        self.record.status = 'complete' if self.record.next_order_index>=len(self.record.order) else 'active'
        self.save(); self.event('session_reopened', unfinished_attempt_policy='preserve and retry; never restore in-flight vision')
        return self

    def save(self):
        TrialLogger._json(self.path/'session.json', asdict(self.record))

    def event(self, kind, **fields):
        # Session events share the existing JSONL format.
        with (self.path/'events.jsonl').open('a') as stream:
            stream.write(json.dumps({'event':kind, 'wall_time':utc_now(), **fields}, allow_nan=False)+'\n')
            stream.flush()

    def elapsed(self):
        return max(0., self.clock()-self._started) if self._started is not None else 0.

    def _save_trial(self):
        self.logger.state['experiment'] = asdict(self.trial)
        self.logger.state['participant_id'] = self.record.participant_id
        self.logger.state['session_id'] = self.record.session_id
        self.logger.flush()
        entry = next(e for e in self.record.trials if e['trial_id']==self.trial.trial_id)
        entry['phase'] = self.trial.phase
        self.save()

    def prepare_trial(self):
        if self.trial and self.trial.phase not in {'COMPLETE', 'CANCELLED', 'INTERRUPTED'}:
            raise ValueError('Finish or cancel the current trial before advancing')
        self.sample_correction = None
        self.sample_assignment = None
        self.ground_truth_setup = None
        self.ground_truth_review = False
        if self.surface_monitor: self.surface_monitor.close(); self.surface_monitor = None
        if self.runtime: self.runtime.close(); self.runtime = None
        index = self.record.next_order_index
        if index >= len(self.record.order): raise ValueError('Configured session is complete')
        row = self.record.order[index]
        scenario = deepcopy(self.record.config['scenarios'][row['scenario_id']])
        self.logger = TrialLogger(self.path/'trials', self.record.config, {'mode':self.record.mode})
        self.trial = Trial(self.logger.trial_id, row['scenario_id'], row['condition'], scenario['target_allergen'], scenario, index, self.record.mode)
        self.trial.surface_changes_enabled = self.record.config.get('surface_changes_enabled', False)
        self.record.trials.append({'trial_id':self.trial.trial_id, 'path':str(self.logger.path.relative_to(self.path)), 'phase':'PREPARING'})
        self._started = None
        self._save_trial()
        self.runtime = self.runtime_factory(self.record.mode, scenario, scenario_sensor(scenario), self.logger)
        self.runtime.sampler.allow_manual_fallback=self.record.config.get('sample_review_mode') in {'guided','assisted'}
        self.ground_truth_setup = None
        if scenario.get('ground_truth',{}).get('mode') in {'local_2d','subregion_2d'}:
            from .local_ground_truth import LocalGroundTruthSetup
            if scenario['ground_truth']['mode']=='subregion_2d':
                from .subregion_ground_truth import SubregionGroundTruthSetup
                self.ground_truth_setup=SubregionGroundTruthSetup(scenario['ground_truth'])
                self.runtime.sampler.ground_truth_provider=self.ground_truth_setup
            else:self.ground_truth_setup=LocalGroundTruthSetup(scenario['ground_truth'])
            self._save_ground_truth('created')
        from .surface_changes import SurfaceChangeMonitor
        self.surface_monitor = SurfaceChangeMonitor(self.logger)
        self.surface_monitor.set_enabled(self.trial.surface_changes_enabled)
        self.action('trial_prepared', 'researcher')
        return self.trial

    def set_surface_changes(self, enabled):
        if type(enabled) is not bool: raise ValueError('Surface visualization must be true or false')
        if not self.trial or self.trial.phase not in {'PREPARING','SAMPLING'}:
            raise ValueError('Surface visualization can be changed during setup or sampling')
        previous = self.trial.surface_changes_enabled
        self.surface_monitor.set_enabled(enabled)
        self.trial.surface_changes_enabled = enabled
        self.action('surface_visualization_setting', previous=previous, enabled=enabled)
        self._save_trial()

    def observe_surfaces(self):
        if not self.surface_monitor or not self.runtime: return
        runtime = self.runtime
        valid = bool(runtime.ready and self.trial.phase in {'PREPARING','SAMPLING'})
        reference_key = getattr(runtime, 'correction_number', 0)
        source_age = 0.
        if getattr(runtime, 'live_preview', False) and getattr(runtime, 'worker', None):
            result = runtime.worker.latest()
            if result is None:
                self.surface_monitor.poll(); return
            frame, components = result.packet.frame, list(result.components)
            source_age = time.monotonic()-result.packet.captured_monotonic
            valid &= bool(runtime.source.healthy and not runtime.review)
        else:
            frame, components = runtime.frame, runtime.components
            if hasattr(runtime, 'participant_background'):
                # Internal dry-run sampling patches are intentionally invisible
                # to participants and must not create a new visible cue.
                from .models import Frame
                frame = Frame(runtime.participant_background, frame.index, frame.timestamp)
        try:self.surface_monitor.observe(frame, components, valid, reference_key, source_age)
        except Exception as exc:
            self.surface_monitor.view = None
            self.surface_monitor.error = f'{type(exc).__name__}: {exc}'
            self.logger.event('surface_observation_error', error=self.surface_monitor.error)

    def surface_view(self):
        return self.surface_monitor.view if self.surface_monitor and self.trial and self.trial.surface_changes_enabled else None

    def action(self, action, actor='researcher', **fields):
        if self.logger:
            self.logger.event('study_action', action=action, actor=actor, trial_elapsed=self.elapsed(), **fields)
        else: self.event('study_action', action=action, actor=actor, **fields)

    def _ground_truth_context(self, require_review=True):
        reviewing=self.ground_truth_review and self.ground_truth_setup and self.ground_truth_setup.data['mode']=='subregion_2d'
        if not self.ground_truth_setup or not self.runtime or self.trial.phase not in ({'PREPARING','SAMPLING'} if reviewing else {'PREPARING'}):
            raise ValueError('Allergen areas can only be changed during initial meal setup')
        runtime=self.runtime
        if getattr(runtime,'live_preview',False):
            if runtime.worker.initialized and not reviewing or not runtime.review or runtime.frozen is None:
                raise ValueError('Prepare and review the meal before marking allergen areas; areas lock when tracking starts')
            if runtime.stage in {'INITIALIZING','CORRECTING','FREEZING CORRECTION'}:
                raise ValueError('Wait for the current tracking command before editing allergen areas')
            if runtime.food_detector.busy or runtime.editor.active:
                raise ValueError('Finish food detection or food drawing first')
            frame,components=runtime.frozen.frame,runtime.review_components
            reviewed=all(runtime.mask_reviewed.get(c.component_id,False) for c in components)
        else:
            frame,components=runtime.frame,runtime.components
            reviewed=runtime.ready
        if require_review and not reviewing and (not components or any(not c.area for c in components) or not reviewed):
            raise ValueError('Review and accept all food regions before setting ground truth')
        return frame,components

    def _save_ground_truth(self, change):
        setup=self.ground_truth_setup
        if setup is None:return
        self.trial.scenario['ground_truth']=deepcopy(setup.data)
        self.runtime.sampler.sensor.configure_local_ground_truth(setup.data)
        if setup.data['confirmed']:
            self.trial.scenario['ground_truth_decision']='DO_NOT_EAT' if setup.data['contaminated_regions'] else 'EAT'
        self.logger.state['local_ground_truth']=deepcopy(setup.data)
        self.logger._json(self.logger.path/'ground_truth.json',setup.data)
        self.logger.event('local_ground_truth_updated',change=change,revision=setup.revision,ground_truth=deepcopy(setup.data))
        self._save_trial()

    def update_ground_truth(self, command, data):
        error_case=self.trial.scenario.get('sensor_plan',{}).get('mode')
        if error_case=='false_positive_once' and (command in {'select','select_point','draw','point','save'} or
                command=='trial' and data.get('contaminated') is not False):
            raise ValueError('The False Positive case uses a clean meal; start a new session to change the case')
        if error_case=='false_negative_once' and command=='trial' and data.get('contaminated') is not True:
            raise ValueError('The False Negative case requires a contaminated food region')
        if error_case=='false_negative_once' and command=='confirm' and self.ground_truth_setup and not self.ground_truth_setup.data['contaminated_regions']:
            raise ValueError('Choose a contaminated food region for the False Negative case')
        if command=='review':
            if (not self.ground_truth_setup or self.ground_truth_setup.data['mode']!='subregion_2d' or
                self.trial.phase not in {'PREPARING','SAMPLING'} or self.runtime.sampler.pending):
                raise ValueError('Finish the active sample before reviewing the allergen region')
            if not getattr(self.runtime,'live_preview',False):raise ValueError('Use the camera review to confirm a moving region')
            if not self.runtime.worker.initialized:raise ValueError('Wait for tracking to initialize before reviewing its regions')
            self.close_sample_correction();self.runtime.freeze_setup();self.ground_truth_review=True
            self.action('ground_truth_review_started');return
        frame,components=self._ground_truth_context(command not in {'trial','clear','cancel'})
        setup=self.ground_truth_setup
        moving=setup.data['mode']=='subregion_2d'
        if moving:setup.prepare_reference(frame,components)
        if self.ground_truth_review and command in {'trial','clear'}:
            raise ValueError('Reconfirm the configured contaminated region; use a new trial to change the scenario')
        if command=='trial':setup.set_contaminated(data.get('contaminated'))
        elif command=='select' and moving:
            setup.select(data.get('component_id'),data.get('subregion_id'),components,False if data.get('append') else data.get('region_id'))
        elif command=='select_point' and moving:
            setup.select_point(data.get('component_id'),[data.get('x'),data.get('y')],components,False if data.get('append') else data.get('region_id'))
        elif command=='draw':setup.begin(data.get('component_id'),components,data.get('region_id'))
        elif command=='point':setup.point(data.get('x'),data.get('y'),frame.image.shape[:2])
        elif command=='save':setup.save_area(frame,components)
        elif command=='cancel':setup.drawing=None;setup.revision+=1
        elif command=='clear':
            region_id=data.get('region_id')
            setup.data['contaminated_regions']=[r for r in setup.data['contaminated_regions'] if region_id and r['region_id']!=region_id]
            setup.drawing=None;setup.changed()
        elif command=='confirm':
            setup.confirm(frame,components)
            self.logger.save_image('ground_truth_reference.png',frame.image)
            if moving:
                reference=f'ground_truth/references/revision_{setup.revision:03d}/frame.png'
                self.logger.save_image(reference,frame.image)
                setup.set_reference_image(reference)
        else:raise ValueError('Unknown ground truth action')
        self._save_ground_truth(command)
        if command=='confirm' and self.ground_truth_review:
            self.ground_truth_review=False
            self.runtime.review=False;self.runtime.stage='TRACKING';self.runtime.frozen=None
            self.runtime.worker.paused.clear()
            self.runtime.message='Allergen region confirmed; tracking resumed.'
            self.runtime._write_metadata()
            self.action('ground_truth_review_confirmed',source_frame=frame.index)

    def observe_ground_truth(self):
        setup=self.ground_truth_setup
        if setup is None or setup.data['mode']!='subregion_2d' or not self.runtime:return
        runtime=self.runtime
        if getattr(runtime,'live_preview',False):
            result=runtime.worker.latest()
            if result is None:return
            frame,components=result.packet.frame,list(result.components)
        else:frame,components=runtime.frame,runtime.components
        previous=setup.state()['tracking_status']
        setup.observe(frame,components)
        current=setup.state()['tracking_status']
        if current!=previous:
            self.logger.event('ground_truth_tracking_status_changed',status=current,frame_index=frame.index,warning=setup.state()['tracking_warning'])

    def invalidate_ground_truth(self, clear=False):
        if self.ground_truth_setup and self.trial.phase=='PREPARING' and not getattr(getattr(self.runtime,'worker',None),'initialized',False):
            self.ground_truth_setup.invalidate(clear)
            self._save_ground_truth('reference_changed' if clear else 'food_masks_changed')

    def ground_truth_state(self):
        if self.ground_truth_setup is None:return dict(enabled=False)
        try:
            frame,components=self._ground_truth_context(False)
            ready=bool(components) and all(c.area for c in components)
            if getattr(self.runtime,'live_preview',False):ready &= all(self.runtime.mask_reviewed.get(c.component_id,False) for c in components)
            if self.ground_truth_review:ready=True
            if ready and self.ground_truth_setup.data['mode']=='subregion_2d':self.ground_truth_setup.prepare_reference(frame,components)
            state=self.ground_truth_setup.state()
            state.update(editable=True,food_masks_ready=ready,
                foods=[dict(id=c.component_id,label=c.label) for c in components])
        except ValueError:
            state=self.ground_truth_setup.state()
            state.update(editable=False,food_masks_ready=False,foods=[])
        state['reviewing']=self.ground_truth_review
        return state

    def ground_truth_overlay(self):
        if not self.ground_truth_setup or not self.ground_truth_state().get('editable'):return None
        return self.ground_truth_setup.state()

    def tracking_key(self, key):
        if self.ground_truth_setup and self.ground_truth_setup.drawing:
            raise ValueError('Save or cancel the allergen area before editing food regions')
        if key==ord('a') and self.ground_truth_setup and not getattr(getattr(self.runtime,'worker',None),'initialized',False):
            frame,components=self._ground_truth_context()
            self.ground_truth_setup.ensure_ready(frame,components)
        editing=bool(getattr(getattr(self.runtime,'editor',None),'active',False))
        self.runtime.key(key)
        if key in {ord('c'),ord('b'),ord('s')} or key==13 and editing:self.invalidate_ground_truth()
        if key in {ord('f'),ord('e')}:self.invalidate_ground_truth(clear=True)
        self.action('tracking_key',key=key)

    def begin(self):
        if not self.trial or self.trial.phase!='PREPARING' or not self.runtime.ready:
            raise ValueError('Prepare the meal and accept the tracking masks first')
        if self.ground_truth_setup and not self.ground_truth_setup.data['confirmed']:
            raise ValueError('Confirm ground truth before beginning the trial')
        self.trial.phase, self.trial.start_time = 'SAMPLING', utc_now()
        self._started = self.clock()
        self.action('trial_started'); self._save_trial()

    def sample_start(self, actor='researcher'):
        if not self.trial or self.trial.phase!='SAMPLING': raise ValueError('Sampling is not available')
        if not self.runtime.ready: raise ValueError('Accept the tracking mask review before sampling')
        pending = self.runtime.start()
        self.sample_assignment = None
        self.trial.sample_timings[str(pending.sample_id)] = {'started_seconds':self.elapsed(), 'started_at':utc_now()}
        self.action('sample_started', actor, sample_id=pending.sample_id); self._save_trial()

    def sample_complete(self):
        if not self.trial or self.trial.phase!='SAMPLING': raise ValueError('Sampling is not available')
        if not self.runtime.ready: raise ValueError('Accept the tracking mask review before capturing AFTER')
        result = self.runtime.complete()
        timing = self.trial.sample_timings[str(self.runtime.sampler.pending.sample_id)]
        timing.update(after_captured_seconds=self.elapsed(), after_captured_at=utc_now())
        self.action('sample_after_captured', detection_status=result.status); self._save_trial()
        from .researcher_sampling import remember_automatic
        remember_automatic(self.runtime.sampler)
        if self.record.config.get('sample_review_mode') in {'guided','assisted'}:
            from .sample_assignment import SampleAssignmentReview
            assisted=self.record.config['sample_review_mode']=='assisted'
            warning=bool(self.ground_truth_setup and self.ground_truth_setup.state().get('tracking_warning'))
            self.sample_assignment=SampleAssignmentReview(self.runtime.sampler,assisted,warning)
            if assisted and not self.sample_assignment.review_required:
                return self.sample_review(automatic=True)
        if self.record.config.get('sample_review_mode','manual')=='automatic':
            return self.sample_review(automatic=True)

    def sample_review(self, accept=True, automatic=False):
        if not self.trial or self.trial.phase!='SAMPLING': raise ValueError('No active trial')
        pending=self.runtime.sampler.pending
        if accept and self.record.config.get('sample_review_mode') in {'guided','assisted'} and pending and pending.final_event is None:
            if self.sample_assignment is None:raise ValueError('Capture AFTER before reviewing the sample')
            self.sample_assignment.confirm(automatic=automatic)
        if accept and not automatic and getattr(self.runtime.sampler.sensor,'mode',None)=='per_food' and pending and pending.selected_region_index is None and not (pending.analysis and pending.analysis.component_id):
            raise ValueError('Choose the sampled food region and location before confirming its simulated result')
        event = self.runtime.sampler.accept(automatic=automatic) if accept else self.runtime.sampler.cancel('Researcher rejected association', rejected=True)
        self.sample_assignment=None
        evaluation=getattr(self.runtime.sampler.sensor,'last_evaluation',None)
        if accept and evaluation is not None:
            event.comparison_metadata['simulated_sensor']=deepcopy(evaluation)
            self.logger.event('simulated_sensor_evaluation',sample_id=event.sample_id,**deepcopy(evaluation))
        timing = self.trial.sample_timings[str(event.sample_id)]
        timing.update(confirmed_seconds=self.elapsed(), confirmed_at=utc_now())
        event.comparison_metadata['study_timing'] = deepcopy(timing)
        if accept:
            event.comparison_metadata['completion_mode']='automatic' if automatic else 'researcher_confirmed'
            event.comparison_metadata.setdefault('original_sensor_result',event.sensor_result)
        self.logger.update_samples(self.runtime.sampler.samples)
        self.action('sample_completed_automatically' if automatic else 'sample_accepted' if accept else 'sample_rejected', actor='system' if automatic else 'researcher',sample_id=event.sample_id)
        self._save_trial()
        return event

    def open_sample_correction(self, sample_id):
        if not self.runtime:raise ValueError('No active trial evidence is available')
        if self.record.config.get('sample_review_mode') in {'guided','assisted'} and self.runtime.sampler.pending:
            raise ValueError('Finish the active sample before opening historical corrections')
        if getattr(self.runtime,'review',getattr(getattr(self.runtime,'app',None),'review',False)):raise ValueError('Finish the food-mask review before opening a completed sample')
        from .completed_sample_review import CompletedSampleReview
        self.sample_correction=CompletedSampleReview(self,int(sample_id))
        self.action('completed_sample_review_opened',sample_id=int(sample_id))

    def correct_completed_sample(self, sample_id, x, y, component_id=None,subregion_id=None):
        if not self.sample_correction or self.sample_correction.event.sample_id!=int(sample_id):
            raise ValueError('Open this completed sample before correcting its captured location')
        event=self.sample_correction.apply(self,int(x),int(y),component_id,subregion_id)
        self._save_trial()
        return event

    def close_sample_correction(self):
        self.sample_correction=None

    def sample_cancel(self):
        if not self.runtime: raise ValueError('No active trial')
        event = self.runtime.sampler.cancel()
        self.sample_assignment=None
        self.action('sample_cancelled', sample_id=event.sample_id); self._save_trial()

    def finish_sampling(self):
        if not self.trial or self.trial.phase!='SAMPLING': raise ValueError('No trial is sampling')
        if self.runtime.sampler.pending: raise ValueError('Confirm or cancel the active sample before finishing')
        self.runtime.pause()
        self.trial.phase, self.trial.stop_time = 'DECISION', utc_now()
        self.trial.sampling_duration = self.elapsed()
        self.action('finish_sampling', 'participant'); self._save_trial()

    def decide(self, decision):
        if not self.trial or self.trial.phase!='DECISION' or decision not in DECISIONS: raise ValueError('Choose EAT or DO_NOT_EAT at the decision step')
        self.trial.final_decision, self.trial.phase = decision, 'CONFIDENCE'
        self.action('final_decision', 'participant', decision=decision); self._save_trial()

    def confidence(self, percent):
        if not self.trial or self.trial.phase!='CONFIDENCE': raise ValueError('Make the final decision first')
        if isinstance(percent,bool) or not isinstance(percent,(int,float)) or not math.isfinite(percent) or not 0<=percent<=100:
            raise ValueError('Confidence must be between 0 and 100')
        truth = self.trial.scenario['ground_truth_decision']
        correct, confidence = int(self.trial.final_decision==truth), percent/100
        self.trial.final = asdict(FinalDecision(self.trial.final_decision, truth, correct, float(percent), confidence,
                                               (confidence-correct)**2, utc_now()))
        self.trial.trial_duration = self.elapsed()
        self.trial.phase = 'COMPLETE'
        self.action('confidence_submitted', 'participant', confidence_percent=percent)
        self._save_trial()
        # Verify the completed checkpoint before allowing the next trial.
        saved = json.loads((self.logger.path/'trial.json').read_text())
        if saved['experiment']['final']!=self.trial.final: raise OSError('Trial completion verification failed')
        self.record.next_order_index = self.trial.order_index+1
        if self.record.next_order_index>=len(self.record.order): self.record.status='complete'
        self.save()

    def cancel_trial(self, reason='Researcher cancelled trial'):
        if not self.trial or self.trial.phase in {'COMPLETE','CANCELLED','INTERRUPTED'}: raise ValueError('No active trial to cancel')
        if self.runtime:
            self.runtime.pause(); self.runtime.sampler.abort_pending(reason)
        self.sample_assignment=None
        self.trial.phase, self.trial.stop_time = 'CANCELLED', utc_now()
        self.action('trial_cancelled', reason=reason); self._save_trial()
        # Order index stays put: researcher retries the same configured trial.

    def note(self, text):
        if not isinstance(text,str) or not text.strip(): raise ValueError('Enter a note')
        self.action('researcher_note', text=text.strip())

    def close(self):
        try:
            try:
                if self.surface_monitor:self.surface_monitor.close()
            finally:
                if self.runtime:self.runtime.close()
        finally:
            self.runtime=None
            if getattr(self, '_lock', None):
                try:self.save()
                finally:self._lock.close();self._lock=None


TRIAL_COLUMNS = ['participant_id','session_id','trial_id','scenario_id','condition','target_allergen',
                 'mode','sample_count','sampling_duration','trial_duration','final_decision','ground_truth_decision',
                 'decision_correct','confidence_percent','confidence','brier_score']
SAMPLE_COLUMNS = ['participant_id','session_id','trial_id','scenario_id','condition','trial_phase','sample_id',
                  'timestamp','timestamp_start','timestamp_complete','started_seconds','confirmed_seconds',
                  'component_id','semantic_label','x','y','sensor_result','researcher_corrected','detection_status',
                  'coordinate_frame','normalized_frame_xy','component_relative_xy','status']
SAMPLE_COLUMNS += AUDIT_FIELDS


def export_study(root, output):
    root, output = Path(root), Path(output)
    if not root.exists(): raise ValueError(f'Study path does not exist: {root}')
    trials, samples = [], []
    for path in sorted(root.rglob('trial.json')):
        raw = json.loads(path.read_text()); trial = raw.get('experiment')
        if not trial: continue
        base = {key:raw[key] for key in ('participant_id','session_id')}
        base.update({key:trial[key] for key in ('trial_id','scenario_id','condition')})
        completed = [s for s in raw['samples'] if s['status']=='completed']
        for sample in raw['samples']:
            # Include cancellations with explicit status; sample_count excludes them.
            samples.append({**base, **{key:sample.get(key) for key in SAMPLE_COLUMNS if key not in base},'trial_phase':trial['phase'],
                            **sample.get('comparison_metadata',{}).get('study_timing',{}),
                            **trial['sample_timings'].get(str(sample['sample_id']),{})})
        if trial['phase']=='COMPLETE':
            trials.append({**base,'target_allergen':trial['target_allergen'],'mode':trial['mode'],
                           'sample_count':len(completed),'sampling_duration':trial.get('sampling_duration'),
                           'trial_duration':trial['trial_duration'],**trial['final']})
    output.mkdir(parents=True,exist_ok=True)
    for name, rows, columns in [('trials.csv',trials,TRIAL_COLUMNS),('samples.csv',samples,SAMPLE_COLUMNS)]:
        path=output/name; temporary=path.with_suffix('.csv.tmp')
        with temporary.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore');writer.writeheader()
            for row in rows:
                writer.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()})
        temporary.replace(path)
    return {'completed_trials':len(trials),'sample_records':len(samples),'output':str(output.resolve())}
