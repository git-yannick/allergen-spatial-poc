from copy import deepcopy
import csv
from dataclasses import asdict
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.config import DEFAULTS, validate
from src.data_logger import TrialLogger
from src.models import Frame, SampleEvent
from src.sensor_simulation import ConfigurableSensorSimulator
from src.tracked_change import BeforeAfterChangeDetector
from src.tracked_sampling import TrackedSamplingController
from tools.demo_sampling import controlled_case, move_components, run_demo, scene


class Sensor:
    def __init__(self): self.calls = []
    def result(self, label): self.calls.append(label); return 'NEGATIVE'


def controller(tmp_path, detector=None):
    logger = TrialLogger(tmp_path, {})
    sensor = Sensor()
    return TrackedSamplingController(sensor, logger, deepcopy(DEFAULTS['sampling']), detector), sensor, logger


def complete_case(c, name, history=True):
    before, bc, after, ac, expected = controlled_case(name)
    c.start(Frame(before, 0, 0.), bc)
    if history:
        for index in [1, 2, 3]: c.observe(Frame(after, index, index/10), ac)
    result = c.complete(Frame(after, 4, .4), ac)
    return result, before, bc, after, ac


@pytest.mark.parametrize('case,label', [('A_chicken','fried chicken'), ('B_tofu','tofu'),
    ('C_transient_chopsticks',None), ('D_multiple_foods',None), ('E_no_difference',None), ('F_movement_only',None)])
def test_six_controlled_cases(tmp_path, case, label):
    c, sensor, logger = controller(tmp_path)
    result, _, _, _, _ = complete_case(c, case)
    expected = controlled_case(case)[4]
    assert result.status == expected
    assert c.state == 'AWAITING_REVIEW' and sensor.calls == [] and c.samples == []
    event = c.accept()
    assert c.state == 'COMPLETE' and event.researcher_confirmed
    assert event.detection_status == expected
    assert event.food_component_label == (label or 'UNKNOWN')
    assert sensor.calls == [label or 'UNKNOWN']
    if label:
        assert event.change_region.semantic_label == label and event.change_region.area_px > 20
        assert event.normalized_frame_xy and event.component_relative_xy
    else:
        assert event.x is event.y is event.change_region is None
    assert (logger.path/'sampling/sample_001/debug.png').exists()
    with pytest.raises(ValueError): c.accept()
    assert len(sensor.calls) == 1


def test_snapshot_is_frozen_and_start_does_not_draw_sensor(tmp_path):
    image, components, _ = scene(); original = image.copy()
    c, sensor, _ = controller(tmp_path)
    frame = Frame(image, 10, 1.)
    c.observe(frame, components)  # Arbitrary video changes never create samples.
    assert not c.samples and c.pending is None
    c.start(frame, components)
    image[:] = 0; components[0].mask[:] = False; frame.index = 20
    assert np.array_equal(c.pending.before.frame.image, original)
    assert c.pending.before.components[0].area > 0 and c.pending.before.frame.index == 10
    with pytest.raises(ValueError): c.start(frame, components)
    with pytest.raises(ValueError): c.complete(Frame(original, 10, 1.), c.pending.before.components)
    assert c.state == 'SAMPLING_STARTED' and sensor.calls == []


@pytest.mark.parametrize('reject_after', [False, True])
def test_cancel_and_reject_draw_no_sensor_and_keep_monotonic_ids(tmp_path, reject_after):
    c, sensor, logger = controller(tmp_path)
    if reject_after: complete_case(c, 'A_chicken')
    else:
        image, components, _ = scene(); c.start(Frame(image, 0, 0.), components)
    event = c.cancel('rejected' if reject_after else 'cancelled', rejected=reject_after)
    assert event.detection_status == 'CANCELLED' and event.sensor_result is None
    assert c.pending is None and c.state == 'CANCELLED' and not sensor.calls
    assert not event.researcher_confirmed
    image, components, _ = scene(); c.start(Frame(image, 10, 1.), components)
    assert c.pending.sample_id == 2
    c.abort_pending('test closed')
    assert len(c.samples) == 2 and not sensor.calls
    state = json.loads((logger.path/'trial.json').read_text())
    assert state['active_sampling_event'] is None


def test_manual_override_is_explicit_and_does_not_redetect_or_redraw_sensor(tmp_path):
    c, sensor, logger = controller(tmp_path)
    result, _, _, _, ac = complete_case(c, 'D_multiple_foods')
    assert result.status == 'AMBIGUOUS'
    with pytest.raises(ValueError): c.manual_select('component_03', (0, 0))
    with pytest.raises(ValueError): c.manual_select('component_03', None)
    tofu = next(obj for obj in ac if obj.component_id == 'component_03')
    c.manual_select(tofu.component_id, tofu.centroid)
    assert not sensor.calls
    event = c.accept()
    assert event.detection_status == 'RESEARCHER_CORRECTED' and event.researcher_corrected
    assert event.food_component_label == 'tofu' and event.comparison_metadata['automatic_detection_status'] == 'AMBIGUOUS'
    assert sensor.calls == ['tofu'] and event.change_region.status == 'RESEARCHER_CORRECTED'
    assert (logger.path/event.change_region.mask_reference).exists()


def test_serialized_event_contains_source_times_region_and_coordinates(tmp_path):
    c, _, logger = controller(tmp_path)
    complete_case(c, 'A_chicken')
    event = c.accept()
    record = json.loads(json.dumps(event.to_dict(), allow_nan=False))
    assert record['timestamp_start'] == 0 and record['timestamp_complete'] == .4
    assert record['component_id'] == 'component_04' and record['semantic_label'] == 'fried chicken'
    assert record['sample_x'] == event.x and record['sample_y'] == event.y
    assert record['change_region']['area_px'] > 20
    assert record['coordinate_frame'] == 'after_tracking_view'
    assert 0 <= record['normalized_frame_xy'][0] < 1
    assert (logger.path/event.before_frame_reference).exists() and (logger.path/event.after_frame_reference).exists()
    state = json.loads((logger.path/'trial.json').read_text())
    assert state['samples'][0]['component_id'] == 'component_04'
    rows = list(csv.DictReader((logger.path/'samples.csv').open()))
    assert rows[0]['researcher_confirmed'] == 'True' and rows[0]['detection_status'] == 'DETECTED'
    log = [json.loads(line) for line in (logger.path/'events.jsonl').read_text().splitlines()]
    final = [r for r in log if r['event'] == 'tracked_sample_completed']
    assert len(final) == 1 and final[0]['trial_id'] == logger.trial_id
    assert final[0]['sample_event'] == record
    assert not any(isinstance(value, np.ndarray) for value in asdict(event).values())


def test_simulator_sequences_are_used_only_after_confirming_known_identity(tmp_path):
    logger = TrialLogger(tmp_path, {})
    sensor = ConfigurableSensorSimulator({'mode':'predefined', 'sequences': {'fried chicken':['POSITIVE','NEGATIVE'], '*':['INVALID']}})
    c = TrackedSamplingController(sensor, logger, deepcopy(DEFAULTS['sampling']))
    complete_case(c, 'A_chicken')
    assert sensor.cursors['fried chicken'] == 0
    assert c.accept().sensor_result == 'POSITIVE'
    before, bc, after, ac, _ = controlled_case('A_chicken')
    c.start(Frame(before, 10, 1.), bc); c.complete(Frame(after, 14, 1.4), ac)
    c.cancel(rejected=True)
    assert sensor.cursors['fried chicken'] == 1
    c.start(Frame(before, 20, 2.), bc); c.complete(Frame(after, 24, 2.4), ac)
    assert c.accept().sensor_result == 'NEGATIVE'


def test_transient_final_change_is_rejected_by_available_endpoint_window(tmp_path):
    image, components, _ = scene()
    c, _, _ = controller(tmp_path)
    c.start(Frame(image, 0, 0.), components)
    c.observe(Frame(image, 1, .1), components); c.observe(Frame(image, 2, .2), components)
    temporary = image.copy(); temporary[160:184, 210:234] = (180,210,235)
    result = c.complete(Frame(temporary, 3, .3), components)
    assert result.status == 'NO_VISIBLE_CHANGE'
    assert result.metadata['persistence_observations'] == 3 and not result.regions


def test_single_after_is_not_claimed_to_establish_temporal_persistence(tmp_path):
    c, _, _ = controller(tmp_path)
    result, *_ = complete_case(c, 'A_chicken', history=False)
    assert result.status == 'DETECTED' and result.metadata['persistence_observations'] == 1
    assert result.metadata['persistence_scope'] == 'single AFTER endpoint only'


def test_seek_clears_future_observations(tmp_path):
    image, components, _ = scene(); c, _, _ = controller(tmp_path)
    c.start(Frame(image, 0, 0.), components)
    c.observe(Frame(image, 7, .7), components); c.observe(Frame(image, 8, .8), components)
    c.observe(Frame(image, 2, .2), components)
    assert [s.frame.index for s in c.recent] == [2]


def test_removed_pixels_are_compared_in_aligned_before_support():
    before, components, background = scene(); after = before.copy(); ac = [c.copy() for c in components]
    after[160:183, 210:234] = background[160:183, 210:234]
    ac[3].mask[160:183, 210:234] = False
    result = BeforeAfterChangeDetector(deepcopy(DEFAULTS['sampling'])).compare(Frame(before, 0, 0.), Frame(after, 4, .4), components, ac)
    assert result.status == 'DETECTED' and result.component_id == 'component_04'
    assert any(mask[170, 220] for mask in result.region_masks)


def test_common_camera_translation_does_not_become_a_sample_region():
    before, components, background = scene()
    matrix = np.float32([[1,0,8],[0,1,6]])
    after = cv2.warpAffine(before, matrix, (320,240))
    ac = [c.copy() for c in components]
    for c in ac:c.mask=cv2.warpAffine(c.mask.astype('uint8'),matrix,(320,240),flags=cv2.INTER_NEAREST).astype(bool)
    result = BeforeAfterChangeDetector(deepcopy(DEFAULTS['sampling'])).compare(Frame(before,0,0.),Frame(after,4,.4),components,ac)
    assert result.status == 'NO_VISIBLE_CHANGE' and not result.regions


def test_rotation_only_is_aligned_not_labeled_sampling():
    before, components, background = scene(); after=before.copy(); ac=[c.copy() for c in components]
    obj=ac[3];matrix=cv2.getRotationMatrix2D(tuple(obj.centroid),14,1.)
    after[obj.mask]=background[obj.mask]
    rotated=cv2.warpAffine(before,matrix,(320,240));obj.mask=cv2.warpAffine(obj.mask.astype('uint8'),matrix,(320,240),flags=cv2.INTER_NEAREST).astype(bool)
    after[obj.mask]=rotated[obj.mask]
    result=BeforeAfterChangeDetector(deepcopy(DEFAULTS['sampling'])).compare(Frame(before,0,0.),Frame(after,4,.4),components,ac)
    assert result.status == 'NO_VISIBLE_CHANGE'


def test_uncertain_or_missing_tracking_cannot_silently_select_another_food(tmp_path):
    before, bc, after, ac, _ = controlled_case('A_chicken')
    ac[2].mask[:]=False
    result=BeforeAfterChangeDetector(deepcopy(DEFAULTS['sampling'])).compare(Frame(before,0,0.),Frame(after,4,.4),bc,ac)
    assert result.status == 'AMBIGUOUS' and result.component_id is None and result.metadata['warnings']


def test_new_options_are_opt_in_and_validated():
    assert DEFAULTS['sampling']['enabled'] is False
    for key,bad in [('persistence_frames',0),('persistence_fraction',float('nan')),('blur_kernel',2),('lab_threshold',0)]:
        config=deepcopy(DEFAULTS);config['sampling'][key]=bad
        with pytest.raises(ValueError):validate(config)
    config=deepcopy(DEFAULTS);config['sampling']['enabled']=True
    with pytest.raises(ValueError,match='meal_states.enabled'):validate(config)


def test_model_free_demo_exports_all_six_cases(tmp_path):
    report=run_demo(tmp_path)
    assert report['all_cases_passed'] and len(report['cases'])==6
    assert all(Path(row['debug']).exists() for row in report['cases'])


def test_finalization_retry_does_not_draw_a_second_sensor_result(tmp_path, monkeypatch):
    c,sensor,logger=controller(tmp_path);complete_case(c,'A_chicken')
    original=logger.update_samples;attempts=[]
    def fail_once(samples):
        attempts.append(1)
        if len(attempts)==1:raise OSError('temporary log failure')
        return original(samples)
    monkeypatch.setattr(logger,'update_samples',fail_once)
    with pytest.raises(OSError):c.accept()
    assert sensor.calls==['fried chicken']
    with pytest.raises(ValueError,match='already drawn'):c.manual_select('component_03',(60,160))
    result=c.accept()
    assert result.sensor_result=='NEGATIVE' and len(c.samples)==1 and sensor.calls==['fried chicken']
    rows=[json.loads(line) for line in (logger.path/'events.jsonl').read_text().splitlines()]
    assert len([r for r in rows if r['event']=='tracked_sample_completed'])==1


def test_manual_edge_click_preserves_exact_researcher_coordinates(tmp_path):
    c,_,_=controller(tmp_path);complete_case(c,'D_multiple_foods')
    tofu=next(x for x in c.pending.after.components if x.component_id=='component_03')
    point=(tofu.bbox[0],int(tofu.centroid[1]))
    c.manual_select(tofu.component_id,point)
    event=c.accept()
    assert (event.x,event.y)==point


def test_app_controls_use_tracking_snapshots_without_reinitializing_tracker(tmp_path):
    from src.app import ResearchApplication
    from src.tracking_backends import ConfiguredTracker
    before,bc,after,ac,_=controlled_case('A_chicken')
    class Source:
        fps=10.;frame_count=6
        def read(self,index):return Frame((before if index==0 else after).copy(),index,index/10)
    class Segmenter:
        def segment(self,image,labels):return [c.copy() for c in bc]
        def metadata(self):return {'backend':'unit_fixture'}
    class Tracker(ConfiguredTracker):
        backend='sam2_video'
        def __init__(self):self.starts=[];self.updates=[]
        def initialize(self,frame,components):self.starts.append(frame.index)
        def update(self,frame):self.updates.append(frame.index);return [c.copy() for c in ac]
        def metadata(self):return {'backend':'sam2_video_fixture','device':'cpu'}
        def close(self):pass
    config=deepcopy(DEFAULTS);config['output_path']=str(tmp_path);config['food_labels']=[c.label for c in bc]
    config['sampling']['enabled']=True;config['meal_states']['enabled']=False;config['tracking']['tracking_only']=True
    sensor=Sensor();tracker=Tracker()
    app=ResearchApplication(config,Source(),Segmenter(),tracker=tracker,sensor_factory=lambda:sensor)
    app.handle_key(ord('a'));app.paused=False
    app.handle_key(32)
    assert not app.paused and app.sampler.state=='SAMPLING_STARTED'
    for index in range(1,5):app.seek(index)
    assert tracker.updates==[0,1,2,3,4] and not sensor.calls
    app.handle_key(13)
    assert app.paused and app.sampler.state=='AWAITING_REVIEW' and not sensor.calls
    app.handle_key(ord('p'));app.handle_key(ord('i'))
    assert app.paused and app.click_correction_mode is None
    app.handle_key(ord('y'))
    assert sensor.calls==['fried chicken'] and tracker.starts==[0]
    assert app.sampler.samples[0].researcher_confirmed
    assert app.render().shape==(780,1260,3)
    app.seek(5)
    assert app.sampler.overlay_for(5) is None
    app.handle_key(32);app.handle_key(27)
    assert app.running and app.sampler.state=='CANCELLED' and len(sensor.calls)==1
    app.close()


def test_sampling_cli_allows_study_resolution_only_when_explicitly_enabled(monkeypatch,tmp_path):
    from tools import track_food
    calls=[]
    monkeypatch.setattr(track_food,'run_review',lambda config,args:calls.append(config) or 0)
    assert track_food.main(['--config','configs/lunch_sam2_study.yaml','--review','--sampling','--initial-masks',str(tmp_path)])==0
    assert calls[0]['sampling']['enabled'] and not calls[0]['meal_states']['enabled']
    assert calls[0]['tracking']['max_dimension']==640
    assert track_food.main(['--config','configs/lunch_sam2_study.yaml','--sampling','--initial-masks',str(tmp_path)])==2


def test_resized_review_loads_native_initial_masks_without_model_calls(monkeypatch,tmp_path):
    import src.app
    from src.sam2_tracking import SAM2VideoTracker
    from src.benchmarking.inference import HeadlessInference
    from tools import track_food
    image=np.full((96,160,3),120,'uint8');path=tmp_path/'input.png';cv2.imwrite(str(path),image)
    initial=tmp_path/'initial';initial.mkdir()
    mask=np.zeros((96,160),'uint8');mask[15:70,20:100]=255;cv2.imwrite(str(initial/'rice.png'),mask)
    (initial/'index.json').write_text(json.dumps({'instances':[{'component_id':'component_01','label':'rice','mask':'rice.png','confidence':1.,'uncertain':False}]}))
    cv2.imwrite(str(tmp_path/'initial_frame.png'),image)
    config=tmp_path/'config.yaml';config.write_text('video: input.png\nfood_labels: [rice]\ntracking:\n  backend: sam2_video\n  max_dimension: 80\nmeal_states:\n  enabled: false\n')
    seen=[]
    def window(app,smoke_frames):
        seen.append((app.frame.image.shape,app.components[0].mask.shape,app.config['sampling']['enabled']))
    def forbidden(*args,**kwargs):raise AssertionError('No model inference for saved initialization review')
    monkeypatch.setattr(src.app,'run_window',window)
    monkeypatch.setattr(SAM2VideoTracker,'_build',forbidden)
    monkeypatch.setattr(HeadlessInference,'predict',forbidden)
    assert track_food.main(['--config',str(config),'--review','--sampling','--initial-masks',str(initial),'--output',str(tmp_path/'out')])==0
    assert seen==[((48,80,3),(48,80),True)]


def test_two_strong_appearance_changes_remain_unassigned(tmp_path):
    before,bc,after,ac,_=controlled_case('A_chicken')
    after[160:182,62:86]=(195,205,215)
    c,sensor,_=controller(tmp_path)
    c.start(Frame(before,0,0.),bc)
    result=c.complete(Frame(after,4,.4),ac)
    assert result.status=='AMBIGUOUS' and result.component_id is None and len(result.regions)==2
    event=c.accept()
    assert event.food_component_id=='UNKNOWN' and event.change_region is None
    assert len(event.comparison_metadata['change_regions'])==2 and sensor.calls==['UNKNOWN']


def test_local_change_is_located_in_after_coordinates_after_movement():
    before,components,background=scene()
    after,ac=move_components(before,components,background,{'component_04':(18,-8)})
    after[152:176,228:252]=(180,210,235)
    result=BeforeAfterChangeDetector(deepcopy(DEFAULTS['sampling'])).compare(Frame(before,0,0.),Frame(after,4,.4),components,ac)
    assert result.status=='DETECTED' and result.component_id=='component_04'
    region=result.regions[result.selected_region_index]
    assert 228 <= region.centroid_x <= 252 and 152 <= region.centroid_y <= 176
