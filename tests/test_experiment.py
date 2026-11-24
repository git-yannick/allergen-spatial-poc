from copy import deepcopy
import csv
import json
from pathlib import Path
import subprocess
import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from src.experiment import StudySession, export_study, load_study
from src.experiment_presentation import participant_state, participant_image, current_markers, evidence_images
from src.tracked_sampling import TrackedSamplingController
from tools.run_experiment import headless_demo


@pytest.fixture
def config(tmp_path):
    config=load_study('configs/study_pilot.yaml')
    config['output_dir']=str(tmp_path/'study')
    return config


def sample(session):
    session.sample_start();session.sample_complete();return session.sample_review()


def final(session,decision='DO_NOT_EAT',confidence=75):
    session.finish_sampling();session.decide(decision);session.confidence(confidence)


def test_session_creation_snapshot_order_and_identity(config):
    s=StudySession(config,'P002',session_id='audit')
    try:
        raw=json.loads((s.path/'session.json').read_text())
        assert raw['order'][0]['condition']=='B' and raw['mode']=='dry-run'
        assert raw['participant_id']=='P002' and raw['session_id']=='audit'
        assert len(raw['software_source_sha256'])==64 and raw['config']['config_sha256']
        config['scenarios']['meal_01']['sensor_sequence'][0]='POSITIVE'
        assert s.record.config['scenarios']['meal_01']['sensor_sequence'][0]=='NEGATIVE'
        with pytest.raises(FileExistsError):StudySession(config,'P002',session_id='audit')
    finally:s.close()


@pytest.mark.parametrize('participant',['../other','', 'a/b','x'*81])
def test_invalid_identifiers_cannot_write_other_paths(config,participant):
    with pytest.raises(ValueError):StudySession(config,participant)


def test_conditions_keep_identical_evidence_and_only_change_presentation(config):
    s=StudySession(config,'paired')
    records=[];histories=[];images=[]
    try:
        for condition in ('A','B'):
            s.prepare_trial();s.begin()
            assert isinstance(s.runtime.sampler,TrackedSamplingController)
            events=[sample(s) for _ in range(3)]
            assert [e.sensor_result for e in events]==['NEGATIVE','NEGATIVE','INVALID']
            state=participant_state(s);histories.append(state['history']);images.append(s.runtime.frame.image.copy())
            for event in events:
                record=event.to_dict();record['comparison_metadata'].pop('study_timing')
                records.append((condition,record))
            if condition=='A':
                assert current_markers(s)==[] and evidence_images(s)=={}
                assert np.array_equal(participant_image(s),s.runtime.participant_background)
            else:
                assert len(current_markers(s))==len(evidence_images(s))==3
                assert not np.array_equal(participant_image(s),s.runtime.frame.image)
            assert all(set(h)=={'sample_id','result'} for h in state['history'])
            assert not {'trial','condition','ground_truth_decision','final','next_result','tracking','component_id','notes'}&state.keys()
            final(s)
        assert histories[0]==histories[1] and np.array_equal(images[0],images[1])
        assert [r for c,r in records if c=='A']==[r for c,r in records if c=='B']
    finally:s.close()


def test_stopping_zero_samples_confidence_and_no_feedback(config):
    s=StudySession(config,'stop')
    try:
        with pytest.raises(ValueError):s.sample_start()
        s.prepare_trial();s.begin();s.finish_sampling()
        assert participant_state(s)['phase']=='DECISION'
        with pytest.raises(ValueError):s.sample_start()
        with pytest.raises(ValueError):s.confidence(80)
        s.decide('EAT')
        for value in (-1,101,float('nan'),True,'80'):
            with pytest.raises(ValueError):s.confidence(value)
        s.confidence(80)
        assert s.trial.final['confidence_percent']==80 and s.trial.final['confidence']==.8
        assert s.trial.final['decision_correct']==0 and s.trial.final['brier_score']==pytest.approx(.64)
        assert participant_state(s)['phase']=='COMPLETE'
        assert 'decision_correct' not in json.dumps(participant_state(s))
        with pytest.raises(ValueError):s.confidence(80)
        s.prepare_trial();s.begin();final(s,confidence=100)
        assert s.trial.final['decision_correct']==1 and s.trial.final['brier_score']==0
        assert s.record.status=='complete'
        with pytest.raises(ValueError):s.prepare_trial()
    finally:s.close()


def test_trial_time_is_study_elapsed_not_video_time(config):
    now=[100.]
    s=StudySession(config,'timing',clock=lambda:now[0])
    try:
        s.prepare_trial();now[0]+=20;s.begin();now[0]+=5;s.sample_start()
        now[0]+=3;s.sample_complete();now[0]+=2;event=s.sample_review()
        assert event.timestamp_start==0 and event.comparison_metadata['study_timing']['started_seconds']==5
        assert event.comparison_metadata['study_timing']['confirmed_seconds']==10
        now[0]+=2;s.finish_sampling()
        assert s.trial.sampling_duration==12
        s.decide('EAT');now[0]+=20;s.confidence(10)
        assert s.trial.trial_duration==32 and s.trial.sampling_duration==12
    finally:s.close()


def test_cancellation_does_not_consume_result_and_retry_preserves_attempt(config):
    s=StudySession(config,'cancel')
    try:
        s.prepare_trial();s.begin();s.sample_start()
        with pytest.raises(ValueError):s.finish_sampling()
        s.sample_cancel()
        assert s.runtime.sampler.samples[0].sensor_result is None
        assert sample(s).sensor_result=='NEGATIVE'
        s.sample_start();s.sample_complete();s.sample_review(False)
        assert sample(s).sensor_result=='NEGATIVE'
        assert len(participant_state(s)['history'])==2
        first_path=s.logger.path
        s.cancel_trial();s.prepare_trial()
        assert s.trial.trial_id=='trial_002' and s.trial.order_index==0
        assert json.loads((first_path/'trial.json').read_text())['experiment']['phase']=='CANCELLED'
    finally:s.close()


def test_manual_research_correction_is_internal_and_logged(config):
    s=StudySession(config,'manual')
    try:
        s.prepare_trial();s.begin();s.sample_start();s.sample_complete()
        s.runtime.manual(75,172);e=s.sample_review()
        assert e.researcher_corrected and e.food_component_label=='tofu'
        assert e.sensor_result=='NEGATIVE' and e.detection_status=='RESEARCHER_CORRECTED'
        assert set(participant_state(s)['history'][0])=={'sample_id','result'}
        s.note('participant mentions repeated sampling of chicken')
        assert 'researcher_note' in (s.logger.path/'events.jsonl').read_text()
    finally:s.close()


def test_sequence_exhaustion_never_enforces_stopping(config):
    config['scenarios']['meal_01']['sensor_sequence']=['POSITIVE']
    s=StudySession(config,'unlimited')
    try:
        s.prepare_trial();s.begin()
        assert [sample(s).sensor_result for _ in range(3)]==['POSITIVE','INVALID','INVALID']
        assert participant_state(s)['available']
    finally:s.close()


def test_persistence_restart_export_and_interruption(config,tmp_path):
    s=StudySession(config,'restart');path=s.path
    s.prepare_trial();s.begin();sample(s);final(s)
    first=s.logger.path
    s.prepare_trial();s.begin();sample(s);s.close()
    resumed=StudySession.resume(path)
    try:
        assert resumed.record.next_order_index==1
        old=json.loads((path/'trials/trial_002/trial.json').read_text())
        assert old['experiment']['phase']=='INTERRUPTED' and len(old['samples'])==1
        resumed.prepare_trial();resumed.begin();sample(resumed);final(resumed)
        assert resumed.trial.trial_id=='trial_003'
        assert json.loads((first/'trial.json').read_text())['experiment']['phase']=='COMPLETE'
        export=export_study(path,tmp_path/'exports')
        assert export['completed_trials']==2 and export['sample_records']==3
        trials=list(csv.DictReader((tmp_path/'exports/trials.csv').open()))
        samples=list(csv.DictReader((tmp_path/'exports/samples.csv').open()))
        assert [r['condition'] for r in trials]==['A','B']
        assert trials[0]['sample_count']=='1' and trials[0]['confidence']=='0.75'
        assert samples[0]['semantic_label']=='fried chicken' and samples[0]['x']
    finally:resumed.close()


def test_cannot_resume_a_session_already_open(config):
    s=StudySession(config,'locked')
    try:
        with pytest.raises(ValueError,match='already open'):StudySession.resume(s.path)
    finally:s.close()


def test_resume_uses_frozen_config_even_if_original_config_is_unavailable(config,tmp_path,monkeypatch):
    from tools.run_experiment import main
    import src.experiment_server
    s=StudySession(config,'frozen');path=s.path;s.close()
    seen=[]
    monkeypatch.setattr(src.experiment_server,'serve',lambda config,*args:seen.append(config))
    assert main(['--resume',str(path),'--config',str(tmp_path/'missing.yaml'),'--no-browser'])==0
    assert seen[0]['config_sha256']==config['config_sha256']


def test_end_to_end_headless_demo_no_model_imports(config,tmp_path):
    # Fail any actual ML imports, including accidental initialization in dry-run.
    script='''
import builtins,sys
original=builtins.__import__
def guarded(name,*args,**kwargs):
 if name.split('.')[0] in {'torch','transformers','sam2','huggingface_hub'}:raise AssertionError('ML import: '+name)
 return original(name,*args,**kwargs)
builtins.__import__=guarded
from tools.run_experiment import main
sys.exit(main(['--config','configs/study_pilot.yaml','--participant','PTEST001','--mode','dry-run','--output',sys.argv[1],'--headless-demo']))
'''
    completed=subprocess.run(['.venv/bin/python','-c',script,str(tmp_path/'guarded')],capture_output=True,text=True,timeout=40)
    assert completed.returncode==0,completed.stdout+completed.stderr
    report=json.loads(completed.stdout)
    assert report['validated'] and report['export']['completed_trials']==2
    assert report['trials'][0]['markers']==0 and report['trials'][1]['markers']==3


def test_lost_track_hides_current_marker_but_retains_captured_evidence(config):
    config['order']=[{'condition':'B','scenario_id':'meal_01'}]
    s=StudySession(config,'lost')
    try:
        s.prepare_trial();s.begin();event=sample(s)
        assert current_markers(s)
        s.runtime.frame.index+=1
        next(c for c in s.runtime.components if c.component_id==event.food_component_id).uncertain=True
        assert not current_markers(s) and len(evidence_images(s))==1
    finally:s.close()


def test_live_adapter_uses_existing_application_timeline_and_sampler(config,tmp_path,monkeypatch):
    import src.app
    from src.tracking_backends import ConfiguredTracker
    from tools.demo_sampling import scene
    class Tracker(ConfiguredTracker):
        backend='sam2_video'
        def __init__(self):self.starts=[];self.steps=[]
        def initialize(self,frame,components):self.starts.append(frame.index);self.components=components
        def update(self,frame):self.steps.append(frame.index);return [c.copy() for c in self.components]
        def metadata(self):return {'backend':'sam2_video','device':'cpu'}
        def close(self):pass
    tracker=Tracker();application=src.app.ResearchApplication
    monkeypatch.setattr(src.app,'ResearchApplication',lambda *a,**kw:application(*a,tracker=tracker,**kw))
    image,components,_=scene();video=tmp_path/'video';video.mkdir()
    for i in range(4):
        rgb=image.copy()
        if i:rgb[160:184,210:234]=(180,210,235)
        cv2.imwrite(str(video/f'{i}.png'),rgb)
    masks=tmp_path/'initial';masks.mkdir()
    rows=[]
    for c in components:
        cv2.imwrite(str(masks/f'{c.component_id}.png'),c.mask.astype('uint8')*255)
        rows.append({'component_id':c.component_id,'label':c.label,'mask':f'{c.component_id}.png','confidence':1,'uncertain':False})
    (masks/'index.json').write_text(json.dumps({'instances':rows}))
    (tmp_path/'initial_frame.png').write_bytes((video/'0.png').read_bytes())
    tracking=tmp_path/'tracking.yaml'
    tracking.write_text(f'video: {video}\nfood_labels: [rice, broccoli, tofu, fried chicken]\ntracking:\n  backend: sam2_video\n  max_dimension: 640\nmeal_states:\n  enabled: false\n')
    config['scenarios']['meal_01'].update(tracking_config=str(tracking),initial_masks=str(masks))
    s=StudySession(config,'live',mode='live')
    try:
        s.prepare_trial()
        assert s.runtime.app.logger is s.logger and not s.runtime.ready
        with pytest.raises(ValueError):s.begin()
        s.runtime.key(ord('a'));s.begin();s.sample_start()
        s.runtime.app.seek(3);s.sample_complete();event=s.sample_review()
        assert event.food_component_label=='fried chicken' and event.sensor_result=='NEGATIVE'
        assert tracker.starts==[0] and tracker.steps==[0,1,2,3]
        assert participant_state(s)['history']==[{'sample_id':1,'result':'NEGATIVE'}]
        final(s)
    finally:s.close()


def test_http_visibility_and_researcher_access_boundaries(config):
    from src.experiment_server import StudyHost,make_server
    config['order'].append({'condition':'A','scenario_id':'meal_01'})
    s=StudySession(config,'http');s.prepare_trial();s.begin();sample(s)
    host=StudyHost(config,s)
    server=make_server(host,0)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_address[1]}'
    def get(path,role='participant'):
        request=urllib.request.Request(base+path,headers={'X-Study-Token':host.tokens[role]})
        return urllib.request.urlopen(request,timeout=5)
    try:
        state=json.load(get('/participant/state'))
        assert state['history']==[{'sample_id':1,'result':'NEGATIVE'}]
        assert get('/participant/frame.png').headers['Content-Type']=='image/png'
        for path in ('/researcher/state','/researcher/frame.png','/participant/sample/1.png'):
            with pytest.raises(urllib.error.HTTPError) as error:get(path)
            assert error.value.code in {403,404}
        research=json.load(get('/researcher/state','researcher'))
        assert research['next_result']=='NEGATIVE' and research['trial']['scenario']['ground_truth_decision']
        request=urllib.request.Request(base+'/participant/action',data=json.dumps({'command':'accept'}).encode(),headers={'X-Study-Token':host.tokens['participant']})
        with pytest.raises(urllib.error.HTTPError) as error:urllib.request.urlopen(request)
        assert error.value.code==403
        final(s);s.prepare_trial();s.begin();sample(s);host.publish()
        assert get('/participant/sample/1.png').headers['Content-Type']=='image/png'
        assert json.load(get('/participant/state'))['spatial_history']
        final(s);s.prepare_trial();s.begin();host.publish()
        with pytest.raises(urllib.error.HTTPError) as error:get('/participant/sample/1.png')
        assert error.value.code==404  # No stale B image survives the A transition.
    finally:server.shutdown();server.server_close();thread.join();s.close()


def test_worker_dispatches_complete_participant_trial_and_separates_errors(config):
    from src.experiment_server import StudyHost
    s=StudySession(config,'worker')
    host=StudyHost(config,s);host.worker.start()
    def action(actor,command,data=None,error=False):
        host.queue.put((actor,command,data or {}))
        deadline=time.monotonic()+10
        while host.queue.unfinished_tasks and time.monotonic()<deadline:time.sleep(.01)
        assert not host.queue.unfinished_tasks
        assert bool(host.error)==error,host.error
    try:
        action('researcher','prepare');action('researcher','begin')
        action('participant','sample_start');action('researcher','sample_complete')
        action('participant','accept',error=True)
        assert host.snapshots['participant']['history']==[]
        assert 'error' not in host.snapshots['participant']
        action('researcher','accept')
        assert host.snapshots['participant']['history'][0]['result']=='NEGATIVE'
        action('participant','finish');action('participant','decision',{'decision':'EAT'})
        action('participant','confidence',{'percent':45})
        assert host.snapshots['participant']['phase']=='COMPLETE'
        assert s.trial.final['confidence']==.45
        assert 'ui_request' in (s.logger.path/'events.jsonl').read_text()
    finally:host.stop.set();host.worker.join(timeout=10);assert not host.worker.is_alive()


@pytest.mark.parametrize('change',[
    lambda c:c.update(order=[]),
    lambda c:c['order'][0].update(condition='C'),
    lambda c:c['scenarios']['meal_01'].update(sensor_sequence=['SAFE']),
    lambda c:c['scenarios']['meal_01'].update(ground_truth_decision='SAFE'),
    lambda c:c['scenarios']['meal_01'].update(dry_run_positions=[[-1,20]]),
])
def test_invalid_study_configuration_is_rejected(tmp_path,change):
    import yaml
    raw=yaml.safe_load(Path('configs/study_pilot.yaml').read_text());change(raw)
    path=tmp_path/'invalid.yaml';path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError):load_study(path)
