"""Participant boundary and actions; no camera, model or browser needed."""
from dataclasses import replace
import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from src.experiment import StudySession, load_study
from src.experiment_runtime import DryRunRuntime
from src.experiment_presentation import participant_state, participant_markers, participant_image
from src.experiment_server import StudyHost, make_server


@pytest.fixture
def config(tmp_path):
    config=load_study('configs/study_pilot.yaml')
    config['output_dir']=str(tmp_path/'study')
    config['scenarios']['meal_01']['sensor_sequence']=['POSITIVE','NEGATIVE']
    return config


def sample(session, manual=None):
    session.sample_start();session.sample_complete()
    if manual:session.runtime.manual(*manual)
    return session.sample_review()


def finish(session):
    session.finish_sampling();session.decide('DO_NOT_EAT');session.confidence(75)


def test_conditions_have_identical_confirmed_sensor_history_and_internal_locations(config):
    session=StudySession(config,'paired_ui');histories=[];locations=[]
    try:
        for condition in ('A','B'):
            session.prepare_trial();session.begin()
            assert participant_markers(session)==[]
            events=[sample(session),sample(session)]
            view=participant_state(session);histories.append(view['history'])
            locations.append([(e.x,e.y,e.food_component_label) for e in events])
            assert view['latest']=='NEGATIVE' and view['can_finish']
            assert 'target_allergen' not in view
            assert not {'target','notice'} & view['wording'].keys()
            assert session.trial.target_allergen == config['scenarios']['meal_01']['target_allergen']
            assert all(set(row)=={'sample_id','result'} for row in view['history'])
            assert not {'components','tracking','ground_truth','final_component','automatic_position','position_source','researcher_corrected','camera_diagnostics'} & view.keys()
            markers=participant_markers(session)
            if condition=='A':
                assert markers==[] and np.array_equal(participant_image(session),session.runtime.participant_background)
            else:
                assert [m['sample_id'] for m in markers]==[r['sample_id'] for r in view['history']]
                assert [m['point'] for m in markers]==[[e.x,e.y] for e in events]
                assert len(markers)==2
            logged=json.loads((session.logger.path/'trial.json').read_text())
            assert all(e['x'] is not None and e['y'] is not None for e in logged['samples'])
            finish(session)
        assert histories[0]==histories[1]==[{'sample_id':1,'result':'POSITIVE'},{'sample_id':2,'result':'NEGATIVE'}]
        assert locations[0]==locations[1]  # Hiding A's markers never drops spatial logging.
    finally:session.close()


def test_take_finish_processing_and_confirmation_use_existing_controller(config):
    session=StudySession(config,'controls');host=StudyHost(config,session)
    try:
        session.prepare_trial();session.begin()
        assert participant_state(session)['sample_control']=='start'
        host.dispatch('participant','sample_start',{})
        state=participant_state(session)
        assert session.runtime.sampler.state=='SAMPLING_STARTED'
        assert state['sample_control']=='finish' and state['can_complete'] and not state['can_finish']
        assert state['history']==[] and session.runtime.sampler.sensor.cursors['*']==0
        host.dispatch('participant','sample_complete',{})
        state=participant_state(session)
        assert session.runtime.sampler.state=='AWAITING_REVIEW'
        assert state['sample_control']=='processing' and not state['can_complete']
        assert state['history']==[] and state['latest'] is None
        assert session.runtime.sampler.pending.analysis is not None
        assert session.runtime.sampler.sensor.cursors['*']==0
        with pytest.raises(ValueError):host.dispatch('participant','accept',{})
        host.dispatch('researcher','accept',{})
        state=participant_state(session)
        assert state['sample_control']=='start' and state['available']
        assert state['history']==[dict(sample_id=1,result='POSITIVE')]
        assert session.runtime.sampler.sensor.cursors['*']==1
    finally:session.close()


def test_markers_use_final_researcher_location_and_survive_later_tracking_changes(config):
    config['order']=[dict(condition='B',scenario_id='meal_01')]
    session=StudySession(config,'fixed_points')
    try:
        session.prepare_trial();session.begin()
        event=sample(session,manual=(75,172))
        assert event.researcher_corrected and event.food_component_label=='tofu'
        expected=[dict(sample_id=1,result='POSITIVE',point=[75,172])]
        assert participant_markers(session)==expected
        session.runtime.frame.index+=50
        for c in session.runtime.components:
            c.mask[:]=False;c.uncertain=True;c.tracking_status='LOST'
        assert participant_markers(session)==expected
    finally:session.close()


def test_unconfirmed_cancelled_and_unlocated_events_never_invent_markers(config):
    config['order']=[dict(condition='B',scenario_id='meal_01')]
    session=StudySession(config,'final_only')
    try:
        session.prepare_trial();session.begin()
        session.sample_start();session.sample_complete()
        assert participant_markers(session)==[] and participant_state(session)['history']==[]
        session.sample_review(False)
        event=sample(session)
        assert event.sample_id==2
        assert participant_markers(session)[0]['sample_id']==participant_state(session)['history'][0]['sample_id']==2
        original=list(session.runtime.sampler.samples)
        session.runtime.sampler.samples.append(replace(event,sample_id=3,researcher_confirmed=False))
        assert len(participant_state(session)['history'])==1
        session.runtime.sampler.samples.append(replace(event,sample_id=4,x=None,y=None))
        assert len(participant_state(session)['history'])==2 and len(participant_markers(session))==1
        session.runtime.sampler.samples=original
    finally:session.close()


@pytest.mark.parametrize('mode',['dry-run','live','webcam'])
@pytest.mark.parametrize('count',[0,2])
def test_shared_view_and_finish_trial_have_no_minimum_count_for_any_source(config,mode,count):
    # Mock input adapters share the real session and sample controller. The
    # existing recorded-video/webcam suites separately test their actual adapters.
    session=StudySession(config,'mode_'+mode+str(count),mode=mode,runtime_factory=lambda m,s,sensor,log:DryRunRuntime(s,sensor,log))
    try:
        session.prepare_trial();session.begin()
        for _ in range(count):sample(session)
        state=participant_state(session)
        assert state['sample_control']=='start' and state['can_finish'] and len(state['history'])==count
        session.finish_sampling();assert participant_state(session)['phase']=='DECISION'
        session.decide('EAT');assert participant_state(session)['phase']=='CONFIDENCE'
        session.confidence(50);assert participant_state(session)['phase']=='COMPLETE'
    finally:session.close()


def test_http_finish_sample_pending_is_neutral_and_researcher_privileges_stay_private(config):
    session=StudySession(config,'http_ui');session.prepare_trial();session.begin()
    entered=threading.Event();release=threading.Event();original=session.runtime.complete
    def slow_complete():
        entered.set();assert release.wait(5.);return original()
    session.runtime.complete=slow_complete
    host=StudyHost(config,session);server=make_server(host,0)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();host.worker.start()
    base=f'http://127.0.0.1:{server.server_address[1]}'
    def get():
        return json.load(urllib.request.urlopen(urllib.request.Request(base+'/participant/state',headers={'X-Study-Token':host.tokens['participant']})))
    def post(command,role='participant'):
        request=urllib.request.Request(base+f'/{role}/action',data=json.dumps(dict(command=command)).encode(),headers={'X-Study-Token':host.tokens[role]})
        return urllib.request.urlopen(request)
    def wait(predicate):
        end=time.monotonic()+4.
        while not predicate():
            assert time.monotonic()<end,host.error
            time.sleep(.005)
    try:
        assert post('sample_start').status==202
        wait(lambda:get().get('sample_control')=='finish' and not get()['sample_action_pending'])
        assert post('sample_complete').status==202 and entered.wait(1.)
        view=get();assert view['sample_action_pending'] and view['history']==[]
        assert not {'detection_status','tracking','busy','error'} & view.keys()
        with pytest.raises(urllib.error.HTTPError) as error:post('sample_complete')
        assert error.value.code==409
        for command in ('accept','reject','camera_freeze','key'):
            with pytest.raises(urllib.error.HTTPError) as error:post(command)
            assert error.value.code==403
        release.set();wait(lambda:get().get('sample_control')=='processing' and not get()['sample_action_pending'])
        assert get()['history']==[]
        assert post('accept','researcher').status==202
        wait(lambda:len(get()['history'])==1)
    finally:
        release.set();server.shutdown();server.server_close();thread.join()
        host.stop.set();host.worker.join(8.);assert not host.worker.is_alive()
