"""Local truth, disconnected semantic masks, provenance and private setup flow."""
from copy import deepcopy
import csv
import json

import cv2
import numpy as np
import pytest

from src.experiment import StudySession, export_study, load_study
from src.experiment_presentation import participant_image, participant_state, researcher_state
from src.experiment_server import StudyHost
from src.food_initialization import map_proposals
from src.local_ground_truth import LocalGroundTruthSetup, empty_truth, local_truth_at, polygon_mask
from src.models import ChangeRegion, FoodComponent
from src.researcher_setup import meal_configuration
from src.sensor_simulation import FoodRegionSensorSimulator
from src.tracked_change import SampleAssociation


def truth():
    return dict(mode='local_2d',confirmed=True,frame_size_wh=[320,240],
        contaminated_regions=[dict(region_id='allergen_region_001',component_id='component_03',
            component_label='Tofu',polygon=[[90,150],[120,150],[120,195],[90,195]])])


def sensor(plan=None, data=None):
    return FoodRegionSensorSimulator({label:dict(allergen_present=False) for label in
        ['Rice','Water spinach','Tofu','Kimchi']},'peanut',seed=7,plan=plan,ground_truth=data or truth())


@pytest.mark.parametrize('food,identifier,point,expected,inside',[
    ('Tofu','component_03',[100,170],'POSITIVE',True),
    ('Tofu','component_03',[90,170],'POSITIVE',True),
    ('Tofu','component_03',[55,170],'NEGATIVE',False),
    ('Rice','component_01',[100,170],'NEGATIVE',False),
])
def test_local_result_requires_both_semantic_food_and_polygon(food,identifier,point,expected,inside):
    source=sensor()
    assert source.result(food,component_id=identifier,position=point)==expected
    evaluation=source.last_evaluation
    assert evaluation['sample_inside_contaminated_region'] is inside
    assert evaluation['expected_sensor_result']==expected
    assert evaluation['ground_truth_status']=='RESOLVED'
    assert evaluation['ground_truth_region_id']==('allergen_region_001' if inside else None)


@pytest.mark.parametrize('position,reliable',[(None,True),([100,170],False),([float('nan'),10],True),([-1,10],True)])
def test_unreliable_or_missing_position_is_unresolved_not_guessed(position,reliable):
    source=sensor()
    assert source.result('Tofu',component_id='component_03',position=position,position_reliable=reliable)=='INVALID'
    assert source.last_evaluation['ground_truth_status']=='UNRESOLVED'
    assert source.last_evaluation['sample_inside_contaminated_region'] is None
    assert source.last_evaluation['expected_sensor_result'] is None


def test_clean_trial_has_no_local_contamination():
    data=truth();data['contaminated_regions']=[];source=sensor(data=data)
    assert source.result('Tofu',component_id='component_03',position=[100,170])=='NEGATIVE'
    assert source.last_evaluation['ground_truth_region_id'] is None


def test_multiple_local_areas_share_one_semantic_food():
    data=truth()
    data['contaminated_regions'].append(dict(region_id='allergen_region_002',component_id='component_03',
        component_label='Tofu',polygon=[[40,150],[70,150],[70,195],[40,195]]))
    source=sensor(data=data)
    assert source.result('Tofu',component_id='component_03',position=[55,170])=='POSITIVE'
    assert source.last_evaluation['ground_truth_region_id']=='allergen_region_002'
    assert source.result('Tofu',component_id='component_03',position=[100,170])=='POSITIVE'
    assert source.last_evaluation['ground_truth_region_id']=='allergen_region_001'


def test_unresolved_measurement_replays_its_original_false_negative():
    source=sensor(dict(mode='scheduled',error_measurements=[1]))
    assert source.result('Tofu',component_id='component_03')=='INVALID'
    original=deepcopy(source.last_evaluation)
    revised=source.replay('Tofu',original,component_id='component_03',position=[100,170])
    assert revised['sensor_result']=='NEGATIVE' and revised['expected_sensor_result']=='POSITIVE'
    assert revised['sensor_classification']=='false_negative' and revised['measurement_number']==1
    assert source.measurement_count==1


@pytest.mark.parametrize('plan',[
    dict(mode='scheduled',error_measurements=[1,2]),
    dict(mode='probabilistic',false_negative_rate=1.,false_positive_rate=1.),
])
def test_local_fp_fn_and_replay_keep_measurement_and_random_draw(plan):
    source=sensor(plan)
    assert source.result('Tofu',component_id='component_03',position=[100,170])=='NEGATIVE'
    first=deepcopy(source.last_evaluation)
    assert first['sensor_classification']=='false_negative'
    assert source.result('Tofu',component_id='component_03',position=[55,170])=='POSITIVE'
    state=source.rng.getstate();cursors=dict(source.cursors)
    revised=source.replay('Tofu',first,component_id='component_03',position=[55,170])
    assert revised['sensor_classification']=='false_positive'
    assert revised['measurement_number']==first['measurement_number']==1
    assert revised['probability_draw']==first['probability_draw']
    assert source.measurement_count==2 and source.rng.getstate()==state and dict(source.cursors)==cursors


class Located:
    def __init__(self, component_id, point):self.component_id,self.point=component_id,point
    def compare(self,before,after,old,components,history):
        if self.point is None:
            return SampleAssociation('FOOD_IDENTIFIED',self.component_id,[],[],[],dict(warnings=[],location_status='UNCERTAIN'))
        component=next(c for c in components if c.component_id==self.component_id)
        x,y=self.point;mask=np.zeros(after.image.shape[:2],bool);mask[y,x]=True
        region=ChangeRegion(component.component_id,component.label,x,y,[x,y,x+1,y+1],1,1/component.area,1.)
        return SampleAssociation('DETECTED',component.component_id,[region],[mask],[],dict(warnings=[],location_status='ESTIMATED'))


def fixture_session(tmp_path,plan=None):
    config=load_study('configs/study_live_meal.yaml');config['output_dir']=str(tmp_path);config['sample_review_mode']='automatic'
    scenario=config['scenarios']['meal_01']
    scenario['components']=['Rice','Water spinach','Tofu','Kimchi']
    scenario['ground_truth']=empty_truth();scenario['sensor_plan']=plan or dict(mode='correct')
    session=StudySession(config,'local',mode='dry-run',order=[dict(condition='B',scenario_id='meal_01')])
    session.prepare_trial()
    runtime=session.runtime
    # Two visible tofu pieces, one unchanged semantic object/channel.
    tofu=runtime.components[2];tofu.mask[:]=False
    tofu.mask[150:196,40:71]=True;tofu.mask[150:196,90:121]=True
    runtime.image[150:196,40:121]=(55,45,30)
    runtime.image[tofu.mask]=(160,185,215)
    runtime.participant_background=runtime.image.copy()
    runtime.frame.image=runtime.image.copy()
    runtime.positions=[[55,170],[100,170],[70,60]]
    return session


def confirm_tofu_area(session):
    session.update_ground_truth('trial',dict(contaminated=True))
    session.update_ground_truth('draw',dict(component_id='component_03'))
    for x,y in ((90,150),(120,150),(120,195),(90,195)):
        session.update_ground_truth('point',dict(x=x,y=y))
    session.update_ground_truth('save',{})
    session.update_ground_truth('confirm',{})


def sample(session,identifier,point):
    session.runtime.sampler.detector=Located(identifier,point)
    session.sample_start();return session.sample_complete()


def test_tofu_pieces_stay_one_component_and_auto_merges_proposals():
    a=np.zeros((60,100),bool);b=a.copy();a[5:25,5:25]=True;b[35:55,70:90]=True
    merged,_=map_proposals([FoodComponent('raw_a','Tofu',a),FoodComponent('raw_b','Tofu',b)],['Tofu'],a.shape)
    assert len(merged)==1 and merged[0].label=='Tofu'
    assert np.array_equal(merged[0].mask,a|b)
    from src.live_cutie import live_channels
    ordered,channels=live_channels(merged)
    assert channels.shape==(1,60,100) and ordered[0].component_id=='component_01'
    assert np.array_equal(channels[0].astype(bool),a|b)


def test_local_workflow_results_and_audit_export(tmp_path):
    session=fixture_session(tmp_path)
    try:
        with pytest.raises(ValueError,match='Confirm ground truth'):session.begin()
        confirm_tofu_area(session);session.begin()
        events=[sample(session,'component_03',[55,170]),sample(session,'component_03',[100,170]),sample(session,'component_01',[70,60])]
        assert [e.sensor_result for e in events]==['NEGATIVE','POSITIVE','NEGATIVE']
        assert len(session.runtime.components)==4 and session.runtime.components[2].label=='Tofu'
        assert cv2.connectedComponents(session.runtime.components[2].mask.astype('uint8'))[0]-1==2
        record=events[1].to_dict()
        assert record['semantic_component']=='Tofu'
        assert record['automatic_component']==record['final_component']==dict(id='component_03',label='Tofu')
        assert record['automatic_position']==record['final_position']==[100,170]
        assert record['ground_truth_region_id']=='allergen_region_001'
        assert record['true_sensor_state']==record['final_sensor_result']=='POSITIVE'
        assert record['component_source']==record['position_source']=='automatic'
        export_study(session.path,tmp_path/'export')
        with (tmp_path/'export/samples.csv').open() as stream:rows=list(csv.DictReader(stream))
        assert rows[1]['ground_truth_region_id']=='allergen_region_001'
        assert json.loads(rows[1]['final_position'])==[100,170]
        with pytest.raises(ValueError,match='initial meal setup'):session.update_ground_truth('clear',{})
    finally:session.close()


def test_position_and_component_override_recalculate_without_redraw(tmp_path):
    session=fixture_session(tmp_path,dict(mode='probabilistic',false_negative_rate=0.,false_positive_rate=0.))
    try:
        confirm_tofu_area(session);session.begin()
        event=sample(session,'component_03',[55,170]);source=session.runtime.sampler.sensor
        automatic=deepcopy(event.to_dict());draw=source.last_evaluation['probability_draw'];rng=source.rng.getstate()
        session.open_sample_correction(1)
        session.correct_completed_sample(1,100,170,'component_03')
        assert event.sensor_result=='POSITIVE' and event.to_dict()['sample_inside_contaminated_region'] is True
        assert event.to_dict()['component_source']=='automatic' and event.to_dict()['position_source']=='researcher_override'
        session.correct_completed_sample(1,70,60,'component_01')
        assert event.sensor_result=='NEGATIVE' and event.to_dict()['sample_inside_contaminated_region'] is False
        record=event.to_dict()
        assert record['automatic_component']==automatic['automatic_component']
        assert record['automatic_position']==[55,170] and record['final_position']==[70,60]
        assert record['final_component']==dict(id='component_01',label='Rice')
        assert record['component_source']==record['position_source']=='researcher_override'
        assert source.measurement_count==1 and source.rng.getstate()==rng
        assert event.comparison_metadata['simulated_sensor']['probability_draw']==draw
        assert len(event.comparison_metadata['correction_history'])==2
    finally:session.close()


def test_unknown_location_waits_for_override_without_blocking_participant(tmp_path):
    session=fixture_session(tmp_path)
    try:
        confirm_tofu_area(session);session.begin()
        event=sample(session,'component_03',None)
        assert event.sensor_result=='INVALID' and event.to_dict()['ground_truth_status']=='UNRESOLVED'
        assert participant_state(session)['available']
        assert researcher_state(session)['sample_history'][0]['ground_truth_status']=='UNRESOLVED'
        assert 'sample location' in researcher_state(session)['next_result']
        session.open_sample_correction(1);session.correct_completed_sample(1,100,170,'component_03')
        assert event.sensor_result=='POSITIVE' and event.to_dict()['ground_truth_status']=='RESOLVED'
        assert event.to_dict()['automatic_position'] is None and event.to_dict()['final_position']==[100,170]
        assert session.runtime.sampler.sensor.measurement_count==1
    finally:session.close()


def test_ground_truth_never_changes_participant_pixels_or_payload(tmp_path):
    session=fixture_session(tmp_path)
    try:
        before_a=deepcopy(participant_state(session,'A'));before_b=deepcopy(participant_state(session,'B'))
        pixels_a=participant_image(session,'A');pixels_b=participant_image(session,'B')
        confirm_tofu_area(session)
        assert participant_state(session,'A')==before_a and participant_state(session,'B')==before_b
        assert np.array_equal(pixels_a,participant_image(session,'A')) and np.array_equal(pixels_b,participant_image(session,'B'))
        host=StudyHost(session.record.config,session)
        for role in ('participant','participant_A','participant_B'):
            payload=json.dumps(host.snapshots[role])
            assert 'ground_truth' not in payload and 'allergen_region' not in payload and 'polygon' not in payload
        with pytest.raises(ValueError,match='Participant action'):host.dispatch('participant','ground_truth_clear',{})
        assert host.snapshots['researcher']['ground_truth']['confirmed']
    finally:session.close()


def test_researcher_can_change_clear_and_confirm_clean_trial(tmp_path):
    session=fixture_session(tmp_path)
    try:
        confirm_tofu_area(session);old=session.ground_truth_setup.data['contaminated_regions'][0]
        session.update_ground_truth('draw',dict(component_id='component_03',region_id=old['region_id']))
        for x,y in ((40,150),(70,150),(70,195),(40,195)):session.update_ground_truth('point',dict(x=x,y=y))
        session.update_ground_truth('save',{});session.update_ground_truth('confirm',{})
        assert session.ground_truth_setup.data['contaminated_regions'][0]['region_id']==old['region_id']
        assert local_truth_at(session.ground_truth_setup.data,'Tofu','component_03',[55,170])['allergen_present']
        session.update_ground_truth('trial',dict(contaminated=False));session.update_ground_truth('confirm',{})
        assert session.ground_truth_setup.data['contaminated_regions']==[]
        assert session.trial.scenario['ground_truth_decision']=='EAT'
        assert json.loads((session.logger.path/'ground_truth.json').read_text())['confirmed']
    finally:session.close()


def test_confirmation_is_bound_to_reviewed_food_masks_and_reference(tmp_path):
    session=fixture_session(tmp_path)
    try:
        confirm_tofu_area(session)
        session.runtime.components[2].mask[170,100]=False
        with pytest.raises(ValueError,match='confirm ground truth'):
            session.ground_truth_setup.ensure_ready(session.runtime.frame,session.runtime.components)
    finally:session.close()


def test_new_guided_local_mode_preserves_legacy_component_mode():
    config=load_study('configs/study_live_meal.yaml')
    local=meal_configuration(config,'meal_01',dict(ground_truth_mode='local_2d'),'webcam')
    assert local['scenarios']['meal_01']['ground_truth']==empty_truth()
    legacy=meal_configuration(local,'meal_01',dict(ground_truth_mode='per_food'),'webcam')
    assert 'ground_truth' not in legacy['scenarios']['meal_01'] and 'ground_truth' not in config['scenarios']['meal_01']


@pytest.mark.parametrize('points',[[[1,1],[2,2],[3,3]],[[True,1],[2,4],[4,1]],[[1,1],[200,4],[4,1]]])
def test_invalid_area_is_rejected(points):
    with pytest.raises(ValueError):polygon_mask(points,(100,100))


def test_browser_draws_private_area_tracks_one_tofu_id_and_recalculates_overrides(tmp_path,monkeypatch):
    import base64
    import os
    from pathlib import Path
    import threading
    from src.experiment_server import make_server
    from tests.test_guided_workflow import Detector
    from tests.test_live_camera import Source,Tracker,until
    from tools.validate_local_ground_truth import two_piece_fixture
    from tools.validate_participant_ui import ChromePage
    if os.environ.get('RUN_RESEARCHER_BROWSER_TESTS')!='1':pytest.skip('Set RUN_RESEARCHER_BROWSER_TESTS=1 for Chrome validation')
    chrome=Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
    if not chrome.exists():pytest.skip('Chrome not installed')
    config=load_study('configs/study_live_meal.yaml');config['output_dir']=str(tmp_path);config['sample_review_mode']='automatic'
    image,foods=two_piece_fixture();source=Source(image);tracker=Tracker()
    monkeypatch.setattr('src.camera_runtime.LiveCutieTracker',lambda *args:tracker)
    host=StudyHost(config,setup_mode='webcam',preview_factory=lambda settings:source)
    server=make_server(host,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();host.worker.start()
    page=a=b=None
    try:
        page=ChromePage(chrome,f'http://127.0.0.1:{server.server_address[1]}/researcher#{host.tokens["researcher"]}')
        page.wait("document.getElementById('setup') && state.camera_diagnostics?.camera?.connected")
        page.evaluate("window.browserErrors=[];addEventListener('error',e=>browserErrors.push(e.message));addEventListener('unhandledrejection',e=>browserErrors.push(String(e.reason)))")
        def click(browser,selector,backend=True):
            browser.wait(f"document.querySelector({json.dumps(selector)}) && !document.querySelector({json.dumps(selector)}).disabled")
            point=browser.evaluate(f"(()=>{{let b=document.querySelector({json.dumps(selector)});b.scrollIntoView({{block:'center'}});let r=b.getBoundingClientRect(),x=r.x+r.width/2,y=r.y+r.height/2;return {{x,y,visible:document.elementFromPoint(x,y)===b}}}})()")
            assert point.pop('visible'),selector;sequence=host.action_sequence
            browser.call('Input.dispatchMouseEvent',dict(type='mousePressed',button='left',clickCount=1,**point));browser.call('Input.dispatchMouseEvent',dict(type='mouseReleased',button='left',clickCount=1,**point))
            if backend:page.wait(f'state.action_feedback?.sequence>{sequence}');assert not host.error,host.error
        def image_click(x,y):
            point=page.evaluate(f"(()=>{{let b=document.getElementById('research-meal');b.scrollIntoView({{block:'center'}});let r=b.getBoundingClientRect(),w=Number(b.dataset.viewWidth),h=Number(b.dataset.viewHeight),s=Math.min(r.width/w,r.height/h);return {{x:r.x+(r.width-w*s)/2+{x+.5}*s,y:r.y+(r.height-h*s)/2+{y+.5}*s}}}})()")
            sequence=host.action_sequence
            page.call('Input.dispatchMouseEvent',dict(type='mousePressed',button='left',clickCount=1,**point));page.call('Input.dispatchMouseEvent',dict(type='mouseReleased',button='left',clickCount=1,**point))
            page.wait(f'state.action_feedback?.sequence>{sequence}');assert not host.error,host.error
        def command(command,data):
            sequence=host.action_sequence;page.evaluate(f"researcherRequest({json.dumps(command)},{json.dumps(data)})")
            page.wait(f'state.action_feedback?.sequence>{sequence}');assert not host.error,host.error
        page.evaluate("document.getElementById('ground-truth-mode').value='local_2d';updateFoodRegionCount()")
        assert page.evaluate("document.getElementById('ground-truth-mode').value")=='local_2d'
        assert page.evaluate("[...document.querySelectorAll('[data-allergen-present]')].every(el=>el.getClientRects().length===0)")
        page.evaluate("document.querySelector('#setup [name=participant_id]').value='LOCAL_UI';document.getElementById('experiment-condition').value='B'")
        page.evaluate(f"[...document.querySelectorAll('[data-region-label]')].forEach((el,index)=>el.value={json.dumps([c.label for c in foods])}[index])")
        # This fixture exercises legacy area editing, including clean/contaminated switching.
        page.evaluate("researcherRequest('setup',{...experimentSetupData(document.getElementById('setup')),sensor_plan:{mode:'correct'}})");page.wait("state.trial?.phase==='PREPARING'")
        session=host.session;runtime=session.runtime
        proposed=[c.copy() for c in foods];proposed[2].mask[:,80:]=False
        runtime.food_detector.factory=lambda:Detector(proposed)
        click(page,'#normal-panel [data-control=freeze]');click(page,'#normal-panel [data-control=detect_foods]')
        page.wait("state.mask_initialization.detection.state==='REVIEW'")
        click(page,'[data-food-id=component_03] [data-food-action=append]')
        for x,y in ((90,150),(120,150),(120,195),(90,195)):image_click(x,y)
        click(page,'#normal-panel [data-control=commit_polygon]')
        page.wait('state.mask_initialization.foods[2].region_count===2')
        assert len(runtime.review_components)==4
        click(page,'#normal-panel [data-control=review_all]')
        assert page.evaluate("document.querySelector('[data-control=accept_masks]').disabled")
        command('ground_truth_trial',dict(contaminated=True))
        page.evaluate("document.getElementById('ground-truth-food').value='component_03'")
        click(page,'#mark-allergen-area')
        for x,y in ((90,150),(120,150),(120,195),(90,195)):image_click(x,y)
        click(page,'#save-allergen-area');click(page,'#confirm-ground-truth')
        page.wait('state.ground_truth.confirmed')
        assert page.evaluate("document.getElementById('ground-truth-status').textContent")=='Ground truth ready'
        # Change and clear are real controls; a clean trial has no hidden zones.
        click(page,'[data-change-allergen-area]')
        for x,y in ((92,152),(118,152),(118,193),(92,193)):image_click(x,y)
        click(page,'#save-allergen-area')
        assert len(session.ground_truth_setup.data['contaminated_regions'])==1
        click(page,'[data-clear-allergen-area]')
        assert not session.ground_truth_setup.data['contaminated_regions']
        command('ground_truth_trial',dict(contaminated=False));click(page,'#confirm-ground-truth')
        assert session.trial.scenario['ground_truth_decision']=='EAT'
        command('ground_truth_trial',dict(contaminated=True))
        page.evaluate("document.getElementById('ground-truth-food').value='component_03'")
        click(page,'#mark-allergen-area')
        for x,y in ((90,150),(120,150),(120,195),(90,195)):image_click(x,y)
        click(page,'#save-allergen-area');click(page,'#confirm-ground-truth')
        output=Path('results/local_ground_truth_validation/browser');output.mkdir(parents=True,exist_ok=True)
        (output/'researcher_area.png').write_bytes(base64.b64decode(page.call('Page.captureScreenshot',dict(format='png',captureBeyondViewport=True))['data']))
        source.push(image);click(page,'#normal-panel [data-control=accept_masks]');page.wait('state.ready')
        assert [(c.component_id,c.label) for c in tracker.components]==[(c.component_id,c.label) for c in foods]
        assert cv2.connectedComponents(tracker.components[2].mask.astype('uint8'))[0]-1==2
        a=ChromePage(chrome,page.evaluate("participantURL('A')"));b=ChromePage(chrome,page.evaluate("participantURL('B')"))
        click(page,'#normal-panel [data-control=begin]');a.wait("state.phase==='SAMPLING'");b.wait("state.phase==='SAMPLING'")
        for identifier,point,expected in [('component_03',[55,170],'NEGATIVE'),('component_03',[100,170],'POSITIVE'),('component_01',[70,60],'NEGATIVE')]:
            runtime.sampler.detector=Located(identifier,point)
            packet=source.push(image);until(lambda:runtime.frame.index==packet.frame.index)
            click(b,'#sample-control',False);b.wait("state.sample_control==='finish'")
            packet=source.push(image);until(lambda:runtime.frame.index==packet.frame.index)
            count=len(runtime.sampler.samples);click(b,'#sample-control',False)
            b.wait(f'state.history.length==={count+1} && state.available')
            assert b.evaluate('state.history.at(-1).result')==expected
        click(page,'[data-correct-sample="1"]');page.wait('state.sample_correction')
        image_click(100,170);b.wait("state.history[0].result==='POSITIVE'")
        event=runtime.sampler.samples[0]
        assert event.to_dict()['automatic_position']==[55,170] and event.to_dict()['final_position']==[100,170]
        assert runtime.sampler.sensor.measurement_count==3
        for browser in (a,b):
            assert browser.evaluate("!JSON.stringify(state).includes('ground_truth') && !JSON.stringify(state).includes('allergen_region') && !JSON.stringify(state).includes('polygon')")
        assert a.evaluate("!document.getElementById('meal') && !document.getElementById('food-legend')")
        assert b.evaluate("state.food_legend.filter(food=>food.label==='Tofu').length") == 1
        (output/'participant_B.png').write_bytes(base64.b64decode(b.call('Page.captureScreenshot',dict(format='png',captureBeyondViewport=True))['data']))
        assert page.evaluate('browserErrors')==[]
    finally:
        for browser in (page,a,b):
            if browser:browser.close()
        host.stop.set();server.shutdown();server.server_close();thread.join(2.);host.worker.join(3.)
