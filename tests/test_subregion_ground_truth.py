"""Moving truth uses semantic-preserving subregions and immutable AFTER geometry."""
from copy import deepcopy

import numpy as np
import pytest

from src.local_ground_truth import empty_truth
from src.models import Frame
from src.sensor_simulation import FoodRegionSensorSimulator
from src.subregion_ground_truth import MODE,SubregionGroundTruthSetup,moving_truth_at,subregion_at
from tools.validate_local_ground_truth import two_piece_fixture


def setup_moving(partial=False):
    image,foods=two_piece_fixture();frame=Frame(image,0,0.)
    setup=SubregionGroundTruthSetup(empty_truth(MODE));setup.prepare_reference(frame,foods)
    second=next(r for r in setup.registry.public_records() if r['component_id']=='component_03' and r['number']==2)
    setup.select('component_03',second['subregion_id'],foods)
    if partial:
        setup.begin('component_03',foods)
        for x,y in ((96,156),(110,156),(110,185),(96,185)):setup.point(x,y,image.shape[:2])
        setup.save_area(frame,foods)
    setup.confirm(frame,foods)
    return setup,image,foods,second['subregion_id']


def moved(foods,dx):
    result=[c.copy() for c in foods]
    result[2].mask[:]=False;result[2].mask[150:196,40:71]=True;result[2].mask[150:196,90+dx:121+dx]=True
    return result


def advance(setup,image,foods,count=4):
    for index in range(1,count+1):
        current=moved(foods,8*index);frame=Frame(image,index,index/10)
        setup.observe(frame,current)
    return frame,current,setup.capture(frame,current)


def query(setup,context,point,food='Tofu',component='component_03',override=None):
    return moving_truth_at(setup.data,context,food,component,point,override=override)


def test_one_semantic_food_keeps_two_stable_internal_ids_while_moving():
    setup,image,foods,identifier=setup_moving();frame,current,context=advance(setup,image,foods)
    regions=[r for r in context['subregions'] if r['component_id']=='component_03' and r['visible']]
    assert len(regions)==2 and len({r['subregion_id'] for r in regions})==2
    assert all(r['component_label']=='Tofu' for r in regions)
    assert subregion_at(context,'component_03',[132,170])[0]==identifier
    assert len(current)==4 and current[2].component_id=='component_03'
    assert query(setup,context,[100,170])['allergen_present'] is False  # Old location is empty.
    assert query(setup,context,[132,170])['allergen_present'] is True
    assert query(setup,context,[55,170])['allergen_present'] is False
    assert query(setup,context,[70,60],'Rice','component_01')['allergen_present'] is False


def test_partial_area_moves_in_mask_local_normalized_coordinates():
    setup,image,foods,_=setup_moving(partial=True);_,_,context=advance(setup,image,foods)
    binding=setup.data['contaminated_regions'][0]
    assert 'polygon' not in binding and binding['local_polygon']
    assert all(0<=value<=1 for point in binding['local_polygon'] for value in point)
    assert query(setup,context,[135,170])['allergen_present'] is True
    assert query(setup,context,[150,170])['allergen_present'] is False
    assert query(setup,context,[103,170])['allergen_present'] is False


@pytest.mark.parametrize('change',['lost','split','merged','deformed'])
def test_loss_split_merge_and_strong_deformation_require_review(change):
    setup,image,foods,identifier=setup_moving();current=[c.copy() for c in foods]
    if change=='lost':current[2].mask[:,80:]=False
    elif change=='split':current[2].mask[150:196,104:108]=False
    elif change=='merged':current[2].mask[165:180,65:95]=True
    else:current[2].mask[110:196,90:135]=True
    frame=Frame(image,1,.1);context=setup.capture(frame,current)
    assert setup.state()['tracking_status']=='UNCERTAIN'
    assert setup.state()['tracking_warning']=='Allergen region tracking uncertain. Please review.'
    assert query(setup,context,[100,170])['allergen_present'] is None
    assert query(setup,context,[55,170])['ground_truth_status']=='UNRESOLVED'
    assert query(setup,context,[70,60],'Rice','component_01')['allergen_present'] is False


def test_occlusion_reappearance_does_not_silently_reassign_contamination():
    setup,image,foods,identifier=setup_moving()
    hidden=[c.copy() for c in foods];hidden[2].mask[:,80:]=False
    setup.observe(Frame(image,1,.1),hidden)
    current=moved(foods,8);frame=Frame(image,2,.2);context=setup.capture(frame,current)
    assert setup.state()['tracking_status']=='UNCERTAIN'
    assert query(setup,context,[108,170])['allergen_present'] is None
    new_id=subregion_at(context,'component_03',[108,170])[1]['subregion_id']
    assert new_id!=identifier
    setup.select('component_03',new_id,current);setup.confirm(frame,current)
    context=setup.capture(frame,current)
    assert setup.state()['tracking_status']=='TRACKING'
    assert query(setup,context,[108,170])['allergen_present'] is True


def test_captured_context_survives_later_motion_and_reconfirmation():
    setup,image,foods,identifier=setup_moving();context0=setup.capture(Frame(image,0,0.),foods)
    frame,current,context4=advance(setup,image,foods)
    assert query(setup,context0,[100,170])['allergen_present'] is True
    assert query(setup,context4,[100,170])['allergen_present'] is False
    assert context0['frame_index']==0 and context4['frame_index']==4
    assert query(setup,context0,[132,170])['allergen_present'] is False
    setup.set_contaminated(False);setup.confirm(frame,current)
    assert query(setup,context0,[100,170])['allergen_present'] is True


def test_historical_subregion_override_resolves_identity_without_live_rebinding():
    setup,image,foods,identifier=setup_moving()
    hidden=[c.copy() for c in foods];hidden[2].mask[:,80:]=False
    setup.observe(Frame(image,1,.1),hidden)
    current=moved(foods,8);context=setup.capture(Frame(image,2,.2),current)
    assert query(setup,context,[108,170])['allergen_present'] is None
    revised=query(setup,context,[108,170],override=identifier)
    assert revised['allergen_present'] is True and revised['final_subregion_id']==identifier
    assert revised['ground_truth_tracking_status']=='RESEARCHER_CONFIRMED'
    assert setup.state()['tracking_status']=='UNCERTAIN'


@pytest.mark.parametrize('plan',[dict(mode='scheduled',error_measurements=[1]),
    dict(mode='probabilistic',false_negative_rate=1.,false_positive_rate=1.)])
def test_moving_sensor_fp_fn_position_override_reuses_same_draw(plan):
    setup,image,foods,_=setup_moving();_,_,context=advance(setup,image,foods)
    sensor=FoodRegionSensorSimulator({c.label:dict(allergen_present=False) for c in foods},'peanut',7,plan,setup.data)
    assert sensor.result('Tofu',component_id='component_03',position=[132,170],ground_truth_context=context)=='NEGATIVE'
    initial=deepcopy(sensor.last_evaluation);rng=sensor.rng.getstate()
    corrected=sensor.replay('Tofu',initial,component_id='component_03',position=[55,170],ground_truth_context=context)
    assert corrected['sensor_result']=='POSITIVE' and corrected['sensor_classification']=='false_positive'
    assert corrected['measurement_number']==1 and corrected['probability_draw']==initial['probability_draw']
    assert sensor.measurement_count==1 and sensor.rng.getstate()==rng


def test_no_matching_frame_or_unknown_position_is_unresolved():
    setup,image,foods,_=setup_moving();advance(setup,image,foods)
    unavailable=setup.capture(Frame(image,2,.2001),foods)
    assert unavailable['confirmed'] is False
    assert query(setup,unavailable,[100,170])['allergen_present'] is None
    assert query(setup,setup.capture(Frame(image,4,.4),moved(foods,32)),None)['allergen_present'] is None


def test_same_frame_mask_correction_replaces_live_geometry_but_not_saved_sample():
    setup,image,foods,_=setup_moving();frame=Frame(image,0,0.)
    captured=setup.capture(frame,foods)
    corrected=[c.copy() for c in foods];corrected[2].mask[150:174,90:121]=False
    revised=setup.capture(frame,corrected)
    assert revised['tracking']['allergen_region_001']=='UNCERTAIN'
    assert captured['tracking']['allergen_region_001']=='TRACKING'
    duplicate=setup.capture(frame,[c.copy() for c in corrected])
    assert duplicate==revised
    setup.set_contaminated(False)
    assert setup.capture(frame,corrected)['confirmed'] is False


def test_study_override_uses_captured_subregions_after_live_motion(tmp_path):
    from src.experiment import StudySession,load_study,export_study
    from src.experiment_presentation import participant_state,participant_image
    from tests.test_local_ground_truth import Located
    import csv,json
    config=load_study('configs/study_live_meal.yaml');config['output_dir']=str(tmp_path);config['sample_review_mode']='automatic'
    image,foods=two_piece_fixture();scenario=config['scenarios']['meal_01']
    scenario.update(components=[c.label for c in foods],ground_truth=empty_truth(MODE),
        sensor_plan=dict(mode='probabilistic',false_negative_rate=0.,false_positive_rate=0.))
    session=StudySession(config,'moving',mode='dry-run',order=[dict(condition='B',scenario_id='meal_01')])
    try:
        session.prepare_trial();runtime=session.runtime
        runtime.image=image.copy();runtime.frame.image=image.copy();runtime.participant_background=image.copy()
        runtime.components=foods;runtime.positions=[[55,170]]
        pixels=participant_image(session,'B').copy()
        session.update_ground_truth('select_point',dict(component_id='component_03',x=100,y=170));session.update_ground_truth('confirm',{})
        assert np.array_equal(pixels,participant_image(session,'B'))
        session.begin();runtime.sampler.detector=Located('component_03',[55,170])
        session.sample_start();event=session.sample_complete()
        assert event.sensor_result=='NEGATIVE' and event.to_dict()['automatic_subregion_id'].endswith('001')
        context=deepcopy(event.comparison_metadata['ground_truth_snapshot']);number=runtime.frame.index
        for index in range(1,5):
            runtime.components=moved(foods,index*8);runtime.frame=Frame(image,number+index,(number+index)/10)
            session.observe_ground_truth()
        assert query(session.ground_truth_setup,session.ground_truth_setup.capture(runtime.frame,runtime.components),[100,170])['allergen_present'] is False
        state=runtime.sampler.sensor.rng.getstate();draw=event.comparison_metadata['simulated_sensor']['probability_draw']
        session.open_sample_correction(1)
        target=context['bindings'][0]['subregion_id']
        session.correct_completed_sample(1,100,170,'component_03',target)
        assert event.sensor_result=='POSITIVE'
        record=event.to_dict()
        assert record['automatic_subregion_id'].endswith('001') and record['final_subregion_id']==target
        assert record['automatic_position']==[55,170] and record['final_position']==[100,170]
        assert record['subregion_source']=='researcher_override'
        assert event.comparison_metadata['ground_truth_snapshot']==context
        assert event.comparison_metadata['simulated_sensor']['probability_draw']==draw
        assert runtime.sampler.sensor.rng.getstate()==state and runtime.sampler.sensor.measurement_count==1
        assert 'subregion' not in json.dumps(participant_state(session,'B'))
        export_study(session.path,tmp_path/'export')
        with (tmp_path/'export/samples.csv').open() as stream:row=next(csv.DictReader(stream))
        assert row['final_subregion_id']==target and row['ground_truth_tracking_status']=='RESEARCHER_CONFIRMED'
    finally:session.close()


def test_browser_selects_moving_region_warns_reconfirms_and_keeps_truth_private(tmp_path,monkeypatch):
    import base64,json,os,threading
    from pathlib import Path
    from src.experiment import load_study
    from src.experiment_server import StudyHost,make_server
    from tests.test_guided_workflow import Detector
    from tests.test_live_camera import Source,Tracker,until
    from tests.test_local_ground_truth import Located
    from tools.validate_participant_ui import ChromePage
    if os.environ.get('RUN_RESEARCHER_BROWSER_TESTS')!='1':pytest.skip('Enable optional Chrome checks')
    chrome=Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
    if not chrome.exists():pytest.skip('Chrome not installed')
    config=load_study('configs/study_live_meal.yaml');config['output_dir']=str(tmp_path);config['sample_review_mode']='automatic'
    image,foods=two_piece_fixture();source=Source(image);tracker=Tracker()
    monkeypatch.setattr('src.camera_runtime.LiveCutieTracker',lambda *a:tracker)
    host=StudyHost(config,setup_mode='webcam',preview_factory=lambda cfg:source)
    server=make_server(host,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();host.worker.start()
    page=a=b=None
    try:
        page=ChromePage(chrome,f'http://127.0.0.1:{server.server_address[1]}/researcher#{host.tokens["researcher"]}')
        page.wait("document.getElementById('setup') && state.camera_diagnostics?.camera?.connected")
        page.evaluate("window.browserErrors=[];addEventListener('error',e=>browserErrors.push(e.message));addEventListener('unhandledrejection',e=>browserErrors.push(String(e.reason)))")
        def click(browser,selector,backend=True):
            browser.wait(f"document.querySelector({json.dumps(selector)}) && !document.querySelector({json.dumps(selector)}).disabled")
            point=browser.evaluate(f"(()=>{{let e=document.querySelector({json.dumps(selector)});e.scrollIntoView({{block:'center'}});let r=e.getBoundingClientRect();return {{x:r.x+r.width/2,y:r.y+r.height/2}}}})()")
            sequence=host.action_sequence
            browser.call('Input.dispatchMouseEvent',dict(type='mousePressed',button='left',clickCount=1,**point));browser.call('Input.dispatchMouseEvent',dict(type='mouseReleased',button='left',clickCount=1,**point))
            if backend:page.wait(f'state.action_feedback?.sequence>{sequence}');assert not host.error,host.error
        def image_click(x,y):
            point=page.evaluate(f"(()=>{{let e=document.getElementById('research-meal');e.scrollIntoView({{block:'center'}});let r=e.getBoundingClientRect(),w=Number(e.dataset.viewWidth),h=Number(e.dataset.viewHeight),s=Math.min(r.width/w,r.height/h);return {{x:r.x+(r.width-w*s)/2+{x+.5}*s,y:r.y+(r.height-h*s)/2+{y+.5}*s}}}})()")
            sequence=host.action_sequence
            page.call('Input.dispatchMouseEvent',dict(type='mousePressed',button='left',clickCount=1,**point));page.call('Input.dispatchMouseEvent',dict(type='mouseReleased',button='left',clickCount=1,**point))
            page.wait(f'state.action_feedback?.sequence>{sequence}');assert not host.error,host.error
        assert page.evaluate("document.getElementById('ground-truth-mode').value")=='subregion_2d'
        page.evaluate(f"[...document.querySelectorAll('[data-region-label]')].forEach((e,i)=>e.value={json.dumps([c.label for c in foods])}[i]);document.querySelector('#setup [name=participant_id]').value='MOVING_UI';document.getElementById('experiment-condition').value='B';document.getElementById('sensor-error-mode').value='probabilistic';updateSensorPlanControls();document.getElementById('false-negative-rate').value=0;document.getElementById('false-positive-rate').value=0")
        click(page,'#start-session');session=host.session;runtime=session.runtime
        runtime.food_detector.factory=lambda:Detector(foods)
        click(page,'[data-control=freeze]');click(page,'#normal-panel [data-control=detect_foods]')
        page.wait("state.mask_initialization.detection.state==='REVIEW'");click(page,'#normal-panel [data-control=review_all]')
        sequence=host.action_sequence
        page.evaluate("researcherRequest('ground_truth_trial',{contaminated:true})")
        page.wait(f'state.action_feedback?.sequence>{sequence}')
        page.evaluate("let e=document.getElementById('ground-truth-food');e.value='component_03';e.dispatchEvent(new Event('change'))")
        click(page,'#select-contaminated-region',False);image_click(100,170)
        target=session.ground_truth_setup.data['contaminated_regions'][0]['subregion_id']
        assert target.endswith('002')
        click(page,'#confirm-ground-truth');source.push(image)
        click(page,'#normal-panel [data-control=accept_masks]');page.wait('state.ready')
        a=ChromePage(chrome,page.evaluate("participantURL('A')"));b=ChromePage(chrome,page.evaluate("participantURL('B')"))
        click(page,'#normal-panel [data-control=begin]');b.wait("state.phase==='SAMPLING'")
        def emit(current):
            tracker.components=[c.copy() for c in current]
            rgb=image.copy();rgb[150:196,90:180]=(55,45,30);rgb[current[2].mask]=(160,185,215)
            packet=source.push(rgb)
            until(lambda:session.ground_truth_setup.registry.frame_index==packet.frame.index)
        current=foods
        def take(point,expected,identifier='component_03'):
            runtime.sampler.detector=Located(identifier,point);emit(current)
            click(b,'#sample-control',False);b.wait("state.sample_control==='finish'");emit(current)
            count=len(runtime.sampler.samples);click(b,'#sample-control',False)
            b.wait(f'state.history.length==={count+1} && state.available')
            assert b.evaluate('state.history.at(-1).result')==expected
        take([55,170],'NEGATIVE');take([100,170],'POSITIVE')
        for dx in (8,16,24,32):current=moved(foods,dx);emit(current)
        assert session.ground_truth_setup.state()['tracking_status']=='TRACKING'
        take([100,170],'NEGATIVE');take([132,170],'POSITIVE');take([55,170],'NEGATIVE');take([70,60],'NEGATIVE','component_01')
        occluded=[c.copy() for c in current];occluded[2].mask[150:174,122:153]=False
        emit(occluded);page.wait("state.ground_truth.tracking_status==='UNCERTAIN'")
        assert page.evaluate("document.getElementById('allergen-tracking-status').textContent.includes('Allergen region tracking uncertain. Please review.')")
        output=Path('results/moving_ground_truth_validation/browser');output.mkdir(parents=True,exist_ok=True)
        (output/'uncertain_warning.png').write_bytes(base64.b64decode(page.call('Page.captureScreenshot',dict(format='png',captureBeyondViewport=True))['data']))
        emit(current);click(page,'#review-allergen-region');page.wait('state.ground_truth.reviewing && state.ground_truth.editable')
        click(page,'#confirm-ground-truth');page.wait('!state.ground_truth.reviewing && state.ready')
        assert session.ground_truth_setup.state()['tracking_status']=='TRACKING'
        assert tracker.corrections==[]  # Ground-truth review does not alter CUTIE memory.
        old_draw=runtime.sampler.samples[0].comparison_metadata['simulated_sensor']['probability_draw']
        click(page,'[data-correct-sample="1"]');page.wait('state.sample_correction')
        page.evaluate(f"(()=>{{let e=document.getElementById('sample-subregion');e.value={json.dumps(target)};e.dispatchEvent(new Event('change'))}})()")
        image_click(100,170);b.wait("state.history[0].result==='POSITIVE'")
        event=runtime.sampler.samples[0]
        assert event.to_dict()['automatic_subregion_id'].endswith('001') and event.to_dict()['final_subregion_id']==target
        assert event.comparison_metadata['simulated_sensor']['probability_draw']==old_draw
        assert runtime.sampler.sensor.measurement_count==6
        for browser in (a,b):
            assert browser.evaluate("!JSON.stringify(state).includes('subregion') && !JSON.stringify(state).includes('ground_truth') && !JSON.stringify(state).includes('local_polygon')")
        assert b.evaluate("state.food_legend.filter(f=>f.label==='Tofu').length")==1
        assert a.evaluate("!document.getElementById('meal')")
        (output/'participant_B.png').write_bytes(base64.b64decode(b.call('Page.captureScreenshot',dict(format='png',captureBeyondViewport=True))['data']))
        assert page.evaluate('browserErrors')==[]
    finally:
        for browser in (page,a,b):
            if browser:browser.close()
        host.stop.set();server.shutdown();server.server_close();thread.join(2.);host.worker.join(3.)
