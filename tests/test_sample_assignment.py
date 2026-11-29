"""Explicit sample review gates results; failed CV still has a manual route."""
from copy import deepcopy
import csv
import json
import random

import numpy as np
import pytest

from src.experiment import StudySession, load_study, export_study
from src.experiment_presentation import participant_state
from src.experiment_server import StudyHost
from src.local_ground_truth import empty_truth
from src.models import Frame
from src.subregion_ground_truth import MODE, PieceNames
from tests.test_auto_sample_ui import NoChange
from tests.test_local_ground_truth import Located
from tools.validate_local_ground_truth import two_piece_fixture


def meal_session(tmp_path, plan=None, review_mode='guided', labels=None):
    config=load_study('configs/study_live_meal.yaml');config['output_dir']=str(tmp_path)
    config['sample_review_mode']=review_mode
    image,foods=two_piece_fixture()
    for c,label in zip(foods,labels or ['Rice','Broccoli','Potato','Sesame sprouts']):c.label=label
    config['scenarios']['meal_01'].update(components=[c.label for c in foods],ground_truth=empty_truth(MODE),
        name=', '.join(c.label for c in foods),
        sensor_plan=plan or dict(mode='probabilistic',false_negative_rate=0.,false_positive_rate=0.))
    session=StudySession(config,'assignment',mode='dry-run',order=[dict(condition='B',scenario_id='meal_01')])
    session.prepare_trial();runtime=session.runtime
    runtime.components=foods;runtime.frame=Frame(image.copy(),0,0.);runtime.image=image.copy();runtime.participant_background=image.copy()
    session.update_ground_truth('select_point',dict(component_id='component_03',x=100,y=170))
    session.update_ground_truth('confirm',{});session.begin()
    return session


def capture(session,detector=None,remove=False):
    runtime=session.runtime
    runtime.sampler.detector=detector or Located('component_03',[100,170])
    session.sample_start()
    components=[c.copy() for c in runtime.components];image=runtime.frame.image.copy()
    if remove:
        image[150:196,90:121]=30;components[2].mask[150:196,90:121]=False
    runtime.frame=Frame(image,runtime.frame.index+1,runtime.frame.timestamp+.1);runtime.components=components
    runtime.complete=lambda:runtime.sampler.complete(runtime.frame,runtime.components)
    session.sample_complete()
    return session.sample_assignment


def test_looks_correct_releases_only_final_confirmed_assignment(tmp_path):
    session=meal_session(tmp_path)
    try:
        review=capture(session);sensor=session.runtime.sampler.sensor
        assert review.state()['display_name']=='Potato piece 2'
        assert sensor.measurement_count==0 and sensor.last_evaluation is None
        assert participant_state(session)['sample_control']=='processing' and not participant_state(session)['history']
        event=session.sample_review()
        assert event.sensor_result=='POSITIVE' and event.researcher_confirmed
        assert event.to_dict()['assignment_source']=='automatic_confirmed' and not event.to_dict()['researcher_intervention']
        assert sensor.measurement_count==1 and participant_state(session)['available']
        assert event.comparison_metadata['simulated_sensor']['probability_draw']==random.Random(7).random()
        assert event.to_dict()['automatic_subregion_id']==event.to_dict()['final_subregion_id']
        with pytest.raises(ValueError):session.sample_review()
        assert sensor.measurement_count==1
    finally:session.close()


def test_food_change_preserves_plausible_point_and_logs_original_assignment(tmp_path):
    session=meal_session(tmp_path)
    try:
        review=capture(session,Located('component_01',[100,170]))
        review.choose_food('component_03')
        assert review.position==[100,170] and review.state()['can_confirm']
        event=session.sample_review();record=event.to_dict()
        assert record['automatic_component']['label']=='Rice' and record['final_component']['label']=='Potato'
        assert record['automatic_position']==record['final_position']==[100,170]
        assert record['assignment_source']=='food_corrected' and record['researcher_intervention']
        assert event.sensor_result=='POSITIVE'
    finally:session.close()


def test_food_without_matching_position_requires_click_not_fabricated_centroid(tmp_path):
    session=meal_session(tmp_path)
    try:
        review=capture(session,Located('component_01',[70,60]));review.choose_food('component_03')
        assert review.position is None and not review.state()['can_confirm']
        with pytest.raises(ValueError):session.sample_review()
        assert session.runtime.sampler.sensor.measurement_count==0
        review.click(100,170);event=session.sample_review()
        assert event.food_component_label=='Potato' and event.sensor_result=='POSITIVE'
    finally:session.close()


@pytest.mark.parametrize('missing',[False,True])
def test_location_click_handles_removed_piece_and_failed_detection(tmp_path,missing):
    session=meal_session(tmp_path)
    try:
        review=capture(session,NoChange() if missing else Located('component_03',[55,170]),remove=True)
        if not review.editing_location:review.change_location()
        assert review.source=='before' and not session.runtime.components[2].mask[170,100]
        with pytest.raises(ValueError):review.click(0,0)
        review.click(100,170)
        assert review.state()['display_name']=='Potato piece 2'
        assert not session.runtime.sampler.sensor.measurement_count
        event=session.sample_review();record=event.to_dict()
        assert event.sensor_result=='POSITIVE' and record['final_position']==[100,170]
        assert record['assignment_evidence']=='before' and event.coordinate_frame=='before_tracking_view'
        assert record['assignment_source']==('fully_manual' if missing else 'location_corrected')
        assert event.comparison_metadata['ground_truth_snapshot']['frame_index']==event.frame_index
        assert record['automatic_component']['id']==('UNKNOWN' if missing else 'component_03')
        assert record['automatic_position']==(None if missing else [55,170])
        session.open_sample_correction(1)
        assert session.sample_correction.snapshot.frame.index==event.frame_index
        assert session.sample_correction.snapshot.components[2].mask[170,100]
    finally:session.close()


@pytest.mark.parametrize('plan',[
    dict(mode='scheduled',error_measurements=[1]),
    dict(mode='probabilistic',false_negative_rate=1.,false_positive_rate=1.),
])
def test_final_truth_then_planned_error_and_historical_replay_same_draw(tmp_path,plan):
    session=meal_session(tmp_path,plan)
    try:
        review=capture(session,NoChange(),remove=True);review.click(100,170)
        event=session.sample_review();sensor=session.runtime.sampler.sensor
        first=deepcopy(event.comparison_metadata['simulated_sensor']);rng=sensor.rng.getstate()
        assert event.sensor_result=='NEGATIVE' and first['expected_sensor_result']=='POSITIVE'
        assert first['sensor_classification']=='false_negative'
        session.open_sample_correction(1);session.correct_completed_sample(1,55,170,'component_03')
        final=event.comparison_metadata['simulated_sensor']
        assert final['sensor_classification']=='false_positive' and event.sensor_result=='POSITIVE'
        assert final['measurement_number']==first['measurement_number']==1
        assert final['probability_draw']==first['probability_draw']
        assert sensor.rng.getstate()==rng and sensor.measurement_count==1
    finally:session.close()


def test_private_stable_display_names_do_not_use_technical_suffixes():
    names=PieceNames()
    first=dict(subregion_id='component_03_region_016',component_id='component_03',component_label='Potato')
    second={**first,'subregion_id':'component_03_region_032'}
    assert names.name(first)=='Potato piece 1' and names.name(second)=='Potato piece 2'
    assert names.name(first)=='Potato piece 1'


def test_assignment_exception_is_recoverable_without_repeating_capture(tmp_path):
    class Broken:
        def compare(self,*args):raise RuntimeError('CV fixture failure')
    session=meal_session(tmp_path)
    try:
        review=capture(session,Broken());review.click(100,170)
        event=session.sample_review()
        assert event.sensor_result=='POSITIVE'
        assert event.comparison_metadata['automatic_detection_status']=='ASSIGNMENT_UNAVAILABLE'
        assert session.runtime.sampler.sensor.measurement_count==1
    finally:session.close()


def test_uncertain_identity_requires_explicit_captured_piece_review(tmp_path):
    session=meal_session(tmp_path)
    try:
        setup=session.ground_truth_setup;setup.latched.add('allergen_region_001');setup._remember()
        review=capture(session,NoChange());review.click(100,170)
        with pytest.raises(ValueError,match='needs review'):session.sample_review()
        assert session.runtime.sampler.sensor.measurement_count==0
        review.choose_identity(setup.data['contaminated_regions'][0]['subregion_id'])
        event=session.sample_review()
        assert event.sensor_result=='POSITIVE'
        assert event.to_dict()['ground_truth_tracking_status']=='RESEARCHER_CONFIRMED'
    finally:session.close()


def test_duplicate_start_does_not_lose_pending_assignment_and_legacy_click_is_staged(tmp_path):
    session=meal_session(tmp_path)
    try:
        review=capture(session,NoChange())
        with pytest.raises(ValueError):session.sample_start('participant')
        assert session.sample_assignment is review
        with pytest.raises(ValueError):session.prepare_trial()
        assert session.sample_assignment is review
        host=StudyHost(session.record.config,session)
        host.dispatch('researcher','sample_override',dict(x=100,y=170,component_id='component_03'))
        assert session.sample_assignment.position==[100,170]
        assert session.runtime.sampler.sensor.measurement_count==0
        assert session.runtime.sampler.pending.selected_region_index is None
        assert session.sample_review().sensor_result=='POSITIVE'
    finally:session.close()


def test_trial_cancel_clears_assignment_without_drawing_result(tmp_path):
    session=meal_session(tmp_path)
    try:
        capture(session,NoChange());session.cancel_trial()
        assert session.sample_assignment is None and session.runtime.sampler.pending is None
        assert session.runtime.sampler.sensor.measurement_count==0
    finally:session.close()


def test_assignment_endpoints_privacy_and_csv(tmp_path):
    session=meal_session(tmp_path);host=StudyHost(session.record.config,session)
    try:
        capture(session,NoChange());host.dispatch('researcher','assignment_location',dict(x=100,y=170))
        for condition in ('A','B'):
            state=participant_state(session,condition)
            assert state['sample_control']=='processing' and state['history']==[]
            assert not any(word in json.dumps({k:v for k,v in state.items() if k!='wording'}) for word in ['subregion','ground_truth','researcher'])
        host.dispatch('researcher','accept',{})
        final=session.runtime.sampler.samples[0].to_dict()
        assert final['automatic_component']['id']=='UNKNOWN' and final['final_component']['label']=='Potato'
        export_study(session.path,tmp_path/'export')
        with (tmp_path/'export/samples.csv').open() as stream:row=next(csv.DictReader(stream))
        assert row['assignment_source']=='fully_manual' and row['researcher_intervention']=='True'
        assert row['final_subregion_id']==final['final_subregion_id']
        for condition in ('A','B'):
            state=participant_state(session,condition)
            assert not any(word in json.dumps({k:v for k,v in state.items() if k!='wording'}) for word in ['researcher','automatic','correction','ground_truth','subregion'])
    finally:session.close()


def test_browser_compact_card_corrections_and_private_processing(tmp_path):
    import base64, os, threading
    from pathlib import Path
    from src.experiment_server import make_server
    from tools.validate_participant_ui import ChromePage
    if os.environ.get('RUN_RESEARCHER_BROWSER_TESTS')!='1':pytest.skip('Enable Chrome UI checks')
    chrome=Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
    if not chrome.exists():pytest.skip('Chrome is unavailable')
    session=meal_session(tmp_path);runtime=session.runtime;runtime.positions=[[100,170]]
    host=StudyHost(session.record.config,session)
    server=make_server(host,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();host.worker.start()
    page=a=b=None
    output=Path('results/sample_assignment_validation/browser');output.mkdir(parents=True,exist_ok=True)
    try:
        base=f'http://127.0.0.1:{server.server_address[1]}'
        page=ChromePage(chrome,base+'/researcher#'+host.tokens['researcher'])
        a=ChromePage(chrome,base+'/participant#'+host.view_tokens['A'])
        b=ChromePage(chrome,base+'/participant#'+host.view_tokens['B'])
        page.wait("state.trial?.phase==='SAMPLING'");a.wait('state.available');b.wait('state.available')
        page.evaluate("window.browserErrors=[];window.addEventListener('error',e=>browserErrors.push(e.message));window.addEventListener('unhandledrejection',e=>browserErrors.push(String(e.reason)))")
        def click(browser,selector,backend=False):
            browser.wait(f"document.querySelector({json.dumps(selector)}) && !document.querySelector({json.dumps(selector)}).disabled")
            point=browser.evaluate(f"(()=>{{let e=document.querySelector({json.dumps(selector)});e.scrollIntoView({{block:'center'}});let r=e.getBoundingClientRect();return {{x:r.x+r.width/2,y:r.y+r.height/2}}}})()")
            sequence=host.action_sequence
            for kind in ('mousePressed','mouseReleased'):browser.call('Input.dispatchMouseEvent',dict(type=kind,button='left',clickCount=1,**point))
            if backend:page.wait(f'state.action_feedback?.sequence>{sequence}');assert not host.error,host.error
        def point(x,y):
            page.wait("document.getElementById('research-meal').naturalWidth===320")
            xy=page.evaluate(f"(()=>{{let e=document.getElementById('research-meal');e.scrollIntoView({{block:'center'}});let r=e.getBoundingClientRect();return {{x:r.x+({x}+.5)*r.width/320,y:r.y+({y}+.5)*r.height/240}}}})()")
            for kind in ('mousePressed','mouseReleased'):page.call('Input.dispatchMouseEvent',dict(type=kind,button='left',clickCount=1,**xy))
            page.wait('state.sample_review.can_confirm');assert not host.error,host.error
        def pending(detector):
            runtime.sampler.detector=detector
            click(a,'#sample-control');a.wait("state.sample_control==='finish'")
            click(a,'#sample-control');page.wait("state.sample_review?.guided");a.wait("state.sample_control==='processing'")
            assert a.evaluate("document.getElementById('sample-control').textContent")=='Processing...'
            assert page.evaluate("[...document.querySelectorAll('#sample-assignment-card #assignment-main-actions button')].map(e=>e.textContent)")==['Looks correct','Change food','Change location']
            assert not page.evaluate("document.getElementById('normal-panel').innerText.includes('region_') || /Region \\d+/.test(document.getElementById('normal-panel').innerText)")
            for browser in (a,b):
                browser.wait("state.sample_control==='processing'")
                assert not browser.evaluate("Object.keys(state).some(k=>/assignment|researcher|ground_truth|confidence/.test(k))")
        def confirm(number):
            assert runtime.sampler.sensor.measurement_count==number-1
            click(page,'#sample-assignment-card [data-control=confirm]',True)
            for browser in (a,b):browser.wait(f'state.history.length==={number} && state.available')
            assert runtime.sampler.sensor.measurement_count==number
        pending(Located('component_03',[100,170]));confirm(1)
        pending(Located('component_01',[100,170]));click(page,'#change-sample-food')
        assert page.evaluate("[...document.querySelectorAll('#assignment-food-choices button')].map(e=>e.textContent)")==['Rice','Broccoli','Potato','Sesame sprouts']
        click(page,'[data-assignment-food="component_03"]',True);page.wait('state.sample_review.can_confirm');confirm(2)
        pending(Located('component_03',[55,170]));click(page,'#change-sample-location',True)
        page.wait("state.sample_review.editing_location && state.sample_review.evidence==='before'");point(100,170);confirm(3)
        # Actual removed pixels are unavailable in AFTER, but clickable in BEFORE.
        def removed():
            after=[c.copy() for c in runtime.components];after[2].mask[150:196,90:121]=False
            frame=Frame(runtime.frame.image.copy(),runtime.frame.index+1,runtime.frame.timestamp+.1)
            frame.image[150:196,90:121]=30
            runtime.frame=frame;runtime.components=after
            return runtime.sampler.complete(frame,after)
        runtime.complete=removed
        pending(NoChange())
        assert page.evaluate("document.getElementById('sample-assignment-card').innerText.includes('Please click where the sample was taken.')")
        point(100,170)
        page.evaluate('window.scrollTo(0,0)')
        (output/'researcher_review.png').write_bytes(base64.b64decode(page.call('Page.captureScreenshot',dict(format='png',captureBeyondViewport=True))['data']))
        (output/'participant_processing.png').write_bytes(base64.b64decode(b.call('Page.captureScreenshot',dict(format='png'))['data']))
        confirm(4)
        assert [s.to_dict()['assignment_source'] for s in runtime.sampler.samples]==['automatic_confirmed','food_corrected','location_corrected','fully_manual']
        assert all(s.sensor_result=='POSITIVE' for s in runtime.sampler.samples)
        assert not page.evaluate('browserErrors')
    finally:
        for browser in (b,a,page):
            if browser:browser.close()
        server.shutdown();server.server_close();thread.join(3.);host.stop.set();host.worker.join(5.)
