"""Qualified automatic release, conservative fallback and generic allergen setup."""
from copy import deepcopy
import csv
import json
import random

import numpy as np
import pytest

from src.experiment import export_study,load_study
from src.experiment_presentation import participant_state,researcher_state
from src.experiment_server import StudyHost
from src.models import ChangeRegion
from src.sample_assignment import SampleAssignmentReview
from tests.test_auto_sample_ui import NoChange
from tests.test_local_ground_truth import Located
from tests.test_sample_assignment import meal_session,capture


def assisted(tmp_path,plan=None):
    return meal_session(tmp_path,plan,review_mode='assisted',labels=['Rice','Broccoli','Potato','Sprouts'])


def test_clear_assignment_releases_without_researcher_and_logs_a_single_draw(tmp_path):
    session=assisted(tmp_path)
    try:
        assert capture(session) is None
        event=session.runtime.sampler.samples[0];record=event.to_dict();sensor=session.runtime.sampler.sensor
        assert event.sensor_result=='POSITIVE' and not event.researcher_confirmed
        assert record['assignment_source']=='automatic_accepted' and record['review_required'] is False
        assert record['researcher_intervention'] is False and record['assignment_status']=='ACCEPTED'
        assert record['automatic_component']==record['final_component']
        assert record['automatic_position']==record['final_position'] and record['final_subregion_id']
        assert sensor.measurement_count==1 and sensor.last_evaluation['probability_draw']==random.Random(7).random()
        assert participant_state(session)['available'] and participant_state(session)['history'][0]['result']=='POSITIVE'
        export_study(session.path,tmp_path/'export')
        with (tmp_path/'export/samples.csv').open() as f:row=next(csv.DictReader(f))
        assert row['assignment_source']=='automatic_accepted' and row['review_required']=='False'
    finally:session.close()


@pytest.mark.parametrize('problem',[
    'food','position','subregion','truth_tracking','competing_foods','competing_pieces','warnings','missing_truth','unresolved','live_warning',
    'tracking_status','region_status','registration',
])
def test_existing_uncertainty_causes_review_without_drawing_result(tmp_path,problem):
    session=meal_session(tmp_path)
    try:
        capture(session);sampler=session.runtime.sampler;p=sampler.pending
        context=p.analysis.metadata['ground_truth_snapshot'];target=context['bindings'][0]['subregion_id']
        if problem=='food':p.analysis.status='AMBIGUOUS'
        elif problem=='position':p.analysis.metadata['location_status']='UNCERTAIN'
        elif problem=='subregion':next(r for r in context['subregions'] if r['subregion_id']==target)['status']='UNCERTAIN'
        elif problem=='truth_tracking':context['tracking']['allergen_region_001']='UNCERTAIN'
        elif problem=='competing_foods':p.analysis.candidates=[dict(component_id=i,score=1.,region_indices=[0]) for i in ('component_03','component_01')]
        elif problem=='competing_pieces':
            mask=np.zeros(p.after.frame.image.shape[:2],bool);mask[170,55]=True
            p.analysis.regions.append(ChangeRegion('component_03','Potato',55,170,[55,170,56,171],1,0.,.5));p.analysis.region_masks.append(mask)
        elif problem=='warnings':p.analysis.metadata['blocking_warnings']=['Tracking needs review']
        elif problem=='missing_truth':p.analysis.metadata['ground_truth_snapshot']=None
        elif problem=='unresolved':p.analysis.metadata['ground_truth_status']='UNRESOLVED'
        elif problem=='tracking_status':p.after.components[2].tracking_status='UNCERTAIN'
        elif problem=='region_status':p.analysis.regions[0].status='AMBIGUOUS'
        elif problem=='registration':p.analysis.metadata['localization_alignment_valid']={'component_03':False}
        review=SampleAssignmentReview(sampler,assisted=True,tracking_warning=problem=='live_warning')
        assert review.review_required and review.review_reasons
        assert review.state()['assignment_status']=='NEEDS_REVIEW'
        assert p.analysis.metadata['researcher_review']['review_required'] is True
        assert not sampler.samples and sampler.sensor.measurement_count==0
        with pytest.raises(ValueError):review.confirm(automatic=True)
    finally:session.close()


def test_review_without_geometry_edits_counts_as_researcher_confirmation(tmp_path):
    class Reviewable(Located):
        def compare(self,*args):
            result=super().compare(*args);result.metadata['warnings']=['Location evidence needs review'];return result
    session=assisted(tmp_path)
    try:
        review=capture(session,Reviewable('component_03',[100,170]));assert review.review_required
        assert participant_state(session)['sample_control']=='processing'
        event=session.sample_review();record=event.to_dict()
        assert record['assignment_source']=='researcher_confirmed' and record['researcher_intervention'] is True
        assert record['review_required'] is True and not event.researcher_corrected
        assert event.sensor_result=='POSITIVE'
    finally:session.close()


@pytest.mark.parametrize('identity',[True,False])
def test_removed_pixel_uses_before_only_with_existing_verified_identity_alignment(tmp_path,identity):
    session=assisted(tmp_path)
    try:
        runtime=session.runtime;sampler=runtime.sampler
        class Registered(Located):
            def compare(self,*args):
                result=super().compare(*args)
                result.metadata.update(association_strategy='owned_change_v2',
                    localization_alignment_valid={'component_01':True},
                    alignments={'component_01':dict(method='identity_appearance_verified',valid=True,
                        matrix=[[1.,0.,0. if identity else 4.],[0.,1.,0.]])})
                return result
        sampler.detector=Registered('component_01',[70,60]);session.sample_start()
        frame=deepcopy(runtime.frame);frame.index+=1;frame.timestamp+=.1
        foods=[c.copy() for c in runtime.components];foods[0].mask[55:66,65:76]=False
        runtime.frame=frame;runtime.components=foods;runtime.complete=lambda:sampler.complete(frame,foods)
        session.sample_complete()
        if identity:
            assert session.sample_assignment is None
            event=sampler.samples[0];record=event.to_dict()
            assert record['assignment_source']=='automatic_accepted' and not record['researcher_intervention']
            assert record['assignment_evidence']==record['automatic_position_evidence']=='before'
            assert record['automatic_position']==record['final_position']==[70,60]
            assert record['final_subregion_id'] and event.sensor_result=='NEGATIVE'
            assert not event.researcher_corrected and event.coordinate_frame=='before_tracking_view'
            assert event.comparison_metadata['automatic_before_owner_verified']
        else:
            assert session.sample_assignment.review_required and not sampler.samples
            assert sampler.sensor.measurement_count==0
    finally:session.close()


def test_whole_food_mode_without_local_truth_can_auto_accept(tmp_path):
    session=assisted(tmp_path)
    try:
        session.runtime.sampler.ground_truth_provider=None
        session.runtime.sampler.sensor.local_ground_truth=None
        capture(session)
        assert session.sample_assignment is None
        assert session.runtime.sampler.samples[0].to_dict()['assignment_source']=='automatic_accepted'
    finally:session.close()


@pytest.mark.parametrize('fallback',[False,True])
@pytest.mark.parametrize('plan',[
    dict(mode='scheduled',error_measurements=[1]),
    dict(mode='probabilistic',false_negative_rate=1.,false_positive_rate=1.),
])
def test_auto_and_corrected_results_keep_planned_sensor_errors(tmp_path,fallback,plan):
    session=assisted(tmp_path,plan)
    try:
        review=capture(session,NoChange() if fallback else None)
        if fallback:
            for condition in ('A','B'):
                state=participant_state(session,condition)
                assert state['sample_control']=='processing' and state['history']==[]
                exposed={k:v for k,v in state.items() if k!='wording'}
                assert not any(word in json.dumps(exposed) for word in ['researcher','subregion','confidence','ground_truth','assignment'])
            review.click(100,170);session.sample_review()
        event=session.runtime.sampler.samples[0];evaluation=deepcopy(event.comparison_metadata['simulated_sensor'])
        assert event.sensor_result=='NEGATIVE' and evaluation['sensor_classification']=='false_negative'
        assert event.to_dict()['assignment_source']==('fully_manual' if fallback else 'automatic_accepted')
        assert event.to_dict()['researcher_intervention'] is fallback
        sensor=session.runtime.sampler.sensor;rng=sensor.rng.getstate()
        session.open_sample_correction(1);session.correct_completed_sample(1,55,170,'component_03')
        revised=event.comparison_metadata['simulated_sensor']
        assert event.sensor_result=='POSITIVE' and revised['sensor_classification']=='false_positive'
        assert revised['measurement_number']==evaluation['measurement_number']==1
        assert revised['probability_draw']==evaluation['probability_draw'] and sensor.rng.getstate()==rng
        assert sensor.measurement_count==1
    finally:session.close()


def test_researcher_payload_and_setup_do_not_expose_a_named_target_allergen(tmp_path):
    config=load_study('configs/study_live_meal.yaml')
    assert config['sample_review_mode']=='assisted' and config['scenarios']['meal_01']['target_allergen']=='unspecified'
    host=StudyHost(config);assert 'target_allergen' not in json.dumps(host.snapshots['researcher'])
    session=assisted(tmp_path)
    try:
        assert 'target_allergen' not in json.dumps(researcher_state(session))
    finally:session.close()


def test_browser_auto_accept_quiet_ui_and_review_only_on_uncertainty(tmp_path):
    import base64,os,threading
    from pathlib import Path
    from src.experiment_server import make_server
    from tools.validate_participant_ui import ChromePage
    if os.environ.get('RUN_RESEARCHER_BROWSER_TESTS')!='1':pytest.skip('Enable Chrome UI checks')
    chrome=Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
    if not chrome.exists():pytest.skip('Chrome unavailable')
    session=assisted(tmp_path);runtime=session.runtime;runtime.positions=[[100,170]]
    host=StudyHost(session.record.config,setup_mode='dry-run')
    server=make_server(host,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    page=a=b=None;started=False
    output=Path('results/assisted_sampling_validation/browser');output.mkdir(parents=True,exist_ok=True)
    try:
        base=f'http://127.0.0.1:{server.server_address[1]}'
        page=ChromePage(chrome,base+'/researcher#'+host.tokens['researcher'])
        page.wait("document.getElementById('setup')")
        assert page.evaluate("document.getElementById('sample-review-mode').value")=='assisted'
        assert page.evaluate("!document.querySelector('[name=target_allergen]') && !document.body.innerText.includes('Target allergen')")
        page.evaluate("window.browserErrors=[];window.addEventListener('error',e=>browserErrors.push(e.message));window.addEventListener('unhandledrejection',e=>browserErrors.push(String(e.reason)));setupScenarioChanged()")
        host.session=session;host.publish();host.worker.start();started=True
        a=ChromePage(chrome,base+'/participant#'+host.view_tokens['A']);b=ChromePage(chrome,base+'/participant#'+host.view_tokens['B'])
        page.wait("state.trial?.phase==='SAMPLING'");a.wait('state.available');b.wait('state.available')
        def click(browser,selector,backend=False):
            browser.wait(f"document.querySelector({json.dumps(selector)}) && !document.querySelector({json.dumps(selector)}).disabled")
            point=browser.evaluate(f"(()=>{{let e=document.querySelector({json.dumps(selector)});e.scrollIntoView({{block:'center'}});let r=e.getBoundingClientRect();return {{x:r.x+r.width/2,y:r.y+r.height/2}}}})()")
            sequence=host.action_sequence
            for kind in ('mousePressed','mouseReleased'):browser.call('Input.dispatchMouseEvent',dict(type=kind,button='left',clickCount=1,**point))
            if backend:page.wait(f'state.action_feedback?.sequence>{sequence}');assert not host.error,host.error
        def complete(detector):
            runtime.sampler.detector=detector
            click(a,'#sample-control');a.wait("state.sample_control==='finish'")
            click(a,'#sample-control')
        def point(x,y):
            page.wait("state.sample_review?.editing_location && document.getElementById('research-meal').naturalWidth===320")
            xy=page.evaluate(f"(()=>{{let e=document.getElementById('research-meal');e.scrollIntoView({{block:'center'}});let r=e.getBoundingClientRect();return {{x:r.x+({x}+.5)*r.width/320,y:r.y+({y}+.5)*r.height/240}}}})()")
            for kind in ('mousePressed','mouseReleased'):page.call('Input.dispatchMouseEvent',dict(type=kind,button='left',clickCount=1,**xy))
            page.wait('state.sample_review.can_confirm')
        def review(number):
            page.wait("state.sample_review?.assignment_status==='NEEDS_REVIEW'")
            assert page.evaluate("document.getElementById('sample-assignment-card').innerText.includes('needs review')")
            assert runtime.sampler.sensor.measurement_count==number-1
            for browser in (a,b):
                browser.wait("state.sample_control==='processing'")
                assert browser.evaluate("document.getElementById('sample-control').textContent")=='Processing...'
                assert browser.evaluate("!Object.keys(state).some(k=>/assignment|researcher|confidence|ground_truth/.test(k))")
        def confirmed(number):
            click(page,'#sample-assignment-card [data-control=confirm]',True)
            for browser in (a,b):browser.wait(f'state.history.length==={number} && state.available')
        def screenshot(browser,name):
            browser.evaluate('window.scrollTo(0,0)')
            (output/name).write_bytes(base64.b64decode(browser.call('Page.captureScreenshot',dict(format='png',captureBeyondViewport=True))['data']))
        complete(Located('component_03',[100,170]))
        a.wait('state.history.length===1 && state.available');page.wait('state.sample_history.length===1')
        assert page.evaluate("!document.getElementById('sample-assignment-card') && document.getElementById('latest-assignment').innerText.includes('Automatic assignment accepted')")
        assert runtime.sampler.samples[0].to_dict()['assignment_source']=='automatic_accepted'
        screenshot(page,'automatic_accepted.png')
        complete(Located('component_03',None));review(2)
        screenshot(page,'needs_review.png');screenshot(b,'participant_processing.png')
        point(100,170);confirmed(2)
        complete(Located('component_01',[100,170]));review(3)
        click(page,'#change-sample-food');click(page,'[data-assignment-food="component_03"]',True)
        page.wait('state.sample_review.can_confirm');confirmed(3)
        class WrongLocation(Located):
            def compare(self,*args):
                result=super().compare(*args);result.metadata['warnings']=['Ambiguous location fixture'];return result
        complete(WrongLocation('component_03',[55,170]));review(4)
        click(page,'#change-sample-location',True);point(100,170);confirmed(4)
        complete(NoChange());review(5);point(100,170);confirmed(5)
        assert [s.to_dict()['assignment_source'] for s in runtime.sampler.samples]==[
            'automatic_accepted','fully_manual','food_corrected','location_corrected','fully_manual']
        assert all(s.sensor_result=='POSITIVE' for s in runtime.sampler.samples)
        assert runtime.sampler.sensor.measurement_count==5 and not page.evaluate('browserErrors')
    finally:
        for browser in (b,a,page):
            if browser:browser.close()
        server.shutdown();server.server_close();thread.join(3.);host.stop.set()
        if started:host.worker.join(5.)
        else:session.close()
