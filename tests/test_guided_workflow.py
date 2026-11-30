"""Guided initialization/association contracts; real model implementations are reused in production."""
from copy import deepcopy
import json
import threading

import cv2
import numpy as np
import pytest

from src.camera_runtime import CameraRuntime
from src.experiment import StudySession, load_study
from src.experiment_presentation import participant_state, participant_image
from src.experiment_server import StudyHost
from src.food_initialization import FrozenFoodDetector, map_proposals
from src.models import FoodComponent
from src.researcher_controls import control_state
from tests.test_live_camera import Source, Tracker, until
from tools.demo_sampling import scene


class Detector:
    def __init__(self,foods,missing=None):self.foods=foods;self.missing=missing;self.calls=[]
    def segment(self,image,labels):
        self.calls.append((image.copy(),list(labels)))
        return [c.copy() for c in self.foods if c.label in labels and c.label!=self.missing]
    def metadata(self):return dict(backend='test-proposals')


@pytest.fixture
def guided(tmp_path):
    config=load_study('configs/study_live_meal.yaml');config['output_dir']=str(tmp_path);config['sample_review_mode']='manual'
    image,foods,_=scene()
    for c,label in zip(foods,config['scenarios']['meal_01']['components']):c.label=label
    detector=Detector(foods);tracker=Tracker();source=Source(image)
    def factory(mode,scenario,sensor,logger):
        return CameraRuntime(scenario,sensor,logger,source=source,tracker_factory=lambda:tracker,
            initializer_factory=lambda:detector,live_config=dict(camera={},cutie={},roi=None,stale_seconds=1.,record_camera=False))
    session=StudySession(config,'guided',mode='webcam',runtime_factory=factory);session.prepare_trial();host=StudyHost(config,session)
    yield session,host,source,foods,detector,tracker
    session.close()


def action(host,command,**data):return host.dispatch('researcher',command,data)

def detect(session,host):
    action(host,'camera_freeze');action(host,'camera_detect_foods')
    until(lambda:(session.runtime.tick() or not session.runtime.food_detector.busy))


def test_scenario_labels_frozen_rgb_and_automatic_masks_wait_for_review(guided):
    session,host,source,foods,detector,tracker=guided
    action(host,'camera_freeze');frozen=source.latest().frame.image.copy()
    source.push(np.full_like(frozen,71))
    action(host,'camera_detect_foods');until(lambda:(session.runtime.tick() or not session.runtime.food_detector.busy))
    assert detector.calls[0][1]==['rice','water spinach','tofu','kimchi']
    assert np.array_equal(detector.calls[0][0],frozen)
    runtime=session.runtime
    assert not runtime.worker.initialized and runtime.review
    assert all(np.array_equal(c.mask,p.mask) for c,p in zip(runtime.review_components,foods))
    assert all(f['present'] and not f['accepted'] for f in runtime.initialization_state()['foods'])
    assert control_state(session)['workflow']=='INITIALIZATION'
    action(host,'camera_review_masks');assert not runtime.worker.initialized
    assert all(f['accepted'] for f in runtime.initialization_state()['foods'])
    action(host,'key',key=97);until(lambda:(runtime.tick() or runtime.ready))
    assert all(np.array_equal(a.mask,b.mask) for a,b in zip(tracker.components,foods))
    review=json.loads((runtime.directory/'setup/review.json').read_text())
    assert review['mask_initialization_source']=='automatic'
    assert control_state(session)['workflow']=='READY'
    action(host,'begin');assert control_state(session)['workflow']=='RUNNING'
    for _ in range(3):source.push(source.latest().frame.image);runtime.tick()
    assert len(detector.calls)==1
    with pytest.raises(ValueError,match='initial setup only'):runtime.detect_foods()


def test_missing_food_individual_polygon_keeps_other_automatic_regions(guided):
    session,host,source,foods,detector,tracker=guided;detector.missing='kimchi';detect(session,host)
    runtime=session.runtime;before=[c.mask.copy() for c in runtime.review_components]
    assert runtime.initialization_state()['foods'][-1]['status']=='Missing'
    assert 'Mask missing: kimchi' in runtime.message
    assert not control_state(session)['controls']['accept_masks']['enabled']
    action(host,'camera_edit_component',component_id='component_04')
    contour=cv2.findContours(foods[-1].mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0][0]
    for x,y in contour[:,0,:]:action(host,'mouse',x=int(x),y=int(y))
    action(host,'key',key=13)
    assert all(np.array_equal(a,c.mask) for a,c in zip(before[:3],runtime.review_components[:3]))
    action(host,'camera_review_masks',component_id='component_04')
    action(host,'key',key=97);until(lambda:(runtime.tick() or runtime.ready))
    review=json.loads((runtime.directory/'setup/review.json').read_text())
    assert review['mask_initialization_source']=='automatic_corrected'
    assert all(np.array_equal(a.mask,b.mask) for a,b in zip(tracker.components,foods))


def test_redetect_one_food_preserves_other_accepted_masks(guided):
    session,host,source,foods,detector,tracker=guided;detect(session,host)
    runtime=session.runtime;action(host,'camera_review_masks',component_id='component_01')
    mask=runtime.review_components[0].mask.copy()
    action(host,'camera_detect_foods',component_id='component_04');until(lambda:(runtime.tick() or not runtime.food_detector.busy))
    assert detector.calls[-1][1]==['kimchi']
    assert np.array_equal(runtime.review_components[0].mask,mask)
    assert runtime.mask_reviewed['component_01']
    assert not runtime.mask_reviewed['component_04']


def test_subtraction_preserves_other_approved_foods_and_initializes_corrected_masks(guided):
    session,host,source,foods,detector,tracker=guided
    expected=[c.mask.copy() for c in foods];foods[0].mask[150:175,200:220]=True
    detect(session,host);runtime=session.runtime;action(host,'camera_review_masks')
    action(host,'camera_edit_component',component_id='component_01',mode='subtract')
    assert control_state(session)['editor_mode']=='subtract'
    assert not control_state(session)['controls']['accept_masks']['enabled']
    for x,y in [(198,148),(222,148),(222,177),(198,177)]:action(host,'mouse',x=x,y=y)
    action(host,'key',key=13)
    assert all(np.array_equal(c.mask,m) for c,m in zip(runtime.review_components,expected))
    assert not runtime.mask_reviewed['component_01'] and all(runtime.mask_reviewed[c.component_id] for c in runtime.review_components[1:])
    assert np.array_equal(runtime.automatic_masks['component_01'],foods[0].mask)
    action(host,'camera_review_masks',component_id='component_01');action(host,'key',key=97)
    until(lambda:(runtime.tick() or runtime.ready))
    assert all(np.array_equal(c.mask,m) for c,m in zip(tracker.components,expected))
    assert len(detector.calls)==1
    assert json.loads((runtime.directory/'setup/review.json').read_text())['mask_initialization_source']=='automatic_corrected'


def test_removing_last_area_requires_redraw_before_initial_tracking(guided):
    session,host,source,foods,detector,tracker=guided;detect(session,host);runtime=session.runtime
    action(host,'camera_edit_component',component_id='component_01',mode='subtract')
    h,w=runtime.frozen.frame.image.shape[:2]
    for x,y in [(0,0),(w-1,0),(w-1,h-1),(0,h-1)]:action(host,'mouse',x=x,y=y)
    action(host,'key',key=13)
    food=runtime.initialization_state()['foods'][0]
    assert not food['present'] and not food['accepted'] and food['id']=='component_01'
    assert not control_state(session)['controls']['accept_masks']['enabled']
    with pytest.raises(ValueError,match='missing'):runtime.review_masks('component_01')
    assert not runtime.worker.initialized and len(detector.calls)==1


def test_proposal_format_merges_pieces_and_keeps_missing_semantic_ids():
    shape=(40,50);a=np.zeros(shape,bool);b=a.copy();a[3:8,4:10]=True;b[25:30,30:35]=True
    parts=[FoodComponent('raw_27','rice',a),FoodComponent('raw_48','rice',b)]
    masks,report=map_proposals(parts,['rice','kimchi'],shape)
    assert [m.component_id for m in masks]==['component_01','component_02']
    assert np.array_equal(masks[0].mask,a|b) and not masks[1].area
    assert report['semantic_groups'][0]['source_ids']==['raw_27','raw_48']


def test_detection_failure_is_explicit_and_allows_manual_fallback(guided):
    session,host,source,foods,detector,tracker=guided
    def fail(*args):raise RuntimeError('fixture unavailable')
    detector.segment=fail;detect(session,host)
    state=session.runtime.initialization_state()
    assert state['detection']['state']=='FAILED' and 'fixture unavailable' in state['detection']['error']
    assert control_state(session)['controls']['replace']['enabled']
    action(host,'camera_edit_component',component_id='component_02')
    assert session.runtime.editor.active


def test_automatic_and_final_associations_survive_overrides_in_existing_metadata(tmp_path):
    config=load_study('configs/study_pilot.yaml');config['output_dir']=str(tmp_path)
    session=StudySession(config,'provenance');session.prepare_trial();host=StudyHost(config,session)
    try:
        action(host,'begin');action(host,'sample_start');action(host,'sample_complete')
        auto=deepcopy(session.runtime.sampler.pending.analysis.metadata['researcher_review'])
        action(host,'sample_override',x=75*2,y=172*2,component_id='component_03')
        action(host,'accept')
        event=session.runtime.sampler.samples[-1];review=event.comparison_metadata['researcher_review']
        assert review['automatic_component']==auto['automatic_component']
        assert review['automatic_position']==auto['automatic_position']
        assert review['final_component']['label']=='tofu' and review['final_position']==[75,172]
        assert review['component_source']==review['position_source']=='researcher_override'
        assert event.sensor_result=='NEGATIVE' and session.runtime.sampler.sensor.cursors['*']==1
        saved=json.loads((session.logger.path/'trial.json').read_text())['samples'][-1]
        assert saved['comparison_metadata']['researcher_review']==review
        assert participant_state(session)['history']==[dict(sample_id=1,result='NEGATIVE')]
        assert 'sample_review' not in participant_state(session)
    finally:session.close()


def test_participant_link_is_researcher_only_and_follows_session_trial_condition(guided):
    session,host,source,foods,detector,tracker=guided
    link=host.snapshots['researcher']['participant_link']
    assert link['path']=='/participant#'+host.tokens['participant']
    assert link['session_id']==session.record.session_id and link['condition']=='A'
    assert 'participant_link' not in host.snapshots['participant']
    action(host,'cancel_trial');action(host,'prepare');host.publish()
    assert host.snapshots['researcher']['participant_link']['trial_id']=='trial_002'
    assert host.snapshots['researcher']['participant_link']['condition']==session.trial.condition


def test_setup_preview_transfers_same_camera_without_opening_a_second_source(tmp_path):
    config=load_study('configs/study_live_meal.yaml');config['output_dir']=str(tmp_path);config['sample_review_mode']='manual'
    source=Source(scene()[0]);calls=[]
    host=StudyHost(config,setup_mode='webcam',preview_factory=lambda settings:(calls.append(settings) or source))
    try:
        host.open_setup_camera();host.publish()
        assert host.snapshots['researcher']['camera_diagnostics']['camera']['connected']
        with pytest.raises(ValueError):action(host,'setup',participant_id='bad/id')
        assert host.setup_camera is source and not source.closed
        action(host,'setup',participant_id='camera_preview',scenario_id='meal_01')
        assert host.session.runtime.source is source and len(calls)==1
        assert host.setup_camera is None and not source.closed
        assert host.session.record.order==config['order']
    finally:
        if host.session:host.session.close()
        elif host.setup_camera:host.setup_camera.close()
    assert source.closed


def test_condition_a_keeps_internal_components_and_b_participant_rendering(guided):
    session,host,source,foods,detector,tracker=guided;detect(session,host)
    action(host,'key',key=97);until(lambda:(session.runtime.tick() or session.runtime.ready))
    action(host,'begin');view=participant_state(session)
    assert not view['spatial_context'] and len(session.runtime.components)==4
    raw=session.runtime.frame.image
    assert np.array_equal(participant_image(session),raw)
    session.trial.condition='B'
    assert participant_state(session)['spatial_context']
    assert not np.array_equal(participant_image(session),raw)


def test_guided_browser_stages_missing_mask_review_participant_link_and_override(guided):
    import base64,os
    from pathlib import Path
    from src.experiment_server import make_server
    from tools.validate_participant_ui import ChromePage
    if os.environ.get('RUN_RESEARCHER_BROWSER_TESTS')!='1':pytest.skip('Set RUN_RESEARCHER_BROWSER_TESTS=1 for Chrome/loopback validation')
    chrome=Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
    if not chrome.exists():pytest.skip('Chrome not installed')
    session,host,source,foods,detector,tracker=guided;detector.missing='kimchi'
    expected_rice=foods[0].mask.copy();foods[0].mask[150:175,200:220]=True
    server=make_server(host,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();host.worker.start()
    page=None;participant=None
    try:
        page=ChromePage(chrome,f'http://127.0.0.1:{server.server_address[1]}/researcher#{host.tokens["researcher"]}')
        page.wait("state.researcher_controls?.workflow==='SETUP'")
        page.evaluate("window.browserErrors=[];window.addEventListener('error',e=>browserErrors.push(e.message));window.addEventListener('unhandledrejection',e=>browserErrors.push(String(e.reason)))")
        def advanced_hidden():
            assert page.evaluate("!document.getElementById('advanced').open && document.getElementById('summary').getClientRects().length===0")
        def click(selector,backend=True):
            page.wait(f"document.querySelector({json.dumps(selector)}) && !document.querySelector({json.dumps(selector)}).disabled")
            point=page.evaluate(f"(()=>{{let b=document.querySelector({json.dumps(selector)});b.scrollIntoView({{block:'center'}});let r=b.getBoundingClientRect(),x=r.x+r.width/2,y=r.y+r.height/2;return {{x,y,uncovered:document.elementFromPoint(x,y)===b}}}})()")
            assert point.pop('uncovered'),selector;sequence=host.action_sequence
            page.call('Input.dispatchMouseEvent',dict(type='mousePressed',button='left',clickCount=1,**point));page.call('Input.dispatchMouseEvent',dict(type='mouseReleased',button='left',clickCount=1,**point))
            if backend:page.wait(f'state.action_feedback?.sequence>{sequence}');assert not host.error,host.error
        def image_click(x,y):
            page.wait("Number(document.getElementById('research-meal').dataset.viewWidth)>0")
            point=page.evaluate(f"(()=>{{let b=document.getElementById('research-meal');b.scrollIntoView({{block:'center'}});let r=b.getBoundingClientRect(),w=Number(b.dataset.viewWidth),h=Number(b.dataset.viewHeight),s=Math.min(r.width/w,r.height/h);return {{x:r.x+(r.width-w*s)/2+{x+.5}*s,y:r.y+(r.height-h*s)/2+{y+.5}*s}}}})()")
            sequence=host.action_sequence
            page.call('Input.dispatchMouseEvent',dict(type='mousePressed',button='left',clickCount=1,**point));page.call('Input.dispatchMouseEvent',dict(type='mouseReleased',button='left',clickCount=1,**point))
            page.wait(f'state.action_feedback?.sequence>{sequence}');assert not host.error,host.error
        advanced_hidden();click('#normal-panel [data-control=freeze]')
        page.wait("state.researcher_controls.workflow==='INITIALIZATION'");advanced_hidden()
        click('#normal-panel [data-control=detect_foods]')
        page.wait("state.mask_initialization.detection.state==='REVIEW'")
        assert page.evaluate("document.querySelectorAll('[data-food-id]').length===4")
        assert page.evaluate("document.querySelector('[data-food-id=component_04]').textContent.includes('Mask missing')")
        assert page.evaluate("document.querySelector('[data-food-id=component_04]').textContent.includes('Draw manually')")
        others=[c.mask.copy() for c in session.runtime.review_components[1:]]
        page.evaluate('groundTruthPick=true;groundTruthAppend=true;workspace=true;manual=true')
        click('[data-food-id=component_01] [data-food-action=subtract]')
        page.wait("state.researcher_controls.editor_mode==='subtract'")
        assert page.evaluate('!groundTruthPick && !groundTruthAppend && !workspace && !manual')
        assert page.evaluate("document.querySelector('#normal-panel [data-control=commit_polygon]').disabled")
        assert page.evaluate("document.querySelector('.researcher-drawing').textContent.includes('Save removal')")
        for x,y in [(198,148),(222,148),(222,177),(198,177)]:image_click(x,y)
        click('#normal-panel [data-control=cancel_polygon]')
        assert np.array_equal(session.runtime.review_components[0].mask,foods[0].mask)
        click('[data-food-id=component_01] [data-food-action=subtract]')
        for x,y in [(198,148),(222,148),(222,177),(198,177)]:image_click(x,y)
        click('#normal-panel [data-control=commit_polygon]');page.wait('!state.researcher_controls.editor_active')
        assert np.array_equal(session.runtime.review_components[0].mask,expected_rice)
        assert all(np.array_equal(c.mask,m) for c,m in zip(session.runtime.review_components[1:],others))
        assert len(detector.calls)==1
        output=Path('results/mask_subtraction_validation/browser');output.mkdir(parents=True,exist_ok=True)
        (output/'extra_region_removed.png').write_bytes(base64.b64decode(page.call('Page.captureScreenshot',dict(format='png',captureBeyondViewport=True))['data']))
        click('[data-food-id=component_04] [data-food-action=edit]');page.wait('state.researcher_controls.editor_active')
        for x,y in cv2.findContours(foods[-1].mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0][0][:,0,:]:image_click(int(x),int(y))
        click('#normal-panel [data-control=commit_polygon]');page.wait('!state.researcher_controls.editor_active')
        click('#normal-panel [data-control=review_all]');assert not session.runtime.worker.initialized
        click('#normal-panel [data-control=accept_masks]');page.wait("state.researcher_controls.workflow==='READY'");advanced_hidden()
        assert page.evaluate("document.getElementById('action-status').textContent")=="Tracking is active."
        assert page.evaluate("!document.getElementById('participant-access').classList.contains('hidden')")
        link=page.evaluate('participantURL()');assert link.endswith('/participant#'+host.view_tokens['A'])
        assert page.evaluate('state.participant_link.session_id')==session.record.session_id
        click('#open-participant-A',False)
        page.wait("document.getElementById('participant-retry').classList.contains('hidden')")
        participant=ChromePage(chrome,link);participant.wait("state.phase==='PREPARING'")
        # Copy has a visible success/fallback; use a test clipboard to inspect the exact URL.
        page.evaluate("Object.defineProperty(navigator,'clipboard',{value:{writeText:async value=>{window.copiedParticipantURL=value}},configurable:true})")
        click('#copy-participant-A',False);page.wait('window.copiedParticipantURL===participantURL()')
        click('#normal-panel [data-control=begin]');page.wait("state.researcher_controls.workflow==='RUNNING'");advanced_hidden()
        participant.wait("state.phase==='SAMPLING'")
        assert participant.evaluate("!document.getElementById('meal') && !state.spatial_context")
        click('#normal-panel [data-control=before]');page.wait("state.sampling_state==='SAMPLING_STARTED'");source.push(source.latest().frame.image)
        click('#normal-panel [data-control=after]');page.wait("state.sampling_state==='AWAITING_REVIEW'")
        page.evaluate("[...document.querySelectorAll('#normal-panel button')].find(b=>b.textContent==='Change component').click()")
        choices=page.evaluate("[...document.querySelectorAll('[data-component-id]')].map(b=>b.textContent)")
        assert choices==['rice','water spinach','tofu','kimchi']
        click('[data-component-id=component_03]',False);page.wait('manual');image_click(75,172)
        page.wait("state.sample_review.component.label==='tofu'")
        assert page.evaluate('state.sample_review.position')==[75,172]
        click('#normal-panel [data-control=confirm]');page.wait('state.completed_sample_count===1')
        metadata=session.runtime.sampler.samples[-1].comparison_metadata['researcher_review']
        assert metadata['final_component']['label']=='tofu' and metadata['position_source']=='researcher_override'
        assert metadata['automatic_position'] is None  # No scene manipulation invented in this UI test.
        click('#normal-panel [data-control=finish]');page.wait("state.trial.phase==='DECISION'")
        participant.wait("state.phase==='DECISION'")
        assert page.evaluate('browserErrors')==[]
    finally:
        if participant:participant.close()
        if page:page.close()
        server.shutdown();server.server_close();thread.join(3.);host.stop.set();host.worker.join(5.)
