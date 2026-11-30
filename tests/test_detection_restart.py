"""Fresh references invalidate review state and supersede serial detector work."""
from copy import deepcopy
import json
import threading

import cv2
import numpy as np
import pytest

from src.camera_runtime import CameraRuntime
from src.experiment import StudySession,load_study
from src.experiment_server import StudyHost
from src.local_ground_truth import empty_truth
from src.researcher_controls import control_state
from src.subregion_ground_truth import MODE
from tests.test_guided_workflow import Detector
from tests.test_live_camera import Source,Tracker,until
from tools.validate_local_ground_truth import two_piece_fixture


def shifted(image,foods,dx):
    moved=[c.copy() for c in foods]
    for c in moved:c.mask=np.roll(c.mask,dx,axis=1)
    return np.roll(image,dx,axis=1).copy(),moved


@pytest.fixture
def study(tmp_path):
    config=load_study('configs/study_live_meal.yaml');config['output_dir']=str(tmp_path)
    image,foods=two_piece_fixture();scenario=config['scenarios']['meal_01']
    scenario.update(components=[c.label for c in foods],ground_truth=empty_truth(MODE))
    source=Source(image);tracker=Tracker();detector=Detector(foods)
    def factory(mode,scenario,sensor,logger):
        return CameraRuntime(scenario,sensor,logger,source=source,tracker_factory=lambda:tracker,
            initializer_factory=lambda:detector,live_config=dict(camera={},cutie={},roi=None,stale_seconds=1.,record_camera=False))
    session=StudySession(config,'restart',mode='webcam',runtime_factory=factory,
        order=[dict(condition='B',scenario_id='meal_01')]);session.prepare_trial()
    host=StudyHost(config,session,setup_mode='webcam')
    yield session,host,source,tracker,detector,image,foods
    session.close()


def detect(study):
    session,host,*_=study
    host.dispatch('researcher','camera_freeze',{})
    host.dispatch('researcher','camera_detect_foods',{})
    until(lambda:(session.runtime.tick() or not session.runtime.food_detector.busy))


def confirm(study,point=(100,170)):
    session,host,*_=study
    host.dispatch('researcher','camera_review_masks',{})
    session.update_ground_truth('select_point',dict(component_id='component_03',x=point[0],y=point[1]))
    session.update_ground_truth('confirm',{})


def test_subtracting_food_mask_requires_fresh_ground_truth_confirmation(study):
    session,host,source,tracker,detector,image,foods=study;detect(study);confirm(study)
    assert session.ground_truth_setup.data['confirmed']
    host.dispatch('researcher','camera_edit_component',dict(component_id='component_03',mode='subtract'))
    for x,y in [(90,150),(100,150),(100,160),(90,160)]:host.dispatch('researcher','mouse',dict(x=x,y=y))
    host.dispatch('researcher','key',dict(key=13))
    assert not session.ground_truth_setup.data['confirmed']
    assert not session.ground_truth_setup.data['contaminated_regions']
    assert not session.runtime.mask_reviewed['component_03']
    assert not control_state(session)['controls']['accept_masks']['enabled']
    assert len(detector.calls)==1 and not session.runtime.worker.initialized


def test_fresh_detection_clears_old_masks_truth_and_acceptance_before_reinitialization(study):
    session,host,source,tracker,detector,image,foods=study;runtime=session.runtime
    detect(study);confirm(study);old=runtime.frozen.frame.index
    assert session.ground_truth_setup.data['confirmed'] and control_state(session)['controls']['accept_masks']['enabled']
    rgb,new_foods=shifted(image,foods,16);detector.foods=new_foods;packet=source.push(rgb)
    host.dispatch('researcher','camera_restart_detection',{})
    assert runtime.frozen.frame.index==packet.frame.index>old and np.array_equal(runtime.frozen.frame.image,rgb)
    assert not any(c.area for c in runtime.review_components) and not any(runtime.mask_reviewed.values())
    assert not runtime.automatic_masks and not session.ground_truth_setup.data['confirmed']
    assert not session.ground_truth_setup.data['contaminated_regions']
    until(lambda:(runtime.tick() or not runtime.food_detector.busy))
    assert all(np.array_equal(c.mask,n.mask) for c,n in zip(runtime.review_components,new_foods))
    assert np.array_equal(detector.calls[-1][0],rgb)
    assert not control_state(session)['controls']['accept_masks']['enabled']
    with pytest.raises(ValueError):session.tracking_key(ord('a'))
    confirm(study,(116,170));session.tracking_key(ord('a'))
    until(lambda:(runtime.tick() or runtime.ready))
    assert all(np.array_equal(c.mask,n.mask) for c,n in zip(tracker.components,new_foods))
    assert tracker.corrections==[] and runtime.sampler.sensor.measurement_count==0
    assert np.array_equal(cv2.imread(str(runtime.directory/'setup/references/reference_001/initial_frame.png')),image)
    assert np.array_equal(cv2.imread(str(runtime.directory/'setup/references/reference_002/initial_frame.png')),rgb)
    reviewed=json.loads((runtime.directory/'setup/review.json').read_text())
    assert reviewed['packet']['frame_id']==packet.frame.index


class BlockingDetector(Detector):
    def __init__(self,foods,block_call=1,fail=False):
        super().__init__(foods);self.block_call=block_call;self.fail=fail
        self.entered=threading.Event();self.release=threading.Event();self.active=0;self.max_active=0
    def segment(self,image,labels):
        self.active+=1;self.max_active=max(self.max_active,self.active)
        proposed=super().segment(image,labels);number=len(self.calls)
        try:
            if number==self.block_call:
                self.entered.set()
                if not self.release.wait(8.):raise RuntimeError('Blocked fixture timed out')
                if self.fail:raise RuntimeError('Superseded inference fixture failed')
            return proposed
        finally:self.active-=1


@pytest.mark.parametrize('failed_old_result',[False,True])
def test_in_flight_detection_is_serial_and_only_latest_new_frame_is_applied(study,failed_old_result):
    session,host,source,tracker,_,image,foods=study;runtime=session.runtime
    detector=BlockingDetector(foods,fail=failed_old_result);runtime.food_detector.factory=lambda:detector
    try:
        host.dispatch('researcher','camera_freeze',{});host.dispatch('researcher','camera_detect_foods',{})
        assert detector.entered.wait(1.)
        for dx in (8,24):
            rgb,new_foods=shifted(image,foods,dx);detector.foods=new_foods;packet=source.push(rgb)
            assert control_state(session)['controls']['restart_detection']['enabled']
            host.dispatch('researcher','camera_restart_detection',{})
            assert runtime.detection['state']=='RESTARTING' and not any(c.area for c in runtime.review_components)
        assert len(detector.calls)==1 and detector.max_active==1
        detector.release.set()
        until(lambda:(runtime.tick() or (len(detector.calls)==2 and not runtime.food_detector.busy)))
        assert runtime.detection['state']=='REVIEW' and runtime.detection['reference_frame_index']==packet.frame.index
        assert runtime.proposal_revision==1 and runtime.reference_revision==3
        assert all(np.array_equal(c.mask,n.mask) for c,n in zip(runtime.review_components,new_foods))
        assert np.array_equal(detector.calls[-1][0],rgb) and detector.max_active==1
        events=[json.loads(line) for line in (session.logger.path/'events.jsonl').read_text().splitlines()]
        discarded=[e for e in events if e['event']=='food_detection_result_discarded']
        assert len(discarded)==1 and discarded[0]['reference_revision']==1 and discarded[0]['current_reference_revision']==3
        assert not tracker.calls and not runtime.worker.initialized
    finally:detector.release.set()


@pytest.mark.parametrize('draft',['food','allergen'])
def test_explicit_restart_discards_pending_drawing_without_an_extra_cancel(study,draft):
    session,host,source,_,detector,image,foods=study;runtime=session.runtime
    detect(study)
    if draft=='food':runtime.edit_component('component_03')
    else:
        confirm(study);session.update_ground_truth('draw',dict(component_id='component_03'))
        session.update_ground_truth('point',dict(x=96,y=160))
    source.push(image)
    assert control_state(session)['controls']['restart_detection']['enabled']
    host.dispatch('researcher','camera_restart_detection',{})
    assert not runtime.editor.active and session.ground_truth_setup.drawing is None
    assert not session.ground_truth_setup.data['confirmed']
    until(lambda:(runtime.tick() or not runtime.food_detector.busy))


def test_same_frame_or_disconnected_camera_does_not_destroy_existing_review(study):
    session,host,source,_,_,_,_=study;runtime=session.runtime
    detect(study);confirm(study);truth=deepcopy(session.ground_truth_setup.data);revision=runtime.reference_revision
    before=[c.mask.copy() for c in runtime.review_components]
    with pytest.raises(ValueError,match='newer camera frame'):host.dispatch('researcher','camera_restart_detection',{})
    assert runtime.reference_revision==revision and session.ground_truth_setup.data==truth
    source.healthy=False
    with pytest.raises(ValueError,match='Camera frames'):host.dispatch('researcher','camera_restart_detection',{})
    assert all(np.array_equal(mask,c.mask) for mask,c in zip(before,runtime.review_components))


def test_initialization_restart_cannot_replace_an_active_tracking_or_sample_frame(study):
    session,host,source,_,_,image,_=study;runtime=session.runtime
    detect(study);confirm(study);session.tracking_key(ord('a'));until(lambda:(runtime.tick() or runtime.ready))
    source.push(image)
    assert not control_state(session)['controls']['restart_detection']['enabled']
    with pytest.raises(ValueError,match='before tracking starts'):host.dispatch('researcher','camera_restart_detection',{})
    session.begin();session.sample_start();pending=runtime.sampler.pending
    with pytest.raises(ValueError,match='initial meal preparation'):host.dispatch('researcher','camera_restart_detection',{})
    assert runtime.sampler.pending is pending and runtime.sampler.sensor.measurement_count==0


def test_browser_restarts_from_assignment_and_supersedes_in_flight_detection(study):
    import base64,os
    from pathlib import Path
    from src.experiment_server import make_server
    from tools.validate_participant_ui import ChromePage
    if os.environ.get('RUN_RESEARCHER_BROWSER_TESTS')!='1':pytest.skip('Enable Chrome UI checks')
    chrome=Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
    if not chrome.exists():pytest.skip('Chrome unavailable')
    session,host,source,tracker,_,image,foods=study;runtime=session.runtime
    detector=BlockingDetector(foods,block_call=2);runtime.food_detector.factory=lambda:detector
    server=make_server(host,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();host.worker.start()
    page=None
    try:
        page=ChromePage(chrome,f'http://127.0.0.1:{server.server_address[1]}/researcher#{host.tokens["researcher"]}')
        page.wait("state.trial?.phase==='PREPARING' && state.camera_diagnostics?.camera?.connected")
        page.evaluate("window.browserErrors=[];addEventListener('error',e=>browserErrors.push(e.message));addEventListener('unhandledrejection',e=>browserErrors.push(String(e.reason)))")
        def click(selector,backend=True):
            page.wait(f"document.querySelector({json.dumps(selector)}) && !document.querySelector({json.dumps(selector)}).disabled")
            point=page.evaluate(f"(()=>{{let e=document.querySelector({json.dumps(selector)});e.scrollIntoView({{block:'center'}});let r=e.getBoundingClientRect();return {{x:r.x+r.width/2,y:r.y+r.height/2}}}})()")
            sequence=host.action_sequence
            for kind in ('mousePressed','mouseReleased'):page.call('Input.dispatchMouseEvent',dict(type=kind,button='left',clickCount=1,**point))
            if backend:page.wait(f'state.action_feedback?.sequence>{sequence}');assert not host.error,host.error
        def select_region(x,y):
            sequence=host.action_sequence
            page.evaluate(f"researcherRequest('ground_truth_select_point',{{component_id:'component_03',x:{x},y:{y}}})")
            page.wait(f'state.action_feedback?.sequence>{sequence}');assert not host.error,host.error
            click('#confirm-ground-truth');page.wait('state.ground_truth.confirmed')
        click('#normal-panel [data-control=freeze]');click('#normal-panel [data-control=detect_foods]')
        page.wait("state.mask_initialization.detection.state==='REVIEW'")
        click('#normal-panel [data-control=review_all]');select_region(100,170)
        assert page.evaluate("!document.querySelector('#normal-panel [data-control=accept_masks]').disabled")
        assert page.evaluate("!document.getElementById('advanced').open")
        rgb,new_foods=shifted(image,foods,16);detector.foods=new_foods;first=source.push(rgb)
        click('#normal-panel [data-control=restart_detection]');assert detector.entered.wait(1.)
        page.wait('!state.ground_truth.confirmed && state.ground_truth.contaminated_regions.length===0')
        assert runtime.frozen.frame.index==first.frame.index and not any(c.area for c in runtime.review_components)
        rgb,new_foods=shifted(image,foods,32);detector.foods=new_foods;newest=source.push(rgb)
        click('#normal-panel [data-control=restart_detection]')
        page.wait("state.mask_initialization.detection.state==='RESTARTING'")
        assert runtime.frozen.frame.index==newest.frame.index
        assert page.evaluate("document.getElementById('normal-panel').innerText.includes('Waiting for the previous detection')")
        detector.release.set();page.wait("state.mask_initialization.detection.state==='REVIEW'")
        assert len(detector.calls)==3 and np.array_equal(detector.calls[-1][0],rgb)
        assert all(np.array_equal(c.mask,n.mask) for c,n in zip(runtime.review_components,new_foods))
        assert not page.evaluate("state.mask_initialization.foods.some(f=>f.accepted)")
        assert page.evaluate("document.querySelector('#normal-panel [data-control=accept_masks]').disabled")
        output=Path('results/detection_restart_validation');output.mkdir(parents=True,exist_ok=True)
        page.evaluate('window.scrollTo(0,0)')
        (output/'fresh_food_review.png').write_bytes(base64.b64decode(page.call('Page.captureScreenshot',dict(format='png',captureBeyondViewport=True))['data']))
        click('#normal-panel [data-control=review_all]');select_region(132,170)
        click('#normal-panel [data-control=accept_masks]');page.wait('state.ready')
        assert tracker.corrections==[] and all(np.array_equal(c.mask,n.mask) for c,n in zip(tracker.components,new_foods))
        assert runtime.sampler.sensor.measurement_count==0 and not page.evaluate('browserErrors')
    finally:
        detector.release.set()
        if page:page.close()
        server.shutdown();server.server_close();thread.join(3.);host.stop.set();host.worker.join(5.)
