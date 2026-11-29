"""Surface cues are independent, descriptive observations, never sample events."""
from copy import deepcopy
import json
import time

import cv2
import numpy as np
import pytest

from src.data_logger import TrialLogger
from src.experiment import StudySession, load_study
from src.experiment_presentation import participant_image, participant_state, spatial_context_image
from src.experiment_server import StudyHost
from src.models import Frame
from src.researcher_setup import meal_configuration
from src.surface_changes import SurfaceChangeDetector, SurfaceChangeMonitor, SurfaceView, hatch_surfaces, visible_surface_masks
from src.tracked_sampling import freeze
from tests.test_live_camera import until
from tools.demo_sampling import scene


def inputs():
    image, components, _ = scene()
    after = image.copy(); after[153:187, 58:96] = (228, 232, 235)
    return image, after, components


def observation(detector, image, components, index):
    return detector.process(freeze(Frame(image, index, index*.5), components))


def settled(detector, image, components):
    for i in range(3): view, events = observation(detector, image, components, i)
    assert detector.reference is not None
    return view, events


def test_stable_internal_color_change_is_confirmed_only_after_persistence():
    before, after, components = inputs(); original = before.copy()
    detector = SurfaceChangeDetector(); view, events = settled(detector, before, components)
    assert not view.masks and events[0]['kind'] == 'surface_reference_created'
    for i in (3,4):
        view, events = observation(detector, after, components, i)
        assert not view.masks and not events
    view, events = observation(detector, after, components, 5)
    assert len(view.masks) == 1 and view.masks[0][0] == 'component_03'
    assert events[0]['kind'] == 'surface_change_confirmed'
    assert view.masks[0][1][170,75]
    assert np.array_equal(before, original)
    view, events = observation(detector, after, components, 6)
    assert view.masks and not events  # One observation record, not an alert per frame.


def test_transient_utensil_or_single_changed_frame_does_not_confirm():
    before, after, components = inputs(); detector = SurfaceChangeDetector(); settled(detector, before, components)
    observation(detector, after, components, 3)
    for i in (4,5,6): view, events = observation(detector, before, components, i)
    assert not view.masks and not detector.confirmed


@pytest.mark.parametrize('bias', [10,30])
def test_component_wide_exposure_shift_does_not_mark_new_surfaces(bias):
    before, _, components = inputs(); detector = SurfaceChangeDetector(); settled(detector, before, components)
    after = np.clip(before.astype('int16')+bias,0,255).astype('uint8')
    for i in (3,4,5): view, events = observation(detector, after, components, i)
    assert not view.masks and not detector.confirmed


def test_lost_or_uncertain_component_does_not_supply_a_cue():
    before, after, components = inputs(); detector = SurfaceChangeDetector(); settled(detector, before, components)
    bad = [c.copy() for c in components]; bad[2].uncertain = True
    for i in (3,4,5): view, events = observation(detector, after, bad, i)
    assert not view.masks and not detector.confirmed


def test_removed_area_outside_after_food_is_not_a_new_surface():
    before, components, background = scene(); detector = SurfaceChangeDetector(); settled(detector, before, components)
    after = before.copy(); after[153:177,58:82] = background[153:177,58:82]
    components = [c.copy() for c in components]; components[2].mask[153:177,58:82] = False
    for i in (3,4,5): view, events = observation(detector, after, components, i)
    assert not view.masks


def test_rigid_camera_translation_does_not_create_a_surface():
    before, _, components = inputs(); detector = SurfaceChangeDetector(); settled(detector,before,components)
    matrix = np.float32([[1,0,5],[0,1,3]])
    after = cv2.warpAffine(before,matrix,(320,240))
    moved = [c.copy() for c in components]
    for c in moved:c.mask=cv2.warpAffine(c.mask.astype('uint8'),matrix,(320,240),flags=cv2.INTER_NEAREST).astype(bool)
    for i in (3,4,5): view, events = observation(detector,after,moved,i)
    assert not view.masks and not detector.confirmed


def test_preview_guard_hides_stale_occluded_or_misplaced_surfaces():
    _, image, components = inputs(); mask=np.zeros(image.shape[:2],bool);mask[155:185,60:93]=True
    view = SurfaceView(Frame(image,5,2.5),(('component_03',mask),),tuple(components),time.monotonic())
    assert len(visible_surface_masks(image,view,components))==1
    occluded = image.copy();occluded[mask]=(20,20,20)
    assert not visible_surface_masks(occluded,view,components)
    stale=SurfaceView(view.frame,view.masks,view.components,time.monotonic()-10)
    assert not visible_surface_masks(image,stale,components)
    moved = [c.copy() for c in components];moved[2].mask[:]=False
    assert not visible_surface_masks(image,view,moved)
    result = hatch_surfaces(image,[mask])
    assert np.array_equal(result[~cv2.dilate(mask.astype('uint8'),np.ones((7,7),'uint8')).astype(bool)], image[~cv2.dilate(mask.astype('uint8'),np.ones((7,7),'uint8')).astype(bool)])
    assert not np.array_equal(result[mask],image[mask])


def test_monitor_is_optional_and_toggle_discards_inflight_results_and_logs_setting(tmp_path):
    logger=TrialLogger(tmp_path,{})
    monitor=SurfaceChangeMonitor(logger)
    before,after,components=inputs()
    assert monitor.thread is None and not monitor.enabled
    try:
        monitor.set_enabled(True);generation=monitor.generation
        for i in range(6):
            monitor.observe(Frame(before if i<3 else after,i,i*.5),components)
            until(lambda:not monitor.results.empty());monitor.poll()
        assert monitor.view.masks
        monitor.set_enabled(False)
        assert monitor.view is None
        monitor.results.put((generation,(SurfaceView(Frame(after,9,4.5),(('component_03',components[2].mask),),tuple(components),time.monotonic()),[]),None))
        monitor.poll();assert monitor.view is None
        log=[json.loads(line) for line in (logger.path/'events.jsonl').read_text().splitlines()]
        assert [row['enabled'] for row in log if row['event']=='surface_visualization_changed']==[True,False]
        confirmed=[row for row in log if row['event']=='surface_change_confirmed']
        assert confirmed and (logger.path/confirmed[0]['mask_reference']).exists()
        assert len(confirmed[0]['temporal_observations'])==3
        for evidence in confirmed[0]['temporal_observations']:
            assert (logger.path/evidence['rgb_reference']).exists()
            assert any(s['kind']==evidence['component_snapshot_kind'] for s in logger.state['component_snapshots'])
        assert not logger.state['samples']
    finally:monitor.close()


def test_trial_toggle_does_not_change_sample_sensor_or_condition_and_a_has_no_spatial_data(tmp_path):
    config=load_study('configs/study_live_meal.yaml');config['output_dir']=str(tmp_path)
    session=StudySession(config,'surface');session.prepare_trial();session.begin();host=StudyHost(config,session)
    try:
        sensor=session.runtime.sampler.sensor;before=dict(sensor.cursors)
        session.sample_start();pending=session.runtime.sampler.pending
        host.dispatch('researcher','surface_changes',dict(enabled=True))
        assert session.runtime.sampler.pending is pending and dict(sensor.cursors)==before
        assert 'surface_changes_enabled' not in participant_state(session,'A')
        assert participant_state(session,'B')['surface_changes_enabled']
        saved=json.loads((session.logger.path/'trial.json').read_text())
        assert saved['experiment']['surface_changes_enabled'] is True
        with pytest.raises(ValueError):host.dispatch('participant','surface_changes',dict(enabled=False))
        host.dispatch('researcher','surface_changes',dict(enabled=False))
        assert not participant_state(session,'B')['surface_changes_enabled']
        assert session.trial.condition=='A' and dict(sensor.cursors)==before
    finally:session.close()


@pytest.mark.parametrize('value',['true',1,None])
def test_toggle_requires_an_actual_boolean(value,tmp_path):
    config=load_study('configs/study_pilot.yaml')
    with pytest.raises(ValueError):meal_configuration(config,'meal_01',dict(surface_changes_enabled=value),'dry-run')


def test_hatching_is_optional_and_leaves_sample_marker_rendering_identical():
    _, image, components=inputs();mask=np.zeros(image.shape[:2],bool);mask[155:180,60:90]=True
    view=SurfaceView(Frame(image,5,2.5),(('component_03',mask),),tuple(components),time.monotonic())
    markers=[dict(sample_id=1,result='NEGATIVE',point=[220,170]),dict(sample_id=2,result='POSITIVE',point=[70,60])]
    original=spatial_context_image(image,components,markers)
    result=spatial_context_image(image,components,markers,view)
    for x,y in [m['point'] for m in markers]:assert np.array_equal(original[y-14:y+14,x-14:x+14],result[y-14:y+14,x-14:x+14])
    assert not np.array_equal(original,result)


def test_local_luminance_shadow_does_not_supply_a_surface_cue():
    before,_,components=inputs(); detector=SurfaceChangeDetector();settled(detector,before,components)
    lab=cv2.cvtColor(before,cv2.COLOR_BGR2LAB)
    lab[153:187,58:96,0]=np.clip(lab[153:187,58:96,0].astype('int16')-45,0,255).astype('uint8')
    shadow=cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)
    for i in (3,4,5):view,events=observation(detector,shadow,components,i)
    assert not view.masks


def test_mask_review_and_timeline_reset_hide_existing_cues(tmp_path):
    logger=TrialLogger(tmp_path,{});monitor=SurfaceChangeMonitor(logger)
    before,after,components=inputs()
    try:
        monitor.set_enabled(True)
        for i in range(6):
            monitor.observe(Frame(before if i<3 else after,i,i*.5),components)
            until(lambda:not monitor.results.empty());monitor.poll()
        assert monitor.view.masks
        monitor.observe(Frame(after,6,3.),components,valid=False)
        assert monitor.view is None
        monitor.observe(Frame(after,7,3.5),components,reference_key=1)
        until(lambda:not monitor.results.empty());monitor.poll()
        assert not monitor.view.masks
        monitor.observe(Frame(after,0,0.),components,reference_key=1)
        assert monitor.view is None
    finally:monitor.close()


def test_blocked_surface_work_does_not_block_sampling_or_draw_sensor_results(tmp_path,monkeypatch):
    import threading
    entered=threading.Event();release=threading.Event()
    original=SurfaceChangeDetector.process
    def blocked(self,snapshot):
        entered.set();assert release.wait(3.);return original(self,snapshot)
    monkeypatch.setattr(SurfaceChangeDetector,'process',blocked)
    config=load_study('configs/study_live_meal.yaml');config['output_dir']=str(tmp_path)
    config['sample_review_mode']='automatic'  # Retained mode isolates surface-worker independence.
    session=StudySession(config,'independent');session.prepare_trial();session.begin()
    try:
        session.set_surface_changes(True);session.observe_surfaces();assert entered.wait(1.)
        assert not session.runtime.sampler.samples
        session.sample_start();event=session.sample_complete()
        assert event.status=='completed' and session.runtime.sampler.pending is None
        assert session.surface_monitor.view is None
        session.set_surface_changes(False)
        assert not participant_state(session,'B')['surface_changes_enabled']
    finally:release.set();session.close()


def test_browser_toggle_side_legend_and_automatic_sampling_keep_cues_descriptive(tmp_path):
    import os,base64,threading
    from pathlib import Path
    from src.experiment_server import make_server
    from tests.test_live_camera import live_runtime
    from tools.validate_participant_ui import ChromePage
    if os.environ.get('RUN_RESEARCHER_BROWSER_TESTS')!='1':pytest.skip('Set RUN_RESEARCHER_BROWSER_TESTS=1 for Chrome checks')
    chrome=Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
    if not chrome.exists():pytest.skip('Chrome not installed')
    config=load_study('configs/study_pilot.yaml');config['output_dir']=str(tmp_path/'study');config['sample_review_mode']='automatic'
    runtime,source,tracker=live_runtime(tmp_path/'camera')
    session=StudySession(config,'surface_browser',mode='webcam',runtime_factory=lambda *args:runtime)
    session.prepare_trial();host=StudyHost(config,session)
    server=make_server(host,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();host.worker.start()
    before,after,_=inputs();current={'image':before};stop=threading.Event()
    def capture():
        while not stop.is_set():
            source.index+=14;source.push(current['image']);stop.wait(.52)
    feeder=threading.Thread(target=capture,daemon=True);feeder.start()
    researcher=a=b=None
    try:
        root=f'http://127.0.0.1:{server.server_address[1]}'
        researcher=ChromePage(chrome,root+'/researcher#'+host.tokens['researcher'])
        researcher.wait("state.ready && Boolean(document.getElementById('surface-changes-toggle'))")
        def click(page,selector):
            page.wait(f"Boolean(document.querySelector({json.dumps(selector)})) && !document.querySelector({json.dumps(selector)}).disabled")
            point=page.evaluate(f"(()=>{{let b=document.querySelector({json.dumps(selector)});b.scrollIntoView({{block:'center'}});let r=b.getBoundingClientRect();return {{x:r.x+r.width/2,y:r.y+r.height/2}}}})()")
            page.call('Input.dispatchMouseEvent',dict(type='mousePressed',button='left',clickCount=1,**point));page.call('Input.dispatchMouseEvent',dict(type='mouseReleased',button='left',clickCount=1,**point))
        click(researcher,'#surface-changes-toggle');researcher.wait('state.surface_changes.enabled')
        until(lambda:session.surface_monitor.view is not None,timeout=5.)
        until(lambda:session.surface_monitor.reference_frame is not None,timeout=6.)
        current['image']=after
        until(lambda:session.surface_monitor.view is not None and bool(session.surface_monitor.view.masks),timeout=8.)
        click(researcher,'#normal-panel [data-control=begin]');researcher.wait("state.trial.phase==='SAMPLING'")
        a=ChromePage(chrome,root+'/participant#'+host.view_tokens['A']);b=ChromePage(chrome,root+'/participant#'+host.view_tokens['B'])
        a.wait("state.phase==='SAMPLING'");b.wait("state.phase==='SAMPLING' && document.getElementById('meal')?.naturalWidth>0")
        for page in (a,b):
            assert page.evaluate("!document.querySelector('.participant-target,.participant-notice')")
            assert page.evaluate("!/target allergen|simulated/i.test(document.body.innerText)")
            assert page.evaluate("!('target_allergen' in state) && !('target' in state.wording) && !('notice' in state.wording)")
        assert a.evaluate("!document.getElementById('participant-legend') && !document.getElementById('meal') && !('surface_changes_enabled' in state)")
        assert b.evaluate("document.getElementById('participant-legend').getBoundingClientRect().left>=document.getElementById('meal').getBoundingClientRect().right")
        assert b.evaluate("document.querySelectorAll('.legend-marker').length===3 && !document.getElementById('surface-legend').classList.contains('hidden')")
        assert b.evaluate("document.getElementById('surface-legend').getBoundingClientRect().bottom<=document.getElementById('participant-legend').getBoundingClientRect().bottom-2")
        assert b.evaluate("document.getElementById('participant-legend').scrollHeight<=document.getElementById('participant-legend').clientHeight+1")
        assert b.evaluate("getComputedStyle(document.querySelector('.legend-marker.negative')).backgroundColor")== 'rgb(19, 114, 77)'
        assert b.evaluate("getComputedStyle(document.querySelector('.legend-marker.positive')).backgroundColor")== 'rgb(180, 35, 24)'
        assert b.evaluate("!/retest|test required|untested|safe to eat/i.test(document.body.innerText)")
        directory=Path('results/surface_change_validation');directory.mkdir(parents=True,exist_ok=True)
        b.evaluate('window.scrollTo(0,0)');(directory/'participant_surface_legend.png').write_bytes(base64.b64decode(b.call('Page.captureScreenshot',dict(format='png'))['data']))
        # Optional observation creates neither a sample nor a sensor result.
        assert not runtime.sampler.samples and runtime.sampler.sensor.cursors['*']==0
        click(a,'#sample-control');b.wait("state.sample_control==='finish'")
        before_index=runtime.sampler.pending.before.frame.index
        until(lambda:runtime.worker.latest().packet.frame.index>before_index)
        click(b,'#sample-control');a.wait('state.history.length===1 && state.available')
        assert runtime.sampler.sensor.cursors['*']==1 and session.surface_monitor.view.masks
        assert b.evaluate("!document.getElementById('surface-legend').classList.contains('hidden')")
        click(researcher,'#surface-changes-toggle');researcher.wait('!state.surface_changes.enabled')
        b.wait("!state.surface_changes_enabled && document.getElementById('surface-legend').classList.contains('hidden')")
        assert session.surface_view() is None
        expected=cv2.imencode('.jpg',participant_image(session,'B'),[cv2.IMWRITE_JPEG_QUALITY,85])[1].tobytes()
        until(lambda:host.images.get('participant_B/frame.jpg')==expected)
        b.call('Emulation.setDeviceMetricsOverride',dict(width=390,height=844,deviceScaleFactor=1,mobile=False))
        assert b.evaluate('document.documentElement.scrollWidth<=window.innerWidth+1')
        assert b.evaluate("document.getElementById('participant-legend').getBoundingClientRect().top>=document.getElementById('meal').getBoundingClientRect().bottom")
        (directory/'participant_legend_mobile.png').write_bytes(base64.b64decode(b.call('Page.captureScreenshot',dict(format='png'))['data']))
    finally:
        stop.set();feeder.join(2.)
        for page in (b,a,researcher):
            if page:page.close()
        server.shutdown();server.server_close();thread.join(3.);host.stop.set();host.worker.join(5.)
