"""Researcher UI contract through the existing camera/session/controller path."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import threading
import urllib.request

import cv2
import numpy as np
import pytest

from src.camera_runtime import CameraRuntime
from src.experiment import StudySession, load_study
from src.experiment_presentation import participant_state, researcher_state
from src.experiment_server import StudyHost, make_server
from src.researcher_controls import control_state
from tools.demo_sampling import scene
from tests.test_live_camera import Source, Tracker, until


@pytest.fixture
def setup(tmp_path):
    config=load_study('configs/study_pilot.yaml');config['output_dir']=str(tmp_path)
    image,foods,_=scene();source=Source(image);tracker=Tracker()
    def factory(mode,scenario,sensor,logger):
        return CameraRuntime(scenario,sensor,logger,source=source,tracker_factory=lambda:tracker,
                             live_config=dict(camera={},cutie={},stale_seconds=1.,roi=None,record_camera=False))
    session=StudySession(config,'controls',mode='webcam',runtime_factory=factory)
    session.prepare_trial();host=StudyHost(config,session)
    yield session,host,source,foods
    host.stop.set()
    if host.worker.is_alive():host.worker.join(5.)
    else:session.close()


def send(host,command,**data):return host.dispatch('researcher',command,data)
def key(host,value):return send(host,'key',key=ord(value) if isinstance(value,str) else value)


def draw_masks(host,foods):
    send(host,'camera_freeze')
    for i,food in enumerate(foods):
        key(host,'c')
        contour=cv2.findContours(food.mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0][0]
        for x,y in contour[:,0,:]:send(host,'mouse',x=int(x),y=int(y))
        key(host,13)
        if i<len(foods)-1:key(host,9)


def initialize(session,host,foods):
    draw_masks(host,foods);key(host,'a');until(lambda:(session.runtime.tick() or session.runtime.ready))


def test_preparing_dependencies_manual_initialization_and_edit_preservation(setup):
    session,host,source,foods=setup;c=control_state(session)
    assert c['controls']['freeze']['enabled'] and c['controls']['edit']['enabled']
    for name in ('begin','before','after','accept_masks','play','step','positive'):
        assert not c['controls'][name]['enabled'] and c['controls'][name]['reason']
    assert 'automatic Grounding DINO / SAM 2' in c['initialization_method'] and 'Prepare Masks' in c['instruction']
    with pytest.raises(ValueError,match='accept the tracking masks'):send(host,'begin')
    with pytest.raises(ValueError,match='SAM2 point prompts'):key(host,'i')
    with pytest.raises(ValueError,match='recorded video'):key(host,'.')
    draw_masks(host,foods);runtime=session.runtime;frozen=runtime.frozen
    before=[c.mask.copy() for c in runtime.review_components];key(host,'e')
    assert runtime.frozen is frozen
    assert all(np.array_equal(a,c.mask) for a,c in zip(before,runtime.review_components))
    assert all(np.array_equal(a.mask,b.mask) for a,b in zip(foods,runtime.review_components))
    assert control_state(session)['controls']['accept_masks']['enabled']
    key(host,'a');until(lambda:(runtime.tick() or runtime.ready))
    assert control_state(session)['controls']['begin']['enabled']
    assert len(runtime.components)==4 and runtime.roi_locked
    assert not {'researcher_controls','action_feedback','error'} & participant_state(session).keys()


def test_polygon_dependencies_and_cancel_preserve_committed_masks(setup):
    session,host,source,foods=setup;send(host,'camera_freeze');key(host,'c')
    c=control_state(session)['controls']
    assert c['cancel_polygon']['enabled'] and not c['commit_polygon']['enabled']
    assert not c['accept_masks']['enabled'] and not c['select_component']['enabled']
    for x,y in ((30,30),(100,30),(100,90)):send(host,'mouse',x=x,y=y)
    assert control_state(session)['controls']['commit_polygon']['enabled']
    key(host,13);mask=session.runtime.review_components[0].mask.copy()
    key(host,'b');key(host,'x')
    assert np.array_equal(mask,session.runtime.review_components[0].mask)
    assert not control_state(session)['controls']['accept_masks']['enabled']


def test_sampling_confirm_reject_manual_and_cancel_route_existing_controller(setup):
    session,host,source,foods=setup;initialize(session,host,foods);send(host,'begin')
    assert control_state(session)['controls']['before']['enabled']
    for finish in ('accept','reject','cancel_sample'):
        send(host,'sample_start');assert control_state(session)['controls']['after']['enabled']
        if finish!='cancel_sample':
            packet=source.push(source.latest().frame.image)
            until(lambda:session.runtime.worker.latest().packet.frame.index==packet.frame.index)
            send(host,'sample_complete')
            assert control_state(session)['controls']['manual']['enabled']
            send(host,'mouse',x=222,y=172,manual=True)
            assert control_state(session)['controls']['confirm']['enabled']
        send(host,finish);assert not session.runtime.sampler.pending
    samples=session.runtime.sampler.samples
    assert [s.status for s in samples]==['completed','cancelled','cancelled']
    assert samples[0].food_component_label=='fried chicken' and samples[0].researcher_corrected
    assert [s.sensor_result for s in samples]==['NEGATIVE',None,None]
    send(host,'cancel_trial');assert control_state(session)['controls']['prepare']['enabled']
    send(host,'prepare');assert session.trial.phase=='PREPARING' and session.trial.trial_id=='trial_002'


def test_http_invalid_action_has_visible_researcher_only_feedback(setup):
    session,host,source,foods=setup;server=make_server(host,0)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();host.worker.start()
    try:
        url=f'http://127.0.0.1:{server.server_address[1]}/researcher/action'
        request=urllib.request.Request(url,json.dumps(dict(command='begin',data={})).encode(),
            {'X-Study-Token':host.tokens['researcher'],'Content-Type':'application/json'})
        assert urllib.request.urlopen(request).status==202
        until(lambda:host.action_sequence==1)
        with host.lock:
            r=host.snapshots['researcher'];p=host.snapshots['participant']
        assert not r['action_feedback']['ok'] and 'accept the tracking masks' in r['action_feedback']['message']
        assert r['error'] and 'action_feedback' not in p and 'researcher_controls' not in p
    finally:server.shutdown();server.server_close();thread.join(3.)


def test_browser_click_and_keyboard_share_routes_and_real_state_transitions(setup):
    if os.environ.get('RUN_RESEARCHER_BROWSER_TESTS')!='1':pytest.skip('Optional real Chrome/loopback validation: set RUN_RESEARCHER_BROWSER_TESTS=1')
    from tools.validate_participant_ui import ChromePage
    chrome=Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
    if not chrome.exists():pytest.skip('Chrome not installed')
    session,host,source,foods=setup;server=make_server(host,0)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();host.worker.start();page=None
    try:
        page=ChromePage(chrome,f'http://127.0.0.1:{server.server_address[1]}/researcher#{host.tokens["researcher"]}')
        page.wait("document.querySelector('[data-control=freeze]') && state.revision>0")
        page.evaluate("window.browserErrors=[];window.addEventListener('error',e=>browserErrors.push(e.message));window.addEventListener('unhandledrejection',e=>browserErrors.push(String(e.reason)))")
        def ready(name):page.wait(f"!document.querySelector('[data-control={name}]').disabled")
        def click(name):
            ready(name)
            point=page.evaluate(f"(()=>{{let b=document.querySelector('[data-control={name}]');let d=b.closest('details');if(d)d.open=true;b.scrollIntoView({{block:'center'}});let r=b.getBoundingClientRect(),x=r.x+r.width/2,y=r.y+r.height/2;return {{x,y,uncovered:document.elementFromPoint(x,y)===b}}}})()")
            assert point.pop('uncovered')
            page.call('Input.dispatchMouseEvent',dict(type='mousePressed',button='left',clickCount=1,**point))
            page.call('Input.dispatchMouseEvent',dict(type='mouseReleased',button='left',clickCount=1,**point))
        def shortcut(value,code):
            page.evaluate('document.activeElement.blur()')
            page.call('Input.dispatchKeyEvent',dict(type='keyDown',key=value,windowsVirtualKeyCode=code))
            page.call('Input.dispatchKeyEvent',dict(type='keyUp',key=value,windowsVirtualKeyCode=code))
        def expect_sequence(previous):page.wait(f'state.action_feedback?.sequence>{previous}')
        assert page.evaluate("document.querySelector('[data-control=begin]').disabled")
        shortcut('p',80);page.wait("document.getElementById('action-status').textContent.includes('Initialize')")
        assert page.evaluate("document.querySelector('[data-control=positive]').disabled")
        shortcut('i',73);page.wait("document.getElementById('action-status').textContent.includes('full-mask polygons')")
        shortcut('.',190);page.wait("document.getElementById('action-status').textContent.includes('recorded video')")
        # A direct illegal HTTP action must also surface its backend error at the top.
        page.evaluate("researcherRequest('begin')");page.wait("document.getElementById('error').textContent.includes('accept the tracking masks')")
        click('freeze');page.wait('state.vision_review');click('replace');page.wait('state.researcher_controls.editor_active')
        def image_click(x,y):
            page.wait("Number(document.getElementById('research-meal').dataset.viewWidth)>0")
            point=page.evaluate(f"(()=>{{let b=document.getElementById('research-meal');b.scrollIntoView({{block:'center'}});let r=b.getBoundingClientRect(),w=Number(b.dataset.viewWidth),h=Number(b.dataset.viewHeight),s=Math.min(r.width/w,r.height/h);return {{x:r.x+(r.width-w*s)/2+{x}*s,y:r.y+(r.height-h*s)/2+{y}*s}}}})()")
            sequence=host.action_sequence
            page.call('Input.dispatchMouseEvent',dict(type='mousePressed',button='left',clickCount=1,**point));page.call('Input.dispatchMouseEvent',dict(type='mouseReleased',button='left',clickCount=1,**point));expect_sequence(sequence)
        # A live preview can be loading between mousedown and click. Cached
        # decoded dimensions must keep that click valid when naturalWidth is 0.
        page.wait("Number(document.getElementById('research-meal').dataset.viewWidth)>0")
        sequence=host.action_sequence
        page.evaluate("(()=>{let b=document.getElementById('research-meal'),r=b.getBoundingClientRect(),w=Number(b.dataset.viewWidth),h=Number(b.dataset.viewHeight),s=Math.min(r.width/w,r.height/h);Object.defineProperty(b,'naturalWidth',{value:0,configurable:true});Object.defineProperty(b,'naturalHeight',{value:0,configurable:true});b.dispatchEvent(new MouseEvent('click',{clientX:r.x+(r.width-w*s)/2+30*s,clientY:r.y+(r.height-h*s)/2+30*s}));delete b.naturalWidth;delete b.naturalHeight;})()")
        expect_sequence(sequence);assert not host.error
        for i,food in enumerate(foods):
            if i:click('select_component');page.wait(f'state.researcher_controls.selected_component==={json.dumps(food.label)}');shortcut('c',67);page.wait('state.researcher_controls.editor_active')
            for x,y in cv2.findContours(food.mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0][0][:,0,:]:image_click(int(x),int(y))
            if i%2:click('commit_polygon')
            else:ready('commit_polygon');shortcut('Enter',13)
            page.wait('!state.researcher_controls.editor_active')
        click('edit');page.wait("state.message.includes('existing frozen frame')")
        click('accept_masks');page.wait('state.ready');click('begin');page.wait("state.trial.phase==='SAMPLING'")
        click('play');expect_sequence(host.action_sequence-1)
        until(lambda:session.runtime.worker.paused.is_set())
        shortcut('p',80);until(lambda:not session.runtime.worker.paused.is_set())
        # Button and keyboard BEFORE/AFTER/confirm/reject exercise identical routes.
        for i in range(2):
            ready('before')
            if i:shortcut(' ',32)
            else:click('before')
            page.wait("state.sampling_state==='SAMPLING_STARTED'");source.push(source.latest().frame.image)
            if i:click('after')
            else:ready('after');shortcut('Enter',13)
            page.wait("state.sampling_state==='AWAITING_REVIEW'")
            if i:shortcut('m',77)
            else:click('manual')
            page.wait('manual');image_click(222,172)
            if i:click('reject')
            else:shortcut('y',89)
            page.wait("state.researcher_controls.controls.before.enabled")
        click('before');page.wait("state.sampling_state==='SAMPLING_STARTED'");shortcut('Escape',27);page.wait("state.researcher_controls.controls.before.enabled")
        # Other half of confirm/reject/cancel parity.
        click('before');page.wait("state.sampling_state==='SAMPLING_STARTED'");source.push(source.latest().frame.image);click('after');page.wait("state.sampling_state==='AWAITING_REVIEW'");click('confirm');page.wait("state.researcher_controls.controls.before.enabled")
        click('before');page.wait("state.sampling_state==='SAMPLING_STARTED'");source.push(source.latest().frame.image);click('after');page.wait("state.sampling_state==='AWAITING_REVIEW'");shortcut('n',78);page.wait("state.researcher_controls.controls.before.enabled")
        click('before');page.wait("state.sampling_state==='SAMPLING_STARTED'");click('cancel_sample');page.wait("state.researcher_controls.controls.before.enabled")
        click('edit');page.wait('state.vision_review');click('append');page.wait('state.researcher_controls.editor_active');shortcut('x',88);page.wait('!state.researcher_controls.editor_active')
        shortcut('b',66);page.wait('state.researcher_controls.editor_active');click('cancel_polygon');page.wait('!state.researcher_controls.editor_active')
        shortcut('a',65);page.wait('state.ready');shortcut('p',80)
        click('cancel_trial');page.wait("state.trial.phase==='CANCELLED'");click('prepare');page.wait("state.trial.phase==='PREPARING'")
        shortcut('f',70);page.wait('state.vision_review');shortcut('Tab',9);page.wait('state.researcher_controls.selected_component===\"broccoli\"')
        shortcut('e',69);page.wait("state.message.includes('existing frozen frame')")
        assert page.evaluate('browserErrors')==[]
        events=[json.loads(line) for line in (session.path/'trials/trial_001/events.jsonl').read_text().splitlines()]
        requested=[e['command'] for e in events if e.get('action')=='ui_request']
        assert all(command in requested for command in ('begin','camera_freeze','sample_start','sample_complete','accept','reject','cancel_sample','mouse','key','cancel_trial'))
    finally:
        if page:page.close()
        server.shutdown();server.server_close();thread.join(3.)


def test_recorded_video_keeps_component_selection_outside_review(tmp_path):
    config=load_study('configs/study_pilot.yaml');config['output_dir']=str(tmp_path)
    session=StudySession(config,'recorded_controls')
    try:
        session.prepare_trial()
        session.runtime.app=SimpleNamespace(review=False,editor=None)
        assert control_state(session)['controls']['select_component']['enabled']
        assert control_state(session)['controls']['positive']['enabled']
    finally:session.close()
