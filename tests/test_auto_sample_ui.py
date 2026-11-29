"""Participant-first completion and late corrections without detection changes."""
from copy import deepcopy
import json
import random

import numpy as np
import pytest

from src.experiment import StudySession, load_study
from src.experiment_presentation import participant_state, participant_image, participant_samples, component_color, labelled_component_regions
from src.researcher_setup import meal_configuration
from src.tracked_change import SampleAssociation
from tools.demo_sampling import scene


def auto_session(tmp_path, probabilistic=False):
    config=load_study('configs/study_pilot.yaml');config['output_dir']=str(tmp_path)
    labels=config['scenarios']['meal_01']['components']
    truth={label:dict(allergen_present=label in {'rice','tofu'}) for label in labels}
    plan=dict(mode='probabilistic',false_negative_rate=1.,false_positive_rate=0.) if probabilistic else dict(mode='scheduled',error_measurements=[1])
    config=meal_configuration(config,'meal_01',dict(food_truth=truth,sensor_plan=plan,sample_review_mode='automatic'),'dry-run')
    session=StudySession(config,'automatic',order=[dict(condition='A',scenario_id='meal_01')]);session.prepare_trial();session.begin()
    return session


def test_automatic_completion_releases_result_and_next_sample_without_researcher(tmp_path):
    session=auto_session(tmp_path)
    try:
        session.sample_start();event=session.sample_complete()
        assert session.runtime.sampler.pending is None and event.review_decision=='automatic' and not event.researcher_confirmed
        assert event.sensor_result=='POSITIVE'  # First error on clean fried chicken.
        assert len(participant_samples(session))==1
        a=participant_state(session,'A');b=participant_state(session,'B')
        assert a['available'] and b['available'] and a['history']==b['history']==[dict(sample_id=1,result='POSITIVE')]
        assert 'food_legend' not in a and len(b['food_legend'])==4
        session.sample_start();assert session.runtime.sampler.pending.sample_id==2
        assert session.runtime.sampler.sensor.measurement_count==1
    finally:session.close()


def test_late_override_replays_original_measurement_while_next_sample_is_active(tmp_path):
    session=auto_session(tmp_path)
    try:
        session.sample_start();event=session.sample_complete();session.sample_start()
        pending=session.runtime.sampler.pending;source=session.runtime.sampler.sensor
        before_rng=source.rng.getstate();before_cursors=dict(source.cursors)
        session.open_sample_correction(1)
        original=session.runtime.components[2].mask.copy();session.runtime.components[2].mask[:]=False
        # The old captured tofu mask remains available despite a later lost mask.
        corrected=session.correct_completed_sample(1,75,172,'component_03')
        assert corrected is event and event.food_component_label=='tofu'
        assert event.sensor_result=='NEGATIVE' and event.comparison_metadata['original_sensor_result']=='POSITIVE'
        assert event.comparison_metadata['simulated_sensor']['measurement_number']==1
        assert event.comparison_metadata['simulated_sensor']['sensor_classification']=='false_negative'
        assert source.measurement_count==1 and source.rng.getstate()==before_rng and dict(source.cursors)==before_cursors
        assert session.runtime.sampler.pending is pending and session.runtime.sampler.state=='SAMPLING_STARTED'
        assert len(session.runtime.sampler.samples)==1 and len(event.comparison_metadata['correction_history'])==1
        session.runtime.components[2].mask=original
        session.close_sample_correction();session.sample_complete()
        assert source.measurement_count==2
        assert session.runtime.sampler.samples[1].sensor_result=='POSITIVE'  # Tofu, second measurement correct.
        saved=json.loads((session.logger.path/'trial.json').read_text())
        assert saved['samples'][0]['comparison_metadata']['correction_history'][0]['sensor_redrawn'] is False
    finally:session.close()


class NoChange:
    calls=0
    def compare(self,*args):
        self.calls+=1
        return SampleAssociation('NO_VISIBLE_CHANGE',None,[],[],[],dict(warnings=[]))


def test_unassigned_sample_is_nonblocking_and_probability_replay_does_not_redraw(tmp_path):
    session=auto_session(tmp_path,probabilistic=True);detector=NoChange();session.runtime.sampler.detector=detector
    try:
        session.sample_start();event=session.sample_complete();sensor=session.runtime.sampler.sensor
        assert event.sensor_result=='INVALID' and event.food_component_id=='UNKNOWN'
        assert participant_state(session)['available'] and sensor.measurement_count==1
        original_draw=event.comparison_metadata['simulated_sensor']['probability_draw'];state=sensor.rng.getstate()
        assert original_draw==random.Random(7).random()
        session.open_sample_correction(1);session.correct_completed_sample(1,75,172,'component_03')
        assert event.sensor_result=='NEGATIVE' and event.comparison_metadata['simulated_sensor']['probability_draw']==original_draw
        assert sensor.rng.getstate()==state and sensor.measurement_count==1 and detector.calls==1
        assert event.comparison_metadata['automatic_detection_status']=='NO_VISIBLE_CHANGE'
        assert event.comparison_metadata['researcher_review']['automatic_component']['id']=='UNKNOWN'
        assert event.comparison_metadata['correction_history'][0]['before']['result']=='INVALID'
    finally:session.close()


def test_invalid_override_and_duplicate_finish_do_not_consume_another_result(tmp_path):
    session=auto_session(tmp_path)
    try:
        session.sample_start();event=session.sample_complete();snapshot=deepcopy(event.to_dict())
        with pytest.raises(ValueError):session.sample_complete()
        session.open_sample_correction(1)
        with pytest.raises(ValueError):session.correct_completed_sample(1,0,0,'component_01')
        assert event.to_dict()==snapshot and session.runtime.sampler.sensor.measurement_count==1
    finally:session.close()


def test_participant_food_colors_are_stable_distinct_and_independent_of_sensor_truth():
    image,foods,_=scene();colors={c.component_id:component_color(c) for c in foods}
    assert len(set(colors.values()))==4
    assert colors=={c.component_id:component_color(c) for c in reversed(foods)}
    original=[c.mask.copy() for c in foods];overlay=labelled_component_regions(image,foods)
    assert overlay.shape==image.shape and not np.array_equal(overlay,image)
    assert all(np.array_equal(mask,c.mask) for mask,c in zip(original,foods))
    altered=[c.copy() for c in foods]
    for c in altered:c.confidence=0.;c.uncertain=True;c.tracking_status='LOST'
    assert np.array_equal(overlay,labelled_component_regions(image,altered))


def test_browser_names_colors_automatic_results_and_nonblocking_late_override(tmp_path,monkeypatch):
    import base64,os,threading
    from pathlib import Path
    from src.experiment_server import StudyHost,make_server
    from tests.test_experiment_setup import meal_fixture
    from tests.test_guided_workflow import Detector
    from tests.test_live_camera import Source,Tracker,until
    from tools.validate_participant_ui import ChromePage
    if os.environ.get('RUN_RESEARCHER_BROWSER_TESTS')!='1':pytest.skip('Set RUN_RESEARCHER_BROWSER_TESTS=1 for Chrome validation')
    chrome=Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
    if not chrome.exists():pytest.skip('Chrome not installed')
    config=load_study('configs/study_live_meal.yaml');config['output_dir']=str(tmp_path);config['sample_review_mode']='automatic'
    labels=['Rice','Water spinach','Tofu'];image,foods=meal_fixture(labels);source=Source(image);tracker=Tracker()
    monkeypatch.setattr('src.camera_runtime.LiveCutieTracker',lambda *args:tracker)
    host=StudyHost(config,setup_mode='webcam',preview_factory=lambda settings:source)
    server=make_server(host,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();host.worker.start()
    researcher=None;a=None;b=None
    try:
        researcher=ChromePage(chrome,f'http://127.0.0.1:{server.server_address[1]}/researcher#{host.tokens["researcher"]}')
        researcher.wait("document.getElementById('setup') && state.camera_diagnostics?.camera?.connected")
        researcher.evaluate("window.browserErrors=[];window.addEventListener('error',e=>browserErrors.push(e.message));window.addEventListener('unhandledrejection',e=>browserErrors.push(String(e.reason)))")
        def click(page,selector,backend=False):
            page.wait(f"document.querySelector({json.dumps(selector)}) && !document.querySelector({json.dumps(selector)}).disabled")
            point=page.evaluate(f"(()=>{{let b=document.querySelector({json.dumps(selector)});b.scrollIntoView({{block:'center'}});let r=b.getBoundingClientRect(),x=r.x+r.width/2,y=r.y+r.height/2;return {{x,y,uncovered:document.elementFromPoint(x,y)===b}}}})()")
            assert point.pop('uncovered'),selector;seq=host.action_sequence
            page.call('Input.dispatchMouseEvent',dict(type='mousePressed',button='left',clickCount=1,**point));page.call('Input.dispatchMouseEvent',dict(type='mouseReleased',button='left',clickCount=1,**point))
            if backend:page.wait(f'state.action_feedback?.sequence>{seq}');assert not host.error,host.error
        def screenshot(page,name):
            directory=Path('results/participant_auto_ui_validation');directory.mkdir(parents=True,exist_ok=True)
            page.evaluate('window.scrollTo(0,0)');(directory/name).write_bytes(base64.b64decode(page.call('Page.captureScreenshot',dict(format='png'))['data']))
        click(researcher,'#food-regions .researcher-region-row:last-child button')
        researcher.evaluate(f"[...document.querySelectorAll('[data-region-label]')].forEach((el,index)=>el.value={json.dumps(labels)}[index]);document.querySelector('#setup [name=participant_id]').value='AUTO_UI';document.getElementById('experiment-condition').value='B';updateConditionOrder();document.getElementById('sensor-error-mode').value='probabilistic';updateSensorPlanControls();document.getElementById('false-negative-rate').value='100';document.getElementById('false-positive-rate').value='0'")
        researcher.evaluate("document.getElementById('ground-truth-mode').value='per_food';updateFoodRegionCount()")
        click(researcher,'#food-regions .researcher-region-row:first-child [data-allergen-present]')
        assert researcher.evaluate("document.getElementById('sample-review-mode').value")== 'automatic'
        click(researcher,'#start-session',True);researcher.wait("state.participant_id==='AUTO_UI'")
        session=host.session;runtime=session.runtime;runtime.food_detector.factory=lambda:Detector(foods)
        click(researcher,'#normal-panel [data-control=freeze]',True);click(researcher,'#normal-panel [data-control=detect_foods]',True)
        researcher.wait("state.mask_initialization.detection.state==='REVIEW'")
        click(researcher,'#normal-panel [data-control=accept_masks]',True);researcher.wait('state.ready');source.push(image)
        a=ChromePage(chrome,researcher.evaluate("participantURL('A')"));b=ChromePage(chrome,researcher.evaluate("participantURL('B')"))
        click(researcher,'#normal-panel [data-control=begin]',True);a.wait("state.phase==='SAMPLING'");b.wait("state.phase==='SAMPLING' && document.getElementById('meal')?.naturalWidth>0")
        assert a.evaluate("!document.getElementById('meal') && !document.getElementById('food-legend')")
        assert b.evaluate("[...document.querySelectorAll('#food-legend span')].map(el=>el.textContent)")==labels
        assert b.evaluate("new Set(state.food_legend.map(food=>food.color)).size")==3
        screenshot(b,'01_named_colored_food_regions.png')
        click(a,'#sample-control');b.wait("state.sample_control==='finish'");source.push(image)
        click(b,'#sample-control');a.wait('state.history.length===1 && state.available');b.wait('state.history.length===1 && state.available')
        assert a.evaluate('state.history[0].result')=='INVALID'
        assert not researcher.evaluate("document.querySelector('#normal-panel [data-control=confirm]')")
        assert runtime.sampler.sensor.measurement_count==1
        original_draw=runtime.sampler.samples[0].comparison_metadata['simulated_sensor']['probability_draw']
        screenshot(b,'02_unassigned_sample_without_waiting.png')
        # The participant starts another sample while the researcher edits sample 1.
        click(a,'#sample-control');b.wait("state.sample_control==='finish'")
        click(researcher,'[data-correct-sample="1"]',True);researcher.wait('state.sample_correction')
        researcher.evaluate("chooseSampleComponent('component_01')");researcher.wait('manual')
        ys,xs=np.nonzero(foods[0].mask);x=int(xs.mean());y=int(ys.mean())
        point=researcher.evaluate(f"(()=>{{let b=document.getElementById('research-meal');b.scrollIntoView({{block:'center'}});let r=b.getBoundingClientRect(),w=Number(b.dataset.viewWidth),h=Number(b.dataset.viewHeight),s=Math.min(r.width/w,r.height/h);return {{x:r.x+(r.width-w*s)/2+{x+.5}*s,y:r.y+(r.height-h*s)/2+{y+.5}*s}}}})()")
        researcher.call('Input.dispatchMouseEvent',dict(type='mousePressed',button='left',clickCount=1,**point));researcher.call('Input.dispatchMouseEvent',dict(type='mouseReleased',button='left',clickCount=1,**point))
        a.wait("state.history[0].result==='NEGATIVE'");b.wait("state.sample_foods[0].label==='Rice'")
        assert a.evaluate('state.sample_control')=='finish' and runtime.sampler.sensor.measurement_count==1
        assert runtime.sampler.samples[0].comparison_metadata['simulated_sensor']['probability_draw']==original_draw
        assert runtime.sampler.samples[0].comparison_metadata['simulated_sensor']['sensor_classification']=='false_negative'
        click(researcher,'#normal-panel [data-control=close_correction]',True);source.push(image)
        click(b,'#sample-control');a.wait('state.history.length===2 && state.available');b.wait('state.history.length===2 && state.available')
        assert runtime.sampler.sensor.measurement_count==2
        screenshot(b,'03_corrected_history_and_next_sample.png')
        # Actual detector: a whole-food change releases identity, with no made-up
        # location or mandatory researcher confirmation.
        click(a,'#sample-control');b.wait("state.sample_control==='finish'")
        changed=image.copy();changed[foods[0].mask]=(25,210,60)
        packet=source.push(changed)
        until(lambda:runtime.worker.latest().packet.frame.index==packet.frame.index)
        click(b,'#sample-control');a.wait('state.history.length===3 && state.available');b.wait('state.history.length===3 && state.available')
        event=runtime.sampler.samples[-1]
        assert event.food_component_label=='Rice' and event.detection_status=='FOOD_IDENTIFIED'
        assert event.x is None and event.y is None and event.change_region is None
        assert b.evaluate("document.getElementById('latest-sample').textContent.includes('Rice · location uncertain')")
        assert b.evaluate("document.getElementById('sample-history').textContent.includes('location uncertain')")
        assert a.evaluate("!JSON.stringify(state).includes('location_status')")
        assert runtime.sampler.sensor.measurement_count==3
        screenshot(b,'04_food_identified_location_uncertain.png')
        assert not researcher.evaluate('browserErrors')
    finally:
        for page in (b,a,researcher):
            if page:page.close()
        server.shutdown();server.server_close();thread.join(3.);host.stop.set();host.worker.join(5.)


def test_correcting_an_older_result_preserves_latest_measurement_and_rng_state(tmp_path):
    session=auto_session(tmp_path,probabilistic=True)
    try:
        session.sample_start();first=session.sample_complete()
        original_draw=first.comparison_metadata['simulated_sensor']['probability_draw']
        session.sample_start();session.sample_complete()
        sensor=session.runtime.sampler.sensor;latest=deepcopy(sensor.last_evaluation);state=sensor.rng.getstate();cursors=dict(sensor.cursors)
        session.open_sample_correction(1);session.correct_completed_sample(1,70,60,'component_01')
        assert first.comparison_metadata['simulated_sensor']['measurement_number']==1
        assert first.comparison_metadata['simulated_sensor']['probability_draw']==original_draw
        assert sensor.measurement_count==2 and sensor.last_evaluation==latest and sensor.rng.getstate()==state and dict(sensor.cursors)==cursors
        assert len(session.runtime.sampler.samples)==2
    finally:session.close()
