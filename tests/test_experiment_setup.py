"""Free meal definitions, explicit conditions, and reproducible simulated sensor errors."""
from copy import deepcopy
import json

import numpy as np
import pytest

from src.camera_runtime import CameraRuntime
from src.experiment import StudySession, load_study, scenario_sensor
from src.experiment_server import StudyHost
from src.live_cutie import live_channels
from src.models import FoodComponent
from src.researcher_setup import meal_configuration
from src.sensor_simulation import FoodRegionSensorSimulator, validate_sensor_plan
from tests.test_live_camera import Source, Tracker, until
from tests.test_guided_workflow import Detector
from tools.demo_sampling import scene


def meal_fixture(labels):
    image=np.full((180,300,3),110,'uint8');foods=[]
    for i,label in enumerate(labels):
        mask=np.zeros(image.shape[:2],bool);x=8+i*int(280/len(labels));mask[35:125,x:x+int(220/len(labels))]=True
        image[mask]=(100+i*21,150,170)
        foods.append(FoodComponent(f'component_{i+1:02d}',label,mask))
    return image,foods


@pytest.mark.parametrize('count',[1,3,5])
def test_custom_region_count_drives_prompts_review_channels_and_frozen_session(tmp_path,count,monkeypatch):
    config=load_study('configs/study_live_meal.yaml');config['output_dir']=str(tmp_path);original=deepcopy(config)
    labels=[f'Food region {i+1}' for i in range(count)];image,foods=meal_fixture(labels);source=Source(image);tracker=Tracker()
    monkeypatch.setattr('src.camera_runtime.LiveCutieTracker',lambda *args:tracker)
    host=StudyHost(config,setup_mode='webcam',preview_factory=lambda settings:source)
    try:
        host.open_setup_camera()
        host.dispatch('researcher','setup',dict(participant_id='custom',scenario_id='meal_01',meal_name='My meal',components=labels,condition='B'))
        runtime=host.session.runtime;detector=Detector(foods);runtime.food_detector.factory=lambda:detector
        runtime.freeze_setup();runtime.detect_foods();until(lambda:(runtime.tick() or not runtime.food_detector.busy))
        assert detector.calls[0][1]==labels
        assert len(runtime.initialization_state()['foods'])==count
        runtime.accept_masks();until(lambda:(runtime.tick() or runtime.ready))
        assert [c.label for c in tracker.components]==labels
        assert live_channels(tracker.components)[1].shape==(count,*image.shape[:2])
        assert config==original
        saved=json.loads((host.session.path/'session.json').read_text())
        custom=saved['config']['scenarios']['meal_01']
        assert custom['components']==labels and custom['researcher_meal_setup']['region_count']==count
        assert saved['order']==[dict(condition='B',scenario_id='meal_01')]
        assert host.session.trial.condition=='B'
    finally:
        if host.session:host.session.close()
        elif host.setup_camera:host.setup_camera.close()


@pytest.mark.parametrize('labels',[[],[''],['Rice',' rice '],['rice',7],'rice'])
def test_invalid_labels_do_not_create_session_or_mutate_template(tmp_path,labels):
    config=load_study('configs/study_live_meal.yaml');config['output_dir']=str(tmp_path);original=deepcopy(config)
    source=Source(scene()[0]);host=StudyHost(config,setup_mode='webcam',preview_factory=lambda settings:source)
    try:
        host.open_setup_camera()
        with pytest.raises(ValueError):host.dispatch('researcher','setup',dict(participant_id='invalid',components=labels,scenario_id='meal_01'))
        assert host.session is None and host.setup_camera is source and not source.closed and config==original
    finally:source.close()


@pytest.mark.parametrize('condition',['A','B'])
def test_condition_choice_is_the_recorded_single_experiment(tmp_path,condition):
    config=load_study('configs/study_pilot.yaml');config['output_dir']=str(tmp_path);host=StudyHost(config)
    try:
        host.dispatch('researcher','setup',dict(participant_id='P002',scenario_id='meal_01',condition=condition))
        assert host.session.record.order==[dict(condition=condition,scenario_id='meal_01')]
        assert host.session.trial.condition==condition
        assert config['participant_orders']['P002'][0]['condition']=='B'
    finally:
        if host.session:host.session.close()


@pytest.mark.parametrize('present,classification,result',[(True,'false_negative','NEGATIVE'),(False,'false_positive','POSITIVE')])
def test_scheduled_first_measurement_error_then_correct_results(present,classification,result):
    sensor=FoodRegionSensorSimulator({'rice':dict(allergen_present=present)},'peanut',plan=dict(mode='scheduled',error_measurements=[1]))
    assert sensor.result('rice')==result
    assert sensor.last_evaluation['sensor_classification']==classification
    assert sensor.last_evaluation['measurement_number']==1
    assert sensor.result('rice')==('POSITIVE' if present else 'NEGATIVE')
    assert not sensor.last_evaluation['error_applied'] and sensor.last_evaluation['measurement_number']==2


@pytest.mark.parametrize('fn,fp,expected',[(1,0,['NEGATIVE','NEGATIVE']),(0,1,['POSITIVE','POSITIVE']),(0,0,['POSITIVE','NEGATIVE'])])
def test_probability_endpoints_apply_to_the_correct_truth_class(fn,fp,expected):
    sensor=FoodRegionSensorSimulator({'rice':dict(allergen_present=True),'salad':dict(allergen_present=False)},'peanut',plan=dict(mode='probabilistic',false_negative_rate=fn,false_positive_rate=fp))
    assert [sensor.result(label) for label in ['rice','salad']]==expected


def test_probabilities_are_reproducible_and_original_draws_are_auditable():
    truth={'rice':dict(allergen_present=True),'salad':dict(allergen_present=False)}
    plan=dict(mode='probabilistic',false_negative_rate=.3,false_positive_rate=.4)
    one=FoodRegionSensorSimulator(truth,'peanut',seed=19,plan=plan);two=FoodRegionSensorSimulator(truth,'peanut',seed=19,plan=plan)
    results=[]
    for label in ['rice','salad']*12:
        results.append(one.result(label));assert two.result(label)==results[-1]
        assert one.last_evaluation==two.last_evaluation
        assert 0<=one.last_evaluation['probability_draw']<1
    assert set(results)=={'POSITIVE','NEGATIVE'}


@pytest.mark.parametrize('plan',[dict(mode='bad'),dict(mode='scheduled',error_measurements=[]),dict(mode='scheduled',error_measurements=[0]),dict(mode='scheduled',error_measurements=[1.5]),dict(mode='probabilistic',false_negative_rate=1.1),dict(mode='probabilistic',false_positive_rate=float('nan'))])
def test_invalid_error_plans_are_rejected(plan):
    with pytest.raises(ValueError):validate_sensor_plan(plan)


def test_cancelled_rejected_samples_do_not_consume_error_plan_and_truth_is_logged(tmp_path):
    config=load_study('configs/study_pilot.yaml');config['output_dir']=str(tmp_path)
    labels=config['scenarios']['meal_01']['components']
    truth={label:dict(allergen_present=label=='rice') for label in labels}
    custom=meal_configuration(config,'meal_01',dict(components=labels,food_truth=truth,target_allergen='sesame',sensor_plan=dict(mode='scheduled',error_measurements=[1]),sensor_seed=13),'dry-run')
    session=StudySession(custom,'audit',order=[dict(condition='A',scenario_id='meal_01')])
    try:
        session.prepare_trial();session.begin();session.sample_start();session.sample_cancel()
        session.sample_start();session.sample_complete();session.sample_review(False)
        assert session.runtime.sampler.sensor.measurement_count==0
        session.sample_start();session.sample_complete();event=session.sample_review()
        result=event.comparison_metadata['simulated_sensor']
        assert result['measurement_number']==1 and result['sensor_classification']=='false_positive'
        assert not result['allergen_present'] and event.sensor_result=='POSITIVE'
        session.sample_start();session.sample_complete();second=session.sample_review()
        assert second.comparison_metadata['simulated_sensor']['measurement_number']==2
        assert not second.comparison_metadata['simulated_sensor']['error_applied']
        saved=json.loads((session.logger.path/'trial.json').read_text())
        assert saved['samples'][2]['comparison_metadata']['simulated_sensor']==result
        assert saved['experiment']['scenario']['food_truth']==truth
        assert session.trial.scenario['ground_truth_decision']=='DO_NOT_EAT'
        session.finish_sampling();session.decide('EAT');session.confidence(80)
        assert session.trial.final['decision_correct']==0
    finally:session.close()


def test_clean_meal_truth_is_not_changed_by_false_positive_sensor_result(tmp_path):
    config=load_study('configs/study_pilot.yaml');labels=config['scenarios']['meal_01']['components']
    scenario=meal_configuration(config,'meal_01',dict(food_truth={label:dict(allergen_present=False) for label in labels},sensor_plan=dict(mode='scheduled',error_measurements=[1])),'dry-run')['scenarios']['meal_01']
    assert scenario['ground_truth_decision']=='EAT'
    sensor=scenario_sensor(scenario);assert sensor.result('rice')=='POSITIVE'
    assert sensor.last_evaluation['sensor_classification']=='false_positive'
    assert scenario['ground_truth_decision']=='EAT'


@pytest.mark.parametrize('error_mode,contaminated',[('correct',False),('correct',True),('false_positive_once',False),('false_negative_once',True)])
def test_browser_custom_experiment_condition_truth_errors_and_both_links(tmp_path,monkeypatch,error_mode,contaminated):
    import base64
    import os
    from pathlib import Path
    import threading
    from src.experiment_server import make_server
    from tools.validate_participant_ui import ChromePage
    if os.environ.get('RUN_RESEARCHER_BROWSER_TESTS')!='1':pytest.skip('Set RUN_RESEARCHER_BROWSER_TESTS=1 for Chrome validation')
    chrome=Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
    if not chrome.exists():pytest.skip('Chrome not installed')
    config=load_study('configs/study_live_meal.yaml');config['output_dir']=str(tmp_path)
    labels=['Pasta','Beans','Salad'];image,foods=meal_fixture(labels);source=Source(image);tracker=Tracker()
    monkeypatch.setattr('src.camera_runtime.LiveCutieTracker',lambda *args:tracker)
    host=StudyHost(config,setup_mode='webcam',preview_factory=lambda settings:source)
    server=make_server(host,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();host.worker.start()
    researcher=None;view_a=None;view_b=None
    try:
        researcher=ChromePage(chrome,f'http://127.0.0.1:{server.server_address[1]}/researcher#{host.tokens["researcher"]}')
        researcher.wait("document.getElementById('setup') && state.camera_diagnostics?.camera?.connected")
        researcher.evaluate("window.browserErrors=[];window.addEventListener('error',e=>browserErrors.push(e.message));window.addEventListener('unhandledrejection',e=>browserErrors.push(String(e.reason)))")
        def click(page,selector,backend=True):
            page.wait(f"document.querySelector({json.dumps(selector)}) && !document.querySelector({json.dumps(selector)}).disabled")
            point=page.evaluate(f"(()=>{{let b=document.querySelector({json.dumps(selector)});b.scrollIntoView({{block:'center'}});let r=b.getBoundingClientRect(),x=r.x+r.width/2,y=r.y+r.height/2;return {{x,y,uncovered:document.elementFromPoint(x,y)===b}}}})()")
            assert point.pop('uncovered'),selector;sequence=host.action_sequence
            page.call('Input.dispatchMouseEvent',dict(type='mousePressed',button='left',clickCount=1,**point));page.call('Input.dispatchMouseEvent',dict(type='mouseReleased',button='left',clickCount=1,**point))
            if backend:page.wait(f'state.action_feedback?.sequence>{sequence}');assert not host.error,host.error
        def snapshot(page,name):
            output=Path('results/custom_experiment_ui_validation');output.mkdir(parents=True,exist_ok=True)
            page.evaluate('window.scrollTo(0,0)');(output/name).write_bytes(base64.b64decode(page.call('Page.captureScreenshot',dict(format='png',captureBeyondViewport=True))['data']))
        # Remove two template foods, edit freely, then add a third region.
        click(researcher,'#food-regions .researcher-region-row:last-child button',False)
        click(researcher,'#food-regions .researcher-region-row:last-child button',False)
        click(researcher,'#add-food-region',False)
        researcher.evaluate("document.getElementById('sample-review-mode').value='manual';document.querySelector('#setup [name=participant_id]').value='CUSTOM_UI';document.querySelector('#setup [name=meal_name]').value='Custom lunch';document.getElementById('experiment-condition').value='B';updateConditionOrder()")
        researcher.evaluate(f"[...document.querySelectorAll('[data-region-label]')].forEach((el,index)=>el.value={json.dumps(labels)}[index])")
        assert researcher.evaluate("document.getElementById('sensor-error-mode').value")=='correct'
        researcher.evaluate(f"document.getElementById('sensor-error-mode').value={json.dumps(error_mode)};updateSensorPlanControls()")
        if error_mode=='false_negative_once':
            researcher.evaluate("document.getElementById('ground-truth-mode').value='per_food';updateFoodRegionCount()")
            click(researcher,'#food-regions .researcher-region-row:first-child [data-allergen-present]',False)
        assert researcher.evaluate("[...document.querySelectorAll('#sensor-error-mode option')].map(o=>o.textContent)")==['Normal','False Positive','False Negative']
        assert researcher.evaluate("!document.getElementById('sensor-seed') && !document.getElementById('error-measurements') && !document.getElementById('false-negative-rate') && !document.getElementById('first-false-positive')")
        snapshot(researcher,error_mode+('_contaminated' if contaminated else '_clean')+'_setup.png')
        assert researcher.evaluate("document.getElementById('food-region-count').textContent.includes('3 food components')")
        assert not researcher.evaluate("document.getElementById('advanced').open")
        if error_mode=='false_positive_once':snapshot(researcher,'01_free_experiment_setup.png')
        click(researcher,'#start-session');researcher.wait("state.trial?.phase==='PREPARING'")
        session=host.session;runtime=session.runtime;runtime.food_detector.factory=lambda:Detector(foods)
        assert session.trial.condition=='B' and len(session.record.order)==1
        assert runtime.labels==labels and session.trial.scenario['target_allergen']=='unspecified'
        assert session.trial.scenario['food_truth']['Pasta']['allergen_present']==(error_mode=='false_negative_once')
        assert session.trial.scenario['sensor_plan']['mode']==error_mode
        click(researcher,'#normal-panel [data-control=freeze]');researcher.wait('state.vision_review')
        click(researcher,'#normal-panel [data-control=detect_foods]');researcher.wait("state.mask_initialization.detection.state==='REVIEW'")
        assert researcher.evaluate("document.querySelectorAll('[data-food-id]').length")==3
        if error_mode in {'correct','false_positive_once'}:
            click(researcher,'#normal-panel [data-control=review_all]')
            assert not session.ground_truth_setup.data['contaminated_trial']
            if error_mode=='correct':
                assert researcher.evaluate("!document.getElementById('ground-truth-trial').disabled")
                if contaminated:
                    researcher.evaluate("(()=>{let e=document.getElementById('ground-truth-trial');e.value='contaminated';e.dispatchEvent(new Event('change'))})()")
                    researcher.wait('state.ground_truth.contaminated')
                    researcher.evaluate("(()=>{let e=document.getElementById('ground-truth-subregion');e.value=e.options[1].value;e.dispatchEvent(new Event('change'))})()")
                    researcher.wait('state.ground_truth.contaminated_regions.length===1')
                    assert session.ground_truth_setup.data['contaminated_regions'][0]['component_id']=='component_01'
            else:
                assert researcher.evaluate("!document.getElementById('ground-truth-trial') && !document.getElementById('ground-truth-food')")
            click(researcher,'#confirm-ground-truth')
        click(researcher,'#normal-panel [data-control=accept_masks]');researcher.wait('state.ready')
        source.push(image)
        assert researcher.evaluate("document.querySelectorAll('[data-participant-condition]').length")==2
        url_a=researcher.evaluate("participantURL('A')");url_b=researcher.evaluate("participantURL('B')")
        assert url_a!=url_b and url_a.endswith(host.view_tokens['A']) and url_b.endswith(host.view_tokens['B'])
        researcher.evaluate("window.copied=[];Object.defineProperty(navigator,'clipboard',{value:{writeText:async value=>copied.push(value)},configurable:true})")
        click(researcher,'#copy-participant-A',False);researcher.wait('copied.length===1')
        click(researcher,'#copy-participant-B',False);researcher.wait('copied.length===2')
        assert researcher.evaluate('copied')==[url_a,url_b]
        click(researcher,'#open-participant-A',False);click(researcher,'#open-participant-B',False)
        view_a=ChromePage(chrome,url_a);view_b=ChromePage(chrome,url_b)
        view_a.wait("state.phase==='PREPARING'");view_b.wait("state.phase==='PREPARING'")
        if error_mode=='false_positive_once':snapshot(researcher,'02_both_participant_links.png')
        click(researcher,'#normal-panel [data-control=begin]');view_a.wait("state.phase==='SAMPLING'");view_b.wait("state.phase==='SAMPLING'")
        assert view_a.evaluate("!document.getElementById('meal') && !state.spatial_context")
        view_b.wait("document.getElementById('meal')?.naturalWidth>0")
        assert view_b.evaluate('state.spatial_context')
        for page in (view_a,view_b):assert not page.evaluate("JSON.stringify(state).includes('food_truth') || JSON.stringify(state).includes('sensor_plan')")
        if error_mode=='false_positive_once':snapshot(view_a,'03_participant_A.png');snapshot(view_b,'04_participant_B.png')
        # FP is global across foods. FN waits through a clean reading, then
        # fails on the first contaminated reading only. Both views share results.
        readings=([(0,'POSITIVE'),(1,'NEGATIVE'),(0,'NEGATIVE')] if error_mode=='false_positive_once' else
                  [(1,'NEGATIVE'),(0,'NEGATIVE'),(0,'POSITIVE')] if error_mode=='false_negative_once' else
                  [(1,'NEGATIVE'),(0,'POSITIVE' if contaminated else 'NEGATIVE'),(0,'POSITIVE' if contaminated else 'NEGATIVE')])
        history=[]
        for number,(food_index,expected) in enumerate(readings,1):
            click(view_a,'#sample-control',False);view_b.wait("state.sample_control==='finish'")
            source.push(image)
            click(view_b,'#sample-control',False);researcher.wait("state.sampling_state==='AWAITING_REVIEW'")
            assert runtime.sampler.sensor.measurement_count==number-1
            assert researcher.evaluate("document.querySelector('#normal-panel [data-control=confirm]').disabled")
            identifier=foods[food_index].component_id;label=foods[food_index].label
            researcher.evaluate(f"chooseSampleComponent({json.dumps(identifier)})");researcher.wait('manual')
            ys,xs=np.nonzero(foods[food_index].mask);x=int(xs.mean());y=int(ys.mean())
            point=researcher.evaluate(f"(()=>{{let b=document.getElementById('research-meal');b.scrollIntoView({{block:'center'}});let r=b.getBoundingClientRect(),w=Number(b.dataset.viewWidth),h=Number(b.dataset.viewHeight),s=Math.min(r.width/w,r.height/h);return {{x:r.x+(r.width-w*s)/2+{x+.5}*s,y:r.y+(r.height-h*s)/2+{y+.5}*s}}}})()")
            researcher.call('Input.dispatchMouseEvent',dict(type='mousePressed',button='left',clickCount=1,**point));researcher.call('Input.dispatchMouseEvent',dict(type='mouseReleased',button='left',clickCount=1,**point));researcher.wait(f"state.sample_review.component.label==={json.dumps(label)}")
            click(researcher,'#normal-panel [data-control=confirm]');view_a.wait(f'state.history.length==={number}');view_b.wait(f'state.history.length==={number}')
            history.append(dict(sample_id=number,result=expected))
            assert view_a.evaluate('state.history')==view_b.evaluate('state.history')==history
            evaluation=runtime.sampler.samples[-1].comparison_metadata['simulated_sensor']
            assert evaluation['measurement_number']==number and evaluation['error_mode']==error_mode
            assert evaluation['error_applied']==(error_mode!='correct' and number==(1 if error_mode=='false_positive_once' else 2))
        assert not researcher.evaluate('browserErrors')
    finally:
        for page in (view_b,view_a,researcher):
            if page:page.close()
        server.shutdown();server.server_close();thread.join(3.);host.stop.set();host.worker.join(5.)
