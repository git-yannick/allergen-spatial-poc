"""A known point is insufficient when the original marked identity is lost."""
from copy import deepcopy
import json
import random

import cv2
import numpy as np
import pytest

from src.experiment_presentation import participant_state
from src.experiment_server import StudyHost
from src.models import Frame
from src.researcher_controls import control_state
from src.sample_reference import reference_choices,reference_image
from tests.test_local_ground_truth import Located
from tests.test_sample_assignment import meal_session,capture


def lost_piece_session(tmp_path,plan=None):
    session=meal_session(tmp_path,plan,review_mode='assisted')
    runtime=session.runtime;setup=session.ground_truth_setup
    original=deepcopy(setup.data);reference=setup.capture(runtime.frame,runtime.components)
    foods=[c.copy() for c in runtime.components];foods[2].mask[:]=False
    setup.observe(Frame(runtime.image.copy(),1,.1),foods)
    # Reproduce a later generated tracking identity, without changing semantic food.
    setup.registry.next_ids['component_03']=8;setup.registry.piece_names.counts['component_03']=7
    foods[2].mask[150:196,130:161]=True
    image=runtime.image.copy();image[150:196,40:121]=30;image[foods[2].mask]=(160,185,215)
    runtime.components=foods;runtime.image=image;runtime.frame=Frame(image.copy(),2,.2)
    setup.observe(runtime.frame,foods)
    review=capture(session,Located('component_03',[145,170]))
    assert review is not None
    review.change_location();review.click(145,170)
    return session,review,original,reference


def test_point_with_lost_truth_identity_cannot_enable_looks_correct(tmp_path):
    session,review,original,reference=lost_piece_session(tmp_path)
    try:
        state=review.state()
        assert state['location_ready'] and not state['can_confirm'] and state['needs_identity_review']
        assert state['reference_available'] and len(state['reference_choices'])==2
        assert state['display_name'] is None  # Current ID 8 is not asserted as a physical piece.
        assert {r['label'] for r in state['reference_choices']}=={'Potato area A','Potato area B'}
        assert all('marked' not in r for r in state['reference_choices'])
        assert not control_state(session)['controls']['confirm']['enabled']
        with pytest.raises(ValueError,match='needs review'):session.sample_review()
        assert session.runtime.sampler.sensor.measurement_count==0
        assert session.ground_truth_setup.data==original
        assert np.array_equal(cv2.imread(str(session.logger.path/reference['reference_image_reference'])),
                              cv2.imread(str(session.logger.path/'ground_truth_reference.png')))
    finally:session.close()


def test_reference_labels_and_pixels_do_not_reveal_contamination_or_local_polygon(tmp_path):
    session,review,_,_=lost_piece_session(tmp_path)
    try:
        context=deepcopy(review.context);image=review.reference_image()
        context['bindings']=[]
        source=cv2.imread(str(session.logger.path/context['reference_image_reference']))
        assert np.array_equal(image,reference_image(source,context,'component_03'))
        assert reference_choices(context,'component_03')==review.state()['reference_choices']
        context['bindings']=[dict(subregion_id='component_03_region_001',local_polygon=[[0,0],[.5,0],[.5,1]])]
        assert np.array_equal(image,reference_image(source,context,'component_03'))
        assert reference_choices(context,'component_03')==review.state()['reference_choices']
    finally:session.close()


@pytest.mark.parametrize('marked',[False,True])
def test_explicit_reference_match_resolves_pruned_original_identity_only_for_sample(tmp_path,marked):
    session,review,original,reference=lost_piece_session(tmp_path)
    try:
        identifier=f'component_03_region_{2 if marked else 1:03d}'
        if not marked:assert identifier not in {r['subregion_id'] for r in review.context['subregions']}
        original_snapshot=deepcopy(review.context)
        review.choose_reference(identifier)
        assert review.state()['can_confirm'] and session.runtime.sampler.sensor.measurement_count==0
        event=session.sample_review();record=event.to_dict()
        assert event.sensor_result==('POSITIVE' if marked else 'NEGATIVE')
        assert record['final_subregion_id']==identifier and record['identity_resolution']=='reference_match'
        assert record['researcher_intervention'] and record['review_required']
        assert record['ground_truth_tracking_status']=='RESEARCHER_CONFIRMED'
        assert session.ground_truth_setup.data==original and session.ground_truth_setup.state()['tracking_status']=='UNCERTAIN'
        assert event.comparison_metadata['ground_truth_snapshot']==original_snapshot
        sensor=session.runtime.sampler.sensor
        assert sensor.measurement_count==1 and sensor.last_evaluation['probability_draw']==random.Random(7).random()
        for view in ('A','B'):
            state=participant_state(session,view);state.pop('wording')
            assert not any(word in json.dumps(state) for word in ['reference','subregion','ground_truth','identity'])
    finally:session.close()


def test_reference_choice_is_reversible_and_cannot_select_a_new_tracking_id(tmp_path):
    session,review,_,_=lost_piece_session(tmp_path)
    try:
        with pytest.raises(ValueError):review.choose_reference('component_03_region_008')
        review.choose_reference('component_03_region_002');assert review.state()['can_confirm']
        review.choose_reference(None);assert not review.state()['can_confirm']
        assert session.runtime.sampler.sensor.measurement_count==0
        review.choose_reference('component_03_region_001');assert review.state()['can_confirm']
    finally:session.close()


def test_reference_confirmation_keeps_planned_false_negative(tmp_path):
    session,review,_,_=lost_piece_session(tmp_path,dict(mode='scheduled',error_measurements=[1]))
    try:
        review.choose_reference('component_03_region_002');event=session.sample_review()
        assert event.sensor_result=='NEGATIVE'
        evaluation=event.comparison_metadata['simulated_sensor']
        assert evaluation['expected_sensor_result']=='POSITIVE' and evaluation['sensor_classification']=='false_negative'
        assert evaluation['measurement_number']==1
    finally:session.close()


def test_reference_match_without_current_area_stays_unresolved_not_negative(tmp_path):
    session,review,_,_=lost_piece_session(tmp_path)
    try:
        for region in review.context['subregions']:
            if region['component_id']=='component_03':region['visible']=False
        review.choose_reference('component_03_region_002')
        assert not review.state()['can_confirm']
        assert review.truth_state()['ground_truth_status']=='UNRESOLVED'
        with pytest.raises(ValueError):session.sample_review()
        assert session.runtime.sampler.sensor.measurement_count==0
    finally:session.close()


def test_new_reference_does_not_replace_captured_sample_reference(tmp_path):
    session,review,_,reference=lost_piece_session(tmp_path)
    try:
        setup=session.ground_truth_setup;setup.registry.confirm('component_03_region_008')
        setup.select('component_03','component_03_region_008',session.runtime.components)
        setup.confirm(session.runtime.frame,session.runtime.components)
        assert setup.capture(session.runtime.frame,session.runtime.components)['reference_regions']!=reference['reference_regions']
        assert review.context['reference_regions']==reference['reference_regions']
        review.choose_reference('component_03_region_002')
        assert session.sample_review().sensor_result=='POSITIVE'
    finally:session.close()


def test_browser_matches_reference_without_piece_counter_or_advanced_controls(tmp_path):
    import base64,os,threading
    from pathlib import Path
    from src.experiment_server import make_server
    from tools.validate_participant_ui import ChromePage
    if os.environ.get('RUN_RESEARCHER_BROWSER_TESTS')!='1':pytest.skip('Enable Chrome UI checks')
    chrome=Path('/Applications/Google Chrome.app/Contents/MacOS/Google Chrome')
    if not chrome.exists():pytest.skip('Chrome unavailable')
    session,review,_,_=lost_piece_session(tmp_path);host=StudyHost(session.record.config,session)
    server=make_server(host,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();host.worker.start()
    page=a=b=None;output=Path('results/sample_reference_validation/browser');output.mkdir(parents=True,exist_ok=True)
    try:
        base=f'http://127.0.0.1:{server.server_address[1]}'
        page=ChromePage(chrome,base+'/researcher#'+host.tokens['researcher'])
        a=ChromePage(chrome,base+'/participant#'+host.view_tokens['A']);b=ChromePage(chrome,base+'/participant#'+host.view_tokens['B'])
        page.wait("document.getElementById('assignment-original-areas')?.naturalWidth>0")
        assert page.evaluate("document.querySelector('#sample-assignment-card [data-control=confirm]').disabled")
        assert page.evaluate("!document.getElementById('advanced').open && !document.getElementById('sample-assignment-card').innerText.includes('piece 8')")
        assert page.evaluate("[...document.querySelectorAll('#sample-reference-area option')].map(o=>o.textContent)")==[
            'Choose an area from the reference image','Potato area A','Potato area B']
        assert page.evaluate("!document.getElementById('sample-reference-review').textContent.includes('marked') && !document.getElementById('assignment-original-areas').alt.includes('allergen')")
        for browser in (a,b):
            browser.wait("state.sample_control==='processing'")
            assert browser.evaluate("fetch('/researcher/assignment-reference.png',{headers:auth}).then(r=>r.status)")==403
            assert not browser.evaluate("JSON.stringify(state).includes('reference_regions') || JSON.stringify(state).includes('reference_choices')")
        page.evaluate('window.scrollTo(0,0)')
        (output/'needs_original_area.png').write_bytes(base64.b64decode(page.call('Page.captureScreenshot',dict(format='png',captureBeyondViewport=True))['data']))
        page.evaluate("(()=>{let e=document.getElementById('sample-reference-area');e.value='component_03_region_002';e.dispatchEvent(new Event('change'))})()")
        page.wait('state.sample_review.can_confirm');assert not host.error,host.error
        assert session.runtime.sampler.sensor.measurement_count==0
        assert page.evaluate("document.getElementById('error').textContent==='' && !document.getElementById('advanced').open")
        page.evaluate("researcherAction('confirm')")
        for browser in (a,b):browser.wait("state.history.length===1 && state.available")
        assert session.runtime.sampler.samples[0].sensor_result=='POSITIVE'
        assert session.runtime.sampler.sensor.measurement_count==1
    finally:
        for browser in (b,a,page):
            if browser:browser.close()
        server.shutdown();server.server_close();thread.join(3.);host.stop.set();host.worker.join(5.)
