"""Two study cases: one global FP on a clean meal, or one first-contact FN."""
from copy import deepcopy

import pytest

from src.experiment import StudySession,load_study
from src.researcher_setup import meal_configuration
from src.sensor_simulation import FoodRegionSensorSimulator
from tests.test_local_ground_truth import sensor as local_sensor
from tests.test_sample_assignment import meal_session,capture


def make_sensor(mode,truth_by_food):
    return FoodRegionSensorSimulator({label:dict(allergen_present=present) for label,present in truth_by_food.items()},
                                     'unspecified',plan=dict(mode=mode))


@pytest.mark.parametrize('contaminated',[False,True])
def test_normal_mode_keeps_every_reading_correct(contaminated):
    sensor=make_sensor('correct',dict(rice=contaminated,tofu=False))
    rng=sensor.rng.getstate()
    for label in ['tofu','rice','rice','tofu','rice']:
        assert sensor.result(label)==('POSITIVE' if label=='rice' and contaminated else 'NEGATIVE')
        assert not sensor.last_evaluation['error_applied']
    assert sensor.rng.getstate()==rng


def test_false_positive_is_once_globally_not_once_per_food():
    sensor=make_sensor('false_positive_once',dict(rice=False,tofu=False,salad=False))
    rng=sensor.rng.getstate()
    assert [sensor.result(food) for food in ['rice','tofu','salad','rice']]==['POSITIVE','NEGATIVE','NEGATIVE','NEGATIVE']
    assert sensor.measurement_count==4 and sensor.rng.getstate()==rng


def test_false_negative_waits_for_contamination_and_is_once_per_trial():
    sensor=make_sensor('false_negative_once',dict(rice=True,tofu=True,salad=False))
    assert [sensor.result(food) for food in ['salad','salad','rice','tofu','rice']]==[
        'NEGATIVE','NEGATIVE','NEGATIVE','POSITIVE','POSITIVE']
    assert sensor.last_evaluation['matching_reading_number']==3


def test_clean_area_of_contaminated_food_and_unresolved_samples_do_not_consume_fn():
    sensor=local_sensor(dict(mode='false_negative_once'))
    assert sensor.result('Tofu',component_id='component_03',position=[55,170])=='NEGATIVE'
    assert sensor.result('Tofu',component_id='component_03')=='INVALID'
    assert sensor.result('Tofu',component_id='component_03',position=[100,170])=='NEGATIVE'
    assert sensor.last_evaluation['sensor_classification']=='false_negative'
    assert sensor.result('Tofu',component_id='component_03',position=[100,170])=='POSITIVE'


def test_unassigned_result_does_not_consume_the_first_resolved_fp():
    sensor=make_sensor('false_positive_once',dict(rice=False,tofu=False))
    assert sensor.result('UNKNOWN')=='INVALID'
    assert sensor.result('tofu')=='POSITIVE'
    assert sensor.result('rice')=='NEGATIVE'


@pytest.mark.parametrize('mode,values',[('false_positive_once',dict(rice=True)),('false_negative_once',dict(rice=False))])
def test_whole_food_cases_reject_incompatible_truth(mode,values):
    with pytest.raises(ValueError):make_sensor(mode,values)


def test_local_fp_cannot_be_configured_with_contamination():
    with pytest.raises(ValueError,match='clean meal'):local_sensor(dict(mode='false_positive_once'))


def case_config(tmp_path,mode):
    config=load_study('configs/study_live_meal.yaml');config['output_dir']=str(tmp_path)
    labels=config['scenarios']['meal_01']['components']
    data=dict(ground_truth_mode='subregion_2d',food_truth={label:dict(allergen_present=True) for label in labels},sensor_plan=dict(mode=mode))
    original=deepcopy(config)
    custom=meal_configuration(config,'meal_01',data,'dry-run')
    assert config==original
    return custom


def test_fp_setup_clears_truth_and_blocks_attempts_to_mark_contamination(tmp_path):
    config=case_config(tmp_path,'false_positive_once');scenario=config['scenarios']['meal_01']
    assert not any(rule['allergen_present'] for rule in scenario['food_truth'].values())
    assert scenario['ground_truth_decision']=='EAT' and not scenario['ground_truth']['contaminated_trial']
    session=StudySession(config,'fp',order=[dict(condition='A',scenario_id='meal_01')])
    try:
        session.prepare_trial();before=deepcopy(session.ground_truth_setup.data)
        for command,data in [('trial',dict(contaminated=True)),('select_point',dict(component_id='component_01',x=70,y=60)),('draw',dict(component_id='component_01'))]:
            with pytest.raises(ValueError,match='clean meal'):session.update_ground_truth(command,data)
            assert session.ground_truth_setup.data==before
        session.update_ground_truth('confirm',{})
        session.begin()
        assert session.trial.scenario['ground_truth_decision']=='EAT'
    finally:session.close()


def test_fn_setup_requires_a_marked_region_before_confirmation(tmp_path):
    config=case_config(tmp_path,'false_negative_once')
    assert config['scenarios']['meal_01']['ground_truth']['contaminated_trial']
    session=StudySession(config,'fn',order=[dict(condition='B',scenario_id='meal_01')])
    try:
        session.prepare_trial()
        with pytest.raises(ValueError,match='contaminated food'):session.update_ground_truth('confirm',{})
        with pytest.raises(ValueError,match='contaminated food'):session.update_ground_truth('trial',dict(contaminated=False))
        assert not session.ground_truth_setup.data['confirmed']
        session.update_ground_truth('select_point',dict(component_id='component_01',x=70,y=60))
        session.update_ground_truth('confirm',{})
        session.begin()
        assert session.trial.scenario['ground_truth_decision']=='DO_NOT_EAT'
    finally:session.close()


@pytest.mark.parametrize('mode,values',[('false_positive_once',dict(rice=False,tofu=False)),('false_negative_once',dict(rice=True,tofu=True))])
def test_correction_replays_saved_first_reading_without_redraw_or_reset(mode,values):
    sensor=make_sensor(mode,values);sensor.result('rice');first=deepcopy(sensor.last_evaluation)
    sensor.result('tofu');state=(sensor.measurement_count,dict(sensor.cursors),sensor.rng.getstate(),deepcopy(sensor.last_evaluation))
    replay=sensor.replay('tofu',first)
    assert replay['measurement_number']==1 and replay['matching_reading_number']==1 and replay['error_applied']
    sensor.remember_evaluation(replay)
    assert state==(sensor.measurement_count,dict(sensor.cursors),sensor.rng.getstate(),sensor.last_evaluation)
    sensor.result('rice');assert not sensor.last_evaluation['error_applied']


def test_cancelled_and_pending_samples_do_not_consume_fn(tmp_path):
    session=meal_session(tmp_path,dict(mode='false_negative_once'))
    try:
        session.sample_start();session.sample_cancel()
        capture(session)
        assert session.runtime.sampler.sensor.measurement_count==0
        assert session.sample_review().sensor_result=='NEGATIVE'
        capture(session)
        assert session.sample_review().sensor_result=='POSITIVE'
    finally:session.close()
