"""First FP/FN per semantic food, with captured counts for later corrections."""
from copy import deepcopy
import json

import pytest

from src.sensor_simulation import FoodRegionSensorSimulator,validate_sensor_plan
from tests.test_local_ground_truth import Located,sensor as local_sensor
from tests.test_sample_assignment import capture,meal_session


def first_plan(fn=True,fp=False):
    return dict(mode='first_per_food',first_false_negative=fn,first_false_positive=fp)


@pytest.mark.parametrize('present,fn,fp,expected',[
    (True,True,False,['NEGATIVE','POSITIVE','POSITIVE']),
    (False,False,True,['POSITIVE','NEGATIVE','NEGATIVE']),
    (True,False,True,['POSITIVE','POSITIVE','POSITIVE']),
    (False,True,False,['NEGATIVE','NEGATIVE','NEGATIVE']),
])
def test_first_matching_reading_only_then_correct(present,fn,fp,expected):
    sensor=FoodRegionSensorSimulator({'rice':dict(allergen_present=present)},'unspecified',plan=first_plan(fn,fp))
    rng=sensor.rng.getstate()
    assert [sensor.result('rice') for _ in expected]==expected
    assert sensor.last_evaluation['matching_reading_number']==3
    assert sensor.last_evaluation['food_measurement_number']==3
    assert sensor.measurement_count==3 and sensor.rng.getstate()==rng


def test_other_foods_do_not_consume_first_rice_reading_and_labels_are_normalized():
    truth={label:dict(allergen_present=present) for label,present in [('rice',True),('tofu',True),('salad',False)]}
    sensor=FoodRegionSensorSimulator(truth,'unspecified',plan=first_plan())
    assert sensor.result('salad')=='NEGATIVE'
    assert sensor.result('tofu')=='NEGATIVE'
    assert sensor.result(' RICE ')=='NEGATIVE'
    assert sensor.last_evaluation['measurement_number']==3
    assert sensor.last_evaluation['matching_reading_number']==sensor.last_evaluation['food_measurement_number']==1
    assert sensor.result('rice')=='POSITIVE'
    assert sensor.result('tofu')=='POSITIVE'


def test_clean_area_and_unresolved_location_do_not_consume_first_contaminated_reading():
    sensor=local_sensor(first_plan())
    assert sensor.result('Tofu',component_id='component_03',position=[55,170])=='NEGATIVE'
    assert sensor.result('Tofu',component_id='component_03')=='INVALID'
    assert sensor.result('Tofu',component_id='component_03',position=[100,170])=='NEGATIVE'
    assert sensor.last_evaluation['sensor_classification']=='false_negative'
    assert sensor.last_evaluation['matching_reading_number']==1
    assert sensor.last_evaluation['food_measurement_number']==3
    assert sensor.result('Tofu',component_id='component_03',position=[100,170])=='POSITIVE'


def test_both_types_have_separate_first_readings_within_one_food():
    sensor=local_sensor(first_plan(True,True))
    readings=[([55,170],'POSITIVE'),([55,170],'NEGATIVE'),([100,170],'NEGATIVE'),([100,170],'POSITIVE')]
    for point,result in readings:
        assert sensor.result('Tofu',component_id='component_03',position=point)==result


@pytest.mark.parametrize('plan',[
    first_plan(False,False),first_plan('yes',False),first_plan(True,1),
])
def test_invalid_first_reading_selections_are_rejected(plan):
    with pytest.raises(ValueError):validate_sensor_plan(plan)


def test_first_reading_mode_does_not_apply_probability_or_global_schedule():
    plan=dict(first_plan(),error_measurements=[2],false_negative_rate=1.,false_positive_rate=1.)
    sensor=FoodRegionSensorSimulator({'rice':dict(allergen_present=True)},'unspecified',plan=plan)
    assert [sensor.result('rice') for _ in range(2)]==['NEGATIVE','POSITIVE']
    assert sensor.last_evaluation['probability_draw'] is None


def test_replay_uses_original_counts_even_after_later_readings_without_mutating_sensor():
    sensor=FoodRegionSensorSimulator({'rice':dict(allergen_present=True),'salad':dict(allergen_present=False)},'unspecified',plan=first_plan(True,True))
    assert sensor.result('rice')=='NEGATIVE';original=deepcopy(sensor.last_evaluation)
    assert sensor.result('salad')=='POSITIVE'
    assert sensor.result('rice')=='POSITIVE'
    state=(sensor.measurement_count,dict(sensor.cursors),sensor.rng.getstate(),deepcopy(sensor.last_evaluation))
    for _ in range(2):
        replay=sensor.replay('salad',original)
        assert replay['sensor_result']=='POSITIVE' and replay['matching_reading_number']==1
        assert replay['measurement_number']==1 and replay['probability_draw'] is None
    assert state==(sensor.measurement_count,dict(sensor.cursors),sensor.rng.getstate(),sensor.last_evaluation)


def test_missing_original_count_snapshot_cannot_replay_using_current_counts():
    sensor=FoodRegionSensorSimulator({'rice':dict(allergen_present=True)},'unspecified',plan=first_plan())
    sensor.result('rice');evaluation=deepcopy(sensor.last_evaluation);evaluation.pop('prior_food_readings')
    with pytest.raises(ValueError,match='Original per-food'):sensor.replay('rice',evaluation)


def test_cancelled_samples_and_draft_changes_do_not_consume_first_reading_and_json_keeps_counts(tmp_path):
    session=meal_session(tmp_path,first_plan())
    try:
        session.sample_start();session.sample_cancel()
        review=capture(session);review.choose_food('component_01');review.choose_food('component_03')
        review.change_location();review.click(100,170)
        sensor=session.runtime.sampler.sensor
        assert sensor.measurement_count==0
        event=session.sample_review()
        assert event.sensor_result=='NEGATIVE'
        assert event.comparison_metadata['simulated_sensor']['measurement_number']==1
        capture(session);second=session.sample_review()
        assert second.sensor_result=='POSITIVE'
        saved=json.loads((session.logger.path/'trial.json').read_text())
        assert saved['samples'][-1]['comparison_metadata']['simulated_sensor']['matching_reading_number']==2
        assert saved['experiment']['scenario']['sensor_plan']['mode']=='first_per_food'
    finally:session.close()


def test_completed_food_override_updates_future_attribution_without_rewriting_other_results(tmp_path):
    session=meal_session(tmp_path,first_plan(True,True))
    try:
        capture(session,Located('component_01',[70,60]));first=session.sample_review()
        assert first.sensor_result=='POSITIVE'  # Clean Rice: first FP.
        capture(session);second=session.sample_review()
        assert second.sensor_result=='NEGATIVE'  # Contaminated Potato: first FN.
        second_before=deepcopy(second.to_dict());sensor=session.runtime.sampler.sensor
        state=(sensor.measurement_count,dict(sensor.cursors),sensor.rng.getstate(),deepcopy(sensor.last_evaluation))
        session.open_sample_correction(first.sample_id)
        session.correct_completed_sample(first.sample_id,100,170,'component_03')
        assert first.sensor_result=='NEGATIVE' and first.comparison_metadata['simulated_sensor']['measurement_number']==1
        assert first.comparison_metadata['simulated_sensor']['matching_reading_number']==1
        assert second.to_dict()==second_before
        assert state==(sensor.measurement_count,dict(sensor.cursors),sensor.rng.getstate(),sensor.last_evaluation)
        session.close_sample_correction()
        capture(session,Located('component_01',[70,60]));third=session.sample_review()
        assert third.sensor_result=='POSITIVE'  # The corrected-away Rice reading did not consume its first FP.
        assert third.comparison_metadata['simulated_sensor']['matching_reading_number']==1
        capture(session);fourth=session.sample_review()
        assert fourth.sensor_result=='POSITIVE' and fourth.comparison_metadata['simulated_sensor']['matching_reading_number']==3
    finally:session.close()
