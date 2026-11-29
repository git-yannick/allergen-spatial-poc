"""Simulated results only. This module never receives an image or a change score."""
from collections import defaultdict
import math
import random

RESULTS = ("NEGATIVE", "POSITIVE", "INVALID")


class ConfigurableSensorSimulator:
    def __init__(self, config):
        self.mode = config.get("mode", "random")
        if self.mode not in {"random", "predefined"}:
            raise ValueError("sensor.mode must be random or predefined")
        self.rng = random.Random(config.get("seed", 7))
        self.probabilities = config.get("probabilities", {"NEGATIVE": .7, "POSITIVE": .25, "INVALID": .05})
        if set(self.probabilities) != set(RESULTS):
            raise ValueError(f"Sensor probabilities must specify exactly {RESULTS}")
        if any(not math.isfinite(p) or p < 0 for p in self.probabilities.values()) or not math.isclose(sum(self.probabilities.values()), 1, abs_tol=1e-6):
            raise ValueError("Sensor probabilities must be finite, nonnegative, and sum to 1")
        self.sequences = {label.strip().casefold(): values for label, values in config.get("sequences", {}).items()}
        for sequence in self.sequences.values():
            if not isinstance(sequence, list) or any(value not in RESULTS for value in sequence):
                raise ValueError(f"Sensor sequences must be lists containing only {RESULTS}")
        self.exhausted_result = config.get("exhausted_result", "INVALID")
        if self.exhausted_result not in RESULTS:
            raise ValueError("Invalid exhausted_result")
        self.cursors = defaultdict(int)

    def result(self, component_label):
        if self.mode == "random":
            return self.rng.choices(RESULTS, weights=[self.probabilities[r] for r in RESULTS], k=1)[0]
        label = component_label.strip().casefold()
        key = label if label in self.sequences else "*"
        sequence = self.sequences.get(key, [])
        index = self.cursors[key]
        self.cursors[key] += 1
        return sequence[index] if index < len(sequence) else self.exhausted_result


def validate_sensor_plan(plan):
    if not isinstance(plan,dict):raise ValueError('Choose a sensor simulation mode')
    mode=plan.get('mode','correct')
    if mode not in {'correct','scheduled','probabilistic'}:raise ValueError('Choose correct, planned errors or error probabilities')
    numbers=plan.get('error_measurements',[])
    if not isinstance(numbers,list) or any(type(number) is not int or number<1 for number in numbers):
        raise ValueError('Planned error measurements must be positive whole numbers, starting at 1')
    if mode=='scheduled' and not numbers:raise ValueError('Enter at least one measurement number for a planned error')
    rates={}
    for key in ('false_negative_rate','false_positive_rate'):
        value=plan.get(key,0.)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<=1:
            raise ValueError('Sensor error probabilities must be between 0 and 100 percent')
        rates[key]=float(value)
    return dict(mode=mode,error_measurements=sorted(set(numbers)),**rates)


class FoodRegionSensorSimulator:
    """Study-only results from researcher truth and a reproducible error plan."""
    mode = 'per_food'

    def __init__(self, truth, target_allergen, seed=7, plan=None, ground_truth=None):
        self.truth={label.strip().casefold():dict(rule) for label,rule in truth.items()}
        if any(type(rule.get('allergen_present')) is not bool for rule in self.truth.values()):
            raise ValueError('Every food region needs an explicit simulated allergen status')
        self.target_allergen=target_allergen;self.cursors=defaultdict(int)
        self.seed=seed;self.rng=random.Random(seed);self.last_evaluation=None;self.measurement_count=0
        self.plan=validate_sensor_plan(plan or {'mode':'correct'})
        self.local_ground_truth=None
        if ground_truth is not None:self.configure_local_ground_truth(ground_truth)

    def configure_local_ground_truth(self, data):
        from .local_ground_truth import validate_truth
        self.local_ground_truth=validate_truth(data, list(self.truth))

    def _evaluate(self, component_label, number, draw, plan, *, component_id=None, position=None, position_reliable=True, ground_truth_context=None, subregion_id=None):
        rule=self.truth.get(component_label.strip().casefold());probability=None;error=False
        local={}
        if self.local_ground_truth is not None:
            if self.local_ground_truth['mode']=='subregion_2d':
                from .subregion_ground_truth import moving_truth_at
                local=moving_truth_at(self.local_ground_truth,ground_truth_context,component_label,component_id,position,position_reliable,subregion_id)
            else:
                from .local_ground_truth import local_truth_at
                local=local_truth_at(self.local_ground_truth,component_label,component_id,position,position_reliable)
            if rule is None:local.update(allergen_present=None,ground_truth_status='UNRESOLVED',ground_truth_reason='Sample food is unresolved')
            present=local['allergen_present']
        else:present=rule['allergen_present'] if rule else None
        if present is None:
            value='INVALID';classification='unresolved_location' if local else 'unassigned'
        else:
            if plan['mode']=='scheduled':error=number in plan['error_measurements']
            elif plan['mode']=='probabilistic':
                probability=plan['false_negative_rate' if present else 'false_positive_rate']
                if draw is None:raise ValueError('Original probability draw is unavailable for this sample')
                error=draw<probability
            positive=not present if error else present
            value='POSITIVE' if positive else 'NEGATIVE'
            classification=('true_positive' if positive else 'false_negative') if present else ('false_positive' if positive else 'true_negative')
        return dict(target_allergen=self.target_allergen,component_label=component_label,
            allergen_present=present,expected_sensor_result='POSITIVE' if present else 'NEGATIVE' if present is not None else None,
            sensor_result=value,sensor_classification=classification,measurement_number=number,
            error_mode=plan['mode'],error_applied=error,error_probability=probability,probability_draw=draw,seed=self.seed,
            sensor_plan={**plan,'error_measurements':list(plan['error_measurements'])},
            is_simulated=True,source='researcher_meal_setup',**{k:v for k,v in local.items() if k!='allergen_present'})

    def result(self, component_label, *, component_id=None, position=None, position_reliable=True, ground_truth_context=None, subregion_id=None):
        key=component_label.strip().casefold();self.measurement_count+=1
        self.cursors['*']=self.measurement_count
        if key!='*':self.cursors[key]+=1
        # Reserve one draw even for an unresolved association, so a later
        # correction can replay this exact measurement without advancing RNG.
        draw=self.rng.random() if self.plan['mode']=='probabilistic' else None
        self.last_evaluation=self._evaluate(component_label,self.measurement_count,draw,self.plan,
            component_id=component_id,position=position,position_reliable=position_reliable,
            ground_truth_context=ground_truth_context,subregion_id=subregion_id)
        return self.last_evaluation['sensor_result']

    def result_for_sample(self, event):
        position=[event.x,event.y] if event.x is not None and event.y is not None else None
        status=event.comparison_metadata.get('location_status')
        reliable=bool(position is not None and (event.researcher_corrected or status not in {'UNCERTAIN','UNAVAILABLE'}))
        return self.result(event.food_component_label,component_id=event.food_component_id,
            position=position,position_reliable=reliable,
            ground_truth_context=event.comparison_metadata.get('ground_truth_snapshot'),
            subregion_id=event.comparison_metadata.get('subregion_override'))

    def replay(self, component_label, evaluation, *, component_id=None, position=None, position_reliable=True, ground_truth_context=None, subregion_id=None):
        plan=validate_sensor_plan(evaluation.get('sensor_plan',self.plan))
        return self._evaluate(component_label,evaluation['measurement_number'],evaluation.get('probability_draw'),plan,
            component_id=component_id,position=position,position_reliable=position_reliable,
            ground_truth_context=ground_truth_context,subregion_id=subregion_id)
