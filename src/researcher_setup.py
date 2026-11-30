"""Per-session meal definitions; source templates and study assignment stay intact."""
from copy import deepcopy


def meal_configuration(config, scenario_id, data, mode):
    if scenario_id not in config['scenarios']:raise ValueError('Choose a configured study template')
    result=deepcopy(config)
    review=data.get('sample_review_mode',result.get('sample_review_mode','assisted' if mode=='webcam' else 'manual'))
    if review not in {'assisted','guided','automatic','manual'}:raise ValueError('Choose automatic acceptance with review or a legacy completion mode')
    result['sample_review_mode']=review
    surface = data.get('surface_changes_enabled', result.get('surface_changes_enabled', False))
    if type(surface) is not bool: raise ValueError('Surface visualization must be true or false')
    result['surface_changes_enabled'] = surface
    truth_mode=data.get('ground_truth_mode')
    if truth_mode is not None:
        if truth_mode not in {'local_2d','subregion_2d','per_food'}:raise ValueError('Choose attached food regions, fixed areas or whole-food ground truth')
        if truth_mode in {'local_2d','subregion_2d'}:
            from .local_ground_truth import empty_truth
            result['scenarios'][scenario_id]['ground_truth']=empty_truth(truth_mode)
        else:result['scenarios'][scenario_id].pop('ground_truth',None)
    if not {'components','meal_name','food_truth','target_allergen','sensor_plan','sensor_seed'} & data.keys():return result
    scenario=result['scenarios'][scenario_id]
    labels=data.get('components',scenario['components'])
    if not isinstance(labels,list) or not labels or any(not isinstance(label,str) for label in labels):
        raise ValueError('Add at least one food region and enter a label for every region')
    labels=[' '.join(label.split()) for label in labels]
    if any(not label or any(ord(char)<32 for char in label) for label in labels):
        raise ValueError('Every food region needs a nonempty label')
    if len({label.casefold() for label in labels})!=len(labels):
        raise ValueError('Use a unique label for each food region')
    if mode!='webcam' and labels!=scenario['components']:
        raise ValueError('Custom food regions require live camera mode; recorded/practice inputs retain their configured labels')
    name=data.get('meal_name',scenario.get('name','Custom meal'))
    if not isinstance(name,str):raise ValueError('Enter a meal name')
    scenario['name']=name.strip() or 'Custom meal'
    scenario['components']=labels
    scenario['researcher_meal_setup']=dict(template=scenario_id,components=list(labels),region_count=len(labels))
    # No named allergen is assigned by the researcher form. Keep the legacy
    # schema field explicit rather than silently inheriting a template's peanut.
    target=data.get('target_allergen','unspecified')
    if not isinstance(target,str) or not target.strip():raise ValueError('Enter the target allergen for this experiment')
    scenario['target_allergen']=target.strip()
    if 'food_truth' in data:
        supplied=data['food_truth']
        if not isinstance(supplied,dict):raise ValueError('Define the simulated allergen and sensor behavior for every food region')
        rules={' '.join(key.split()):value for key,value in supplied.items() if isinstance(key,str)}
        if len(rules)!=len(supplied) or set(rules)!=set(labels):raise ValueError('Allergen settings must match the food-region labels exactly')
        truth={}
        for label in labels:
            rule=rules[label]
            if not isinstance(rule,dict) or type(rule.get('allergen_present')) is not bool:raise ValueError('Choose whether the allergen is present in each food region')
            truth[label]=dict(allergen_present=rule['allergen_present'])
        scenario['food_truth']=truth
        scenario['ground_truth_decision']='DO_NOT_EAT' if any(rule['allergen_present'] for rule in truth.values()) else 'EAT'
    if 'sensor_plan' in data:
        if 'food_truth' not in scenario:raise ValueError('Define simulated contamination before choosing a sensor error plan')
        from .sensor_simulation import validate_sensor_plan
        scenario['sensor_plan']=validate_sensor_plan(data['sensor_plan'])
        error_case=scenario['sensor_plan']['mode']
        if error_case=='false_positive_once':
            scenario['food_truth']={label:dict(allergen_present=False) for label in labels}
            scenario['ground_truth_decision']='EAT'
            if scenario.get('ground_truth'):
                from .local_ground_truth import empty_truth
                scenario['ground_truth']=empty_truth(scenario['ground_truth']['mode'])
        elif error_case=='false_negative_once':
            if scenario.get('ground_truth'):
                scenario['ground_truth']['contaminated_trial']=True
                scenario['ground_truth']['confirmed']=False
            elif not any(rule['allergen_present'] for rule in scenario['food_truth'].values()):
                raise ValueError('Choose a contaminated food for the False Negative case')
    seed=data.get('sensor_seed',scenario.get('seed',7))
    if type(seed) is not int:raise ValueError('The simulation seed must be a whole number')
    scenario['seed']=seed
    if mode=='webcam':scenario.pop('initial_masks',None)
    return result
