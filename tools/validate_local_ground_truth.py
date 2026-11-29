"""Controlled two-piece tofu example; optional actual CUTIE disconnected-mask check."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np

from src.experiment import StudySession, export_study, load_study
from src.experiment_presentation import participant_image
from src.food_initialization import reviewed_overlay
from src.local_ground_truth import empty_truth, researcher_overlay
from src.researcher_sampling import record_override


def two_piece_fixture():
    from tools.demo_sampling import scene
    image,foods,_=scene()
    labels=['Rice','Water spinach','Tofu','Kimchi']
    for food,label in zip(foods,labels):food.label=label
    tofu=foods[2];tofu.mask[:]=False
    tofu.mask[150:196,40:71]=True;tofu.mask[150:196,90:121]=True
    image[150:196,40:121]=(55,45,30);image[tofu.mask]=(160,185,215)
    return image,foods


def cutie_check(image,foods,output):
    from src.live_cutie import LiveCutieTracker, load_live_config
    from src.models import Frame
    tracker=LiveCutieTracker(load_live_config(Path(__file__).resolve().parents[1]/'configs/live_camera.yaml'),None)
    try:
        tracker.initialize(Frame(image,0,0.),foods)
        results=tracker.update(Frame(image.copy(),1,1.))
        assert [(c.component_id,c.label) for c in results]==[(c.component_id,c.label) for c in foods]
        tofu=next(c for c in results if c.label=='Tofu')
        a=bool(tofu.mask[150:196,40:71].any());b=bool(tofu.mask[150:196,90:121].any())
        assert a and b,'CUTIE lost one of the two seeded tofu regions'
        assert all(c.area for c in results),'A semantic object has an empty mask'
        cv2.imwrite(str(output/'cutie_two_piece_tracking.png'),reviewed_overlay(Frame(image,1,1.),results))
        return dict(ran=True,device='mps',component_ids=[c.component_id for c in results],
            tofu_component_id=tofu.component_id,tofu_piece_a_retained=a,tofu_piece_b_retained=b,
            tofu_output_regions=cv2.connectedComponents(tofu.mask.astype('uint8'))[0]-1,
            input_tofu_regions=cv2.connectedComponents(foods[2].mask.astype('uint8'))[0]-1,
            cpu_fallback_enabled=False)
    finally:tracker.close()


def validate(output,with_cutie=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    config=load_study(Path(__file__).resolve().parents[1]/'configs/study_live_meal.yaml')
    config['sample_review_mode']='manual'
    scenario=config['scenarios']['meal_01']
    scenario.update(components=['Rice','Water spinach','Tofu','Kimchi'],ground_truth=empty_truth(),
        sensor_plan=dict(mode='probabilistic',false_negative_rate=0.,false_positive_rate=0.))
    image,foods=two_piece_fixture()
    session=StudySession(config,'LOCAL_GT_VALIDATION',mode='dry-run',output=output/'study',
        order=[dict(condition='B',scenario_id='meal_01')])
    try:
        session.prepare_trial();runtime=session.runtime
        runtime.image=image.copy();runtime.components=[c.copy() for c in foods]
        runtime.participant_background=image.copy();runtime.frame.image=image.copy()
        runtime.positions=[[55,170],[100,170],[70,60]]
        session.logger.save_components(runtime.components,0,'two_piece_validation_fixture')
        session.update_ground_truth('trial',dict(contaminated=True))
        session.update_ground_truth('draw',dict(component_id='component_03'))
        for x,y in ((90,150),(120,150),(120,195),(90,195)):
            session.update_ground_truth('point',dict(x=x,y=y))
        session.update_ground_truth('save',{});session.update_ground_truth('confirm',{})
        cv2.imwrite(str(output/'researcher_allergen_area.png'),researcher_overlay(reviewed_overlay(runtime.frame,runtime.components),session.ground_truth_setup.state()))
        session.begin();cases=[]
        for name,identifier,point,expected in [
            ('Tofu A','component_03',[55,170],'NEGATIVE'),
            ('Tofu B','component_03',[100,170],'POSITIVE'),
            ('Rice','component_01',[70,60],'NEGATIVE')]:
            session.sample_start();session.sample_complete()
            runtime.sampler.manual_select(identifier,point);record_override(runtime.sampler)
            event=session.sample_review()
            assert event.sensor_result==expected,(name,event.sensor_result)
            cases.append(dict(case=name,expected=expected,actual=event.sensor_result,sample_id=event.sample_id,
                source='Explicit researcher-specified location; this does not assess automatic localization'))
        original=deepcopy(runtime.sampler.samples[0].comparison_metadata['simulated_sensor'])
        state=runtime.sampler.sensor.rng.getstate()
        session.open_sample_correction(1);event=session.correct_completed_sample(1,100,170,'component_03')
        evaluation=event.comparison_metadata['simulated_sensor']
        assert event.sensor_result=='POSITIVE'
        assert evaluation['measurement_number']==original['measurement_number']==1
        assert evaluation['probability_draw']==original['probability_draw']
        assert runtime.sampler.sensor.rng.getstate()==state and runtime.sampler.sensor.measurement_count==3
        cv2.imwrite(str(output/'participant_B.png'),participant_image(session,'B'))
        session.close_sample_correction();session.finish_sampling();session.decide('DO_NOT_EAT');session.confidence(75)
        exported=export_study(session.path,output/'exports')
        report=dict(passed=True,scope='Controlled synthetic meal and explicit researcher sample locations; not a real-food pilot',
            cases=cases,position_override=dict(original='NEGATIVE',recalculated='POSITIVE',same_measurement=True,same_draw=True),
            session=str(session.path),export=exported,
            cutie=cutie_check(image,foods,output) if with_cutie else dict(ran=False))
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        return report
    finally:session.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/local_ground_truth_validation/controlled'))
    parser.add_argument('--with-cutie',action='store_true',help='Also run two fixture frames through the existing CUTIE MPS adapter')
    args=parser.parse_args(argv)
    print(json.dumps(validate(args.output,args.with_cutie),indent=2))


if __name__=='__main__':main()
