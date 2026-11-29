"""Validate automatic acceptance/fallback on saved real-food evidence, no ML.

Cases A/B reuse cached detector outputs. C/D deliberately inject incorrect
proposals on real RGB/masks; E reuses the saved failed potato assignment.
All manual actions/contamination are scripted; original files are read only.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from src.experiment import StudySession,export_study,load_study
from src.experiment_presentation import participant_state
from src.local_ground_truth import empty_truth
from src.models import ChangeRegion
from src.sample_assignment import assignment_image
from src.subregion_ground_truth import MODE
from src.tracked_change import SampleAssociation
from tools.validate_sample_assignment import captured,cached_association,ReplayRuntime


def inside(mask):
    ys,xs=np.nonzero(mask)
    if not len(xs):raise ValueError('No visible pixels support this scripted point')
    i=np.argmin((xs-xs.mean())**2+(ys-ys.mean())**2)
    return [int(xs[i]),int(ys[i])]


def run(args):
    raw=(args.trial/'trial.json').read_bytes();data=json.loads(raw)
    report=dict(scope='Saved real meal and cached CUTIE/association outputs with scripted review; no new physical pilot',
        source_trial=str(args.trial),source_sha256=hashlib.sha256(raw).hexdigest(),cases=[])
    events={s['sample_id']:s for s in data['samples']}
    for case,number in [('A',args.auto_sample),('B',args.uncertain_sample),('C',args.failure_sample),('D',args.failure_sample),('E',args.failure_sample)]:
        event=events[number];before=captured(args.trial,data,event,'before');after=captured(args.trial,data,event,'after')
        analysis=cached_association(args.trial,event)
        target=next(c for c in before[1] if c.label.casefold()==args.food.casefold())
        target_point=list(args.point)
        if not (0<=target_point[0]<target.mask.shape[1] and 0<=target_point[1]<target.mask.shape[0] and target.mask[target_point[1],target_point[0]]):
            raise ValueError('Contamination reference must lie in the chosen BEFORE food')
        click_point=target_point
        if case=='B':
            owner=next(c for c in before[1] if c.component_id==analysis.component_id)
            click_point=inside(owner.mask)
        if case in {'C','D'}:
            food=next(c for c in before[1] if c.component_id!=target.component_id) if case=='C' else target
            if case=='D':
                count,labels,stats,_=cv2.connectedComponentsWithStats(target.mask.astype('uint8'))
                selected=labels[target_point[1],target_point[0]]
                other=next(i for i in range(1,count) if i!=selected and stats[i,4]>=20)
                proposal=inside(labels==other)
            else:proposal=target_point
            x,y=proposal;mask=np.zeros(target.mask.shape,bool);mask[y,x]=True
            analysis=SampleAssociation('DETECTED',food.component_id,
                [ChangeRegion(food.component_id,food.label,x,y,[x,y,x+1,y+1],1,0.,1.)],[mask],[],
                dict(warnings=[],location_status='ESTIMATED',food_status='IDENTIFIED'))
        config=load_study('configs/study_live_meal.yaml');config['sample_review_mode']='assisted'
        config['scenarios']['meal_01'].update(components=[c.label for c in before[1]],ground_truth=empty_truth(MODE),
            sensor_plan=dict(mode='probabilistic',false_negative_rate=0.,false_positive_rate=0.))
        session=StudySession(config,'assisted_replay',mode='dry-run',output=args.output/'sessions',
            order=[dict(condition='B',scenario_id='meal_01')],
            runtime_factory=lambda mode,scenario,sensor,logger:ReplayRuntime(before,after,sensor,logger,analysis))
        try:
            session.prepare_trial();session.update_ground_truth('select_point',dict(component_id=target.component_id,x=target_point[0],y=target_point[1]))
            session.update_ground_truth('confirm',{});session.begin();session.sample_start();session.sample_complete()
            review=session.sample_assignment;sensor=session.runtime.sampler.sensor
            if case=='A':
                if review is not None:raise AssertionError(f'Auto case needs review: {review.review_reasons}')
                final=session.runtime.sampler.samples[-1]
                assert final.to_dict()['assignment_source']=='automatic_accepted'
                assert final.sensor_result=='NEGATIVE'
            else:
                assert review is not None and review.review_required and sensor.measurement_count==0
                assert participant_state(session)['sample_control']=='processing'
                if case=='C':review.choose_food(target.component_id)
                if case!='C' or not review.state()['can_confirm']:
                    if not review.editing_location:review.change_location()
                    review.click(*click_point)
                args.output.mkdir(parents=True,exist_ok=True)
                cv2.imwrite(str(args.output/f'case_{case}_review.png'),assignment_image(review.view()))
                final=session.sample_review()
                assert final.sensor_result==('NEGATIVE' if case=='B' else 'POSITIVE')
            record=final.to_dict()
            assert sensor.measurement_count==1 and record['review_required'] is (case!='A')
            assert record['researcher_intervention'] is (case!='A')
            exported=export_study(session.path,session.path/'export')
            report['cases'].append(dict(case=case,passed=True,source_sample=number,
                injected_assignment=case in {'C','D'},source_labels=[c.label for c in before[1]],
                source_detection_status=event['comparison_metadata']['automatic_detection_status'],
                final_food=final.food_component_label,position=record['final_position'],subregion=record['final_subregion_id'],
                result=final.sensor_result,assignment_source=record['assignment_source'],review_required=record['review_required'],
                researcher_intervention=record['researcher_intervention'],evidence=record['assignment_evidence'],
                review_reasons=final.comparison_metadata['researcher_review']['review_reasons'],session=str(session.path)))
        finally:session.close()
    report.update(passed=True,model_inference_run=False,
        ml_runtime_imported=any(k in sys.modules for k in ('torch','onnxruntime','coremltools')))
    assert not report['ml_runtime_imported']
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial',type=Path,required=True)
    parser.add_argument('--auto-sample',type=int,default=1)
    parser.add_argument('--uncertain-sample',type=int,default=3)
    parser.add_argument('--failure-sample',type=int,default=5)
    parser.add_argument('--food',default='potato')
    parser.add_argument('--point',type=int,nargs=2,default=[318,301])
    parser.add_argument('--output',type=Path,default=Path('results/assisted_sampling_validation/real_food'))
    print(json.dumps(run(parser.parse_args()),indent=2))


if __name__=='__main__':main()
