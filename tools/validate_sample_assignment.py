"""Replay the guided assignment flow on saved meal evidence, without model calls.

Original trial data is read only. Contamination, researcher clicks and two
deliberate association errors are scripted validation inputs, not live actions.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from src.config import DEFAULTS
from src.experiment import StudySession, export_study, load_study
from src.local_ground_truth import empty_truth
from src.models import ChangeRegion, FoodComponent, Frame
from src.sample_assignment import assignment_image
from src.subregion_ground_truth import MODE
from src.tracked_change import SampleAssociation
from src.tracked_sampling import TrackedSamplingController


def captured(directory, data, event, kind):
    image=cv2.imread(str(directory/event[f'{kind}_frame_reference']))
    if image is None:raise ValueError('Saved sample RGB is missing')
    record=next(r for r in data['component_snapshots'] if r['kind']==f"sample_{event['sample_id']:03d}_{kind}")
    foods=[]
    for item in record['components']:
        mask=cv2.imread(str(directory/item['mask_reference']),0)
        if mask is None or mask.shape!=image.shape[:2]:raise ValueError('Saved sample masks are missing or incompatible')
        foods.append(FoodComponent(item['component_id'],item['label'],mask>0,
            confidence=item.get('confidence',1.),uncertain=item.get('uncertain',False),
            provenance='captured_real_pilot',tracking_status=item.get('tracking_status','TRACKING')))
    frame=Frame(image,event['frame_index'] if kind=='before' else event['after_frame_index'],
                event['timestamp'] if kind=='before' else event['after_timestamp'])
    return frame,foods


def cached_association(directory,event):
    metadata=event['comparison_metadata'];automatic=metadata.get('researcher_review',{}).get('automatic_component',{})
    copied={k:deepcopy(v) for k,v in metadata.items() if k not in {
        'researcher_review','simulated_sensor','study_timing','completion_mode','original_sensor_result',
        'ground_truth_snapshot','before_ground_truth_snapshot','subregion_override','correction_history'}}
    regions=[ChangeRegion(**r) for r in metadata.get('change_regions',[])];masks=[]
    for region in regions:
        mask=cv2.imread(str(directory/region.mask_reference),0)
        if mask is None:raise ValueError('Saved association mask is unavailable')
        masks.append(mask>0)
    return SampleAssociation(metadata.get('automatic_detection_status',event['detection_status']),
        automatic.get('id') if automatic.get('id')!='UNKNOWN' else None,regions,masks,metadata.get('candidate_scores',[]),copied)


class ReplayRuntime:
    def __init__(self,before,after,sensor,logger,analysis):
        self.frame,self.components=before;self.after=after;self.ready=True
        self.sampler=TrackedSamplingController(sensor,logger,deepcopy(DEFAULTS['sampling']))
        class Cached:
            def compare(self,*args):return deepcopy(analysis)
        self.sampler.detector=Cached()
    def start(self):return self.sampler.start(self.frame,self.components)
    def complete(self):
        self.frame,self.components=self.after
        return self.sampler.complete(self.frame,self.components)
    def pause(self):pass
    def close(self):self.sampler.abort_pending('Replay finished')


def run(args):
    raw=(args.trial/'trial.json').read_bytes();data=json.loads(raw)
    event=next(s for s in data['samples'] if s['sample_id']==args.sample)
    before=captured(args.trial,data,event,'before');after=captured(args.trial,data,event,'after')
    target=next(c for c in before[1] if c.label.casefold()==args.food.casefold())
    x,y=args.point
    if not target.mask[y,x]:raise ValueError('The scripted sample point must belong to the selected BEFORE food')
    report=dict(scope='Scripted review of saved real-food BEFORE/AFTER RGB and CUTIE masks; no new live pilot',
                original_trial_sha256=hashlib.sha256(raw).hexdigest(),source_trial=str(args.trial),source_sample=args.sample,
                source_labels=[c.label for c in before[1]],point=[x,y],
                point_in_after_food=bool(next(c for c in after[1] if c.component_id==target.component_id).mask[y,x]),
                original_detection_status=event['comparison_metadata'].get('automatic_detection_status'),cases=[])
    for case in ('cached_auto_failure','wrong_food','wrong_location'):
        metadata=event['comparison_metadata']
        automatic=metadata.get('researcher_review',{}).get('automatic_component',{})
        # Only detector evidence is reused. The new trial captures its own truth.
        copied={k:deepcopy(v) for k,v in metadata.items() if k not in {
            'researcher_review','simulated_sensor','study_timing','completion_mode','original_sensor_result',
            'ground_truth_snapshot','before_ground_truth_snapshot','subregion_override','correction_history'}}
        regions=[ChangeRegion(**r) for r in metadata.get('change_regions',[])]
        masks=[cv2.imread(str(args.trial/r.mask_reference),0)>0 for r in regions]
        analysis=SampleAssociation(metadata.get('automatic_detection_status',event['detection_status']),
            automatic.get('id') if automatic.get('id')!='UNKNOWN' else None,regions,masks,metadata.get('candidate_scores',[]),copied)
        if case!='cached_auto_failure':
            food=next(c for c in before[1] if c.component_id!=target.component_id) if case=='wrong_food' else target
            if case=='wrong_location':
                count,labels,stats,centers=cv2.connectedComponentsWithStats(target.mask.astype('uint8'))
                selected=int(labels[y,x]);other=next(i for i in range(1,count) if i!=selected and stats[i,4]>=20)
                ys,xs=np.nonzero(labels==other);index=np.argmin((xs-centers[other,0])**2+(ys-centers[other,1])**2)
                px,py=int(xs[index]),int(ys[index])
            else:px,py=x,y
            mask=np.zeros(target.mask.shape,bool);mask[py,px]=True
            region=ChangeRegion(food.component_id,food.label,px,py,[px,py,px+1,py+1],1,0.,1.)
            analysis=SampleAssociation('DETECTED',food.component_id,[region],[mask],[],dict(warnings=[],location_status='ESTIMATED'))
        config=load_study('configs/study_live_meal.yaml');config['sample_review_mode']='guided'
        config['scenarios']['meal_01'].update(components=[c.label for c in before[1]],ground_truth=empty_truth(MODE),
            sensor_plan=dict(mode='probabilistic',false_negative_rate=0.,false_positive_rate=0.))
        session=StudySession(config,'real_replay',mode='dry-run',output=args.output/'sessions',
            order=[dict(condition='B',scenario_id='meal_01')],
            runtime_factory=lambda mode,scenario,sensor,logger:ReplayRuntime(before,after,sensor,logger,analysis))
        try:
            session.prepare_trial();session.update_ground_truth('select_point',dict(component_id=target.component_id,x=x,y=y))
            session.update_ground_truth('confirm',{});session.begin();session.sample_start();session.sample_complete()
            review=session.sample_assignment;sensor=session.runtime.sampler.sensor
            assert sensor.measurement_count==0
            if case=='wrong_food':review.choose_food(target.component_id)
            if case!='wrong_food' or not review.state()['can_confirm']:
                if not review.editing_location:review.change_location()
                review.click(x,y)
            state=review.state();assert state['can_confirm'] and state['component']['id']==target.component_id
            args.output.mkdir(parents=True,exist_ok=True)
            cv2.imwrite(str(args.output/f'{case}_review.png'),assignment_image(review.view()))
            final=session.sample_review();assert final.sensor_result=='POSITIVE'
            evaluation=deepcopy(final.comparison_metadata['simulated_sensor']);rng=sensor.rng.getstate()
            session.open_sample_correction(1);session.correct_completed_sample(1,x,y,target.component_id)
            assert sensor.measurement_count==1 and sensor.rng.getstate()==rng
            assert final.comparison_metadata['simulated_sensor']['probability_draw']==evaluation['probability_draw']
            export_study(session.path,session.path/'export')
            report['cases'].append(dict(case=case,passed=True,injected_assignment=case!='cached_auto_failure',
                final_food=final.food_component_label,display_name=state['display_name'],result=final.sensor_result,
                evidence=state['evidence'],assignment_source=state['assignment_source'],
                measurement_number=evaluation['measurement_number'],same_draw_on_replay=True,session=str(session.path)))
        finally:session.close()
    report.update(passed=True,model_inference_run=False,ml_runtime_imported=any(k in sys.modules for k in ('torch','onnxruntime','coremltools')))
    assert not report['ml_runtime_imported']
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial',type=Path,required=True,help='Existing trial directory, read only')
    parser.add_argument('--sample',type=int,required=True)
    parser.add_argument('--food',required=True)
    parser.add_argument('--point',type=int,nargs=2,required=True,metavar=('X','Y'))
    parser.add_argument('--output',type=Path,default=Path('results/sample_assignment_validation/real_food'))
    print(json.dumps(run(parser.parse_args()),indent=2))


if __name__=='__main__':main()
