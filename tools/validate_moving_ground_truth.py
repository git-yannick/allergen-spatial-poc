"""Replay moving truth from controlled masks or existing real-video CUTIE caches."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

from src.food_initialization import reviewed_overlay
from src.local_ground_truth import empty_truth,researcher_overlay
from src.models import Frame
from src.sensor_simulation import FoodRegionSensorSimulator
from src.subregion_ground_truth import MODE,SubregionGroundTruthSetup,decoded_mask,moving_truth_at


def point_in(mask):
    ys,xs=np.nonzero(mask)
    if not len(xs):raise ValueError('No pixels support this validation probe')
    index=int(np.argmin((xs-xs.mean())**2+(ys-ys.mean())**2))
    return [int(xs[index]),int(ys[index])]


def evaluate(setup,context,food,point):
    return moving_truth_at(setup.data,context,food.label,food.component_id,point)


def controlled():
    from tools.validate_local_ground_truth import two_piece_fixture
    image,foods=two_piece_fixture();initial=Frame(image,0,0.)
    setup=SubregionGroundTruthSetup(empty_truth(MODE));setup.prepare_reference(initial,foods)
    setup.select_point('component_03',[100,170],foods);setup.confirm(initial,foods)
    context0=setup.capture(initial,foods)
    assert evaluate(setup,context0,foods[2],[55,170])['allergen_present'] is False
    assert evaluate(setup,context0,foods[2],[100,170])['allergen_present'] is True
    for number in range(1,5):
        moved=[c.copy() for c in foods];moved[2].mask[:,80:]=False;moved[2].mask[150:196,90+8*number:121+8*number]=True
        frame=Frame(image,number,number/10);setup.observe(frame,moved)
    context=setup.capture(frame,moved)
    assert evaluate(setup,context,moved[2],[100,170])['allergen_present'] is False
    assert evaluate(setup,context,moved[2],[132,170])['allergen_present'] is True
    assert evaluate(setup,context,moved[0],[70,60])['allergen_present'] is False
    return dict(passed=True,old_location='NEGATIVE',new_location='POSITIVE',clean_subregion='NEGATIVE',other_food='NEGATIVE',
        subregion_id=context['bindings'][0]['subregion_id'],semantic_component_id='component_03')


def real_replay(args):
    from src.benchmarking.common import file_hash
    from src.benchmarking.real_video import DiskTrackingFrames
    from src.tracking_source import TrackingSource
    summary=json.loads((args.pipeline/'summary.json').read_text())
    context=summary['context'];cache=DiskTrackingFrames(args.pipeline/'tracking_frames',context)
    if not cache.complete:raise ValueError('A complete matching tracking cache is required; no inference fallback is allowed')
    if file_hash(args.video)!=context['source_sha256']:raise ValueError('Video does not match the cached predictions')
    if not args.start<args.moved<=args.end:raise ValueError('Require start < moved <= end')
    source=TrackingSource(args.video,max_dimension=max(summary['resolution']))
    try:
        first=source.read(args.start);foods=cache[args.start]
        if any(c.mask.shape!=first.image.shape[:2] for c in foods):raise ValueError('Video and cached mask geometry differ')
        setup=SubregionGroundTruthSetup(empty_truth(MODE));setup.prepare_reference(first,foods)
        choices=[r for r in setup.registry.public_records() if r['component_id']==args.component and r['number']==args.region]
        if not choices:raise ValueError('The chosen initial food region is unavailable')
        initial_region=choices[0];target=initial_region['subregion_id']
        setup.select(args.component,target,foods);setup.confirm(first,foods)
        initial_context=setup.capture(first,foods)
        selected={args.start:(first,foods,deepcopy(setup.state()))}
        states=[];moved_context=None
        for index in range(args.start+1,args.end+1):
            current=cache[index];shape_frame=Frame(first.image,index,index/source.fps)
            setup.observe(shape_frame,current)
            states.append(dict(frame=index,status=setup.state()['tracking_status']))
            if index==args.moved:moved_context=setup.capture(shape_frame,current)
            if index in {args.moved,args.end}:selected[index]=(source.read(index),current,deepcopy(setup.state()))
        if moved_context['tracking'][initial_context['bindings'][0]['region_id']]!='TRACKING':
            raise ValueError('The selected motion segment requires review; it cannot be reported as certain tracking')
        new_region=next(r for r in moved_context['subregions'] if r['subregion_id']==target and r['visible'])
        old_mask=decoded_mask(initial_region,first.image.shape[:2]);new_mask=decoded_mask(new_region,first.image.shape[:2])
        all_current=np.logical_or.reduce([decoded_mask(r,first.image.shape[:2]) for r in moved_context['subregions'] if r['component_id']==args.component and r['visible']])
        old_point=point_in(old_mask&~all_current)
        new_point=point_in(new_mask&~old_mask if (new_mask&~old_mask).any() else new_mask)
        food=next(c for c in foods if c.component_id==args.component)
        clean=next(r for r in initial_context['subregions'] if r['component_id']==args.component and r['subregion_id']!=target and r['visible'])
        clean_point=point_in(decoded_mask(clean,first.image.shape[:2]))
        other=next(c for c in foods if c.label.casefold()=='rice' and c.component_id!=args.component)
        probes=[('clean tofu',evaluate(setup,initial_context,food,clean_point),False),
            ('contaminated tofu before movement',evaluate(setup,initial_context,food,old_point),True),
            ('old image position after movement',evaluate(setup,moved_context,food,old_point),False),
            ('new contaminated-region position',evaluate(setup,moved_context,food,new_point),True),
            ('other food',evaluate(setup,initial_context,other,point_in(other.mask)),False)]
        for name,result,expected in probes:assert result['allergen_present'] is expected,(name,result)
        uncertain=[s['frame'] for s in states if s['status']=='UNCERTAIN']
        assert uncertain,'The selected manipulation/occlusion tail must exercise uncertainty handling'
        latest=setup.capture(source.read(args.end),cache[args.end])
        unresolved=evaluate(setup,latest,food,new_point)
        assert unresolved['ground_truth_status']=='UNRESOLVED'
        # Deliberate researcher confirmation on the captured end frame, never automatic recovery.
        records=[r for r in latest['subregions'] if r['component_id']==args.component and r['visible']]
        nearest=min(records,key=lambda r:math.dist(r['centroid'],new_region['centroid']))
        setup.select(args.component,nearest['subregion_id'],cache[args.end]);setup.confirm(source.read(args.end),cache[args.end])
        reviewed=setup.capture(source.read(args.end),cache[args.end])
        reviewed_point=point_in(decoded_mask(nearest,first.image.shape[:2]))
        assert evaluate(setup,reviewed,food,reviewed_point)['allergen_present'] is True
        # Replay a position correction after later movement/review using the ORIGINAL frame context.
        sensor=FoodRegionSensorSimulator({c.label:dict(allergen_present=False) for c in foods},'peanut',7,
            dict(mode='probabilistic',false_negative_rate=0.,false_positive_rate=0.),setup.data)
        sensor.result(food.label,component_id=food.component_id,position=clean_point,ground_truth_context=initial_context)
        original=deepcopy(sensor.last_evaluation);rng=sensor.rng.getstate()
        revised=sensor.replay(food.label,original,component_id=food.component_id,position=old_point,ground_truth_context=initial_context,subregion_id=target)
        assert revised['sensor_result']=='POSITIVE' and revised['probability_draw']==original['probability_draw']
        assert sensor.rng.getstate()==rng and sensor.measurement_count==1
        tiles=[]
        for index,(frame,components,state) in selected.items():
            image=researcher_overlay(reviewed_overlay(frame,components),state)
            tile=np.full((image.shape[0]+50,image.shape[1],3),245,np.uint8);tile[50:]=image
            cv2.putText(tile,f"Frame {index} / {state['tracking_status']}",(8,28),cv2.FONT_HERSHEY_SIMPLEX,.45,(15,15,15),1,cv2.LINE_AA)
            tiles.append(tile);cv2.imwrite(str(args.output/f'real_frame_{index}.jpg'),tile)
        cv2.imwrite(str(args.output/'real_video_comparison.jpg'),np.hstack(tiles))
        return dict(passed=True,scope='Existing real RGB recording and cached CUTIE masks; simulated probe measurements, not a fresh live-food pilot',
            video=str(args.video),source_sha256=context['source_sha256'],cache=str(args.pipeline),model_inference_run=False,
            component_id=args.component,subregion_id=target,frames=dict(start=args.start,moved=args.moved,end=args.end),
            centroid_motion_pixels=math.dist(initial_region['centroid'],new_region['centroid']),
            old_probe=old_point,new_probe=new_point,
            probes=[dict(case=name,result='POSITIVE' if value['allergen_present'] else 'NEGATIVE',subregion=value['final_subregion_id']) for name,value,_ in probes],
            uncertainty_frames=uncertain,reconfirmation=dict(explicit=True,new_subregion_id=nearest['subregion_id'],result='POSITIVE'),
            historical_override=dict(result=revised['sensor_result'],same_measurement=True,same_draw=True),
            limitations=['Connected tofu pieces are one visible mask region. Merges need human review; physical pieces inside a merged mask are not automatically separated.',
                'Motion includes camera/appearance changes. Probe points use old-only/new-only mask pixels; they are not observed utensil contact measurements.'])
    finally:source.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pipeline',type=Path,help='Existing pipeline directory with summary.json and tracking_frames')
    parser.add_argument('--video',type=Path,help='Original video matching the cache source hash')
    parser.add_argument('--start',type=int,default=270);parser.add_argument('--moved',type=int,default=277)
    parser.add_argument('--end',type=int,default=285);parser.add_argument('--component',default='component_04');parser.add_argument('--region',type=int,default=2)
    parser.add_argument('--output',type=Path,default=Path('results/moving_ground_truth_validation/replay'))
    args=parser.parse_args(argv)
    if bool(args.pipeline)!=bool(args.video):parser.error('--pipeline and --video must be supplied together')
    args.output.mkdir(parents=True,exist_ok=True)
    report=dict(controlled=controlled(),real_food=real_replay(args) if args.pipeline else None,
        ml_runtime_imported=any(name in sys.modules for name in ('torch','onnxruntime','coremltools')))
    assert not report['ml_runtime_imported'],'This validation must not run model inference'
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
