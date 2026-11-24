"""Cache-only held-out diagnostics and RGB/mask review stills. No model calls."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.benchmarking.common import write_json
from src.benchmarking.real_video import DiskTrackingFrames
from src.benchmarking.tracking_rendering import annotate_tracking_frame
from src.benchmarking.visualization import color_for
from src.tracking_source import TrackingSource
from tools.compare_lightweight_tracking import stability
from .analyze_cutie_resolution import intervals, regions, save_csv


def diagnostic_frame(rgb,components,roi,title):
    """Full working-view RGB beside masks, with short IDs for visual inspection."""
    left=rgb.copy();right=rgb.copy()
    cv2.rectangle(left,(roi['x'],roi['y']),(roi['x']+roi['width']-1,roi['y']+roi['height']-1),(0,190,255),1)
    for c in components:
        color=color_for(c.component_id)
        right[c.mask]=(.65*right[c.mask]+.35*np.array(color)).astype(np.uint8)
        contours,_=cv2.findContours(c.mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(right,contours,-1,color,1)
        if c.centroid:
            # Disconnected regions can put their centroid in another food.
            # Match the existing video renderer: anchor labels on a mask pixel.
            ys,xs=np.nonzero(c.mask);cx,cy=c.centroid
            nearest=np.argmin((xs-cx)**2+(ys-cy)**2)
            point=int(xs[nearest]),int(ys[nearest])
            cv2.putText(right,c.component_id[-2:],point,cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),3,cv2.LINE_AA)
            cv2.putText(right,c.component_id[-2:],point,cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
    result=np.hstack([left,right]);result=cv2.copyMakeBorder(result,28,0,0,0,cv2.BORDER_CONSTANT,value=(24,24,24))
    cv2.putText(result,title+' | RGB / stored CUTIE masks',(5,19),cv2.FONT_HERSHEY_SIMPLEX,.44,(255,255,255),1,cv2.LINE_AA)
    return result


def review(root,manifest_path,names):
    doc=yaml.safe_load(manifest_path.read_text());all_rows=[];all_performance=[];diagnostics=[]
    for name in names:
        run=root/name/'full-pipeline/rep_01';proof=json.loads((run/'validation.json').read_text())
        summary=json.loads((run/'pipeline/summary.json').read_text())
        store=DiskTrackingFrames(run/'pipeline/tracking_frames',summary['context'])
        assert store.complete and len(store)==proof['frame_count']
        rows,stats=stability(store)
        for row in rows:
            row['video']=name
        all_rows.extend(rows)
        # Same pre-existing consistency diagnostics across every held-out clip.
        # These flags guide visual review, never modify masks or assign ratings.
        selected=set(range(0,len(store),15))|{len(store)-1,60}
        groups=defaultdict(list)
        for row in rows:groups[row['component_id']].append(row)
        for identifier,items in groups.items():
            selected.add(min(items,key=lambda x:x['initial_area_fraction'])['frame_index'])
            selected.add(max(items,key=lambda x:x['initial_area_fraction'])['frame_index'])
            selected.add(max(items,key=lambda x:x['centroid_step_px'] or 0)['frame_index'])
            flags=[item['empty'] or item['missing_id'] or item['id_label_changed'] or item['suspicious_area_jump'] for item in items]
            for event in intervals(flags,0):
                begin,end=event['start_frame'],event['end_frame']
                selected.update(i for i in [begin-1,begin,(begin+end)//2,end,end+1] if 0<=i<len(store))
        topology=[]
        expected_hw=tuple(proof['resolution_wh'][::-1]);roi=proof['roi']
        for index in range(len(store)):
            components=store[index]
            assert len(components)==proof['objects']
            for component in components:
                assert component.mask.shape==expected_hw
                outside=component.mask.copy();outside[roi['y']:roi['y']+roi['height'],roi['x']:roi['x']+roi['width']]=False
                assert not outside.any()
                _,parts=regions(component.mask)
                topology.append(dict(video=name,frame_index=index,component_id=component.component_id,
                    semantic_label=component.label,connected_components_ge20=len(parts),areas_ge20=sorted(parts.values(),reverse=True)))
        save_csv(root/name/'stability.csv',rows);save_csv(root/name/'topology.csv',topology)
        write_json(root/name/'stability.json',dict(components=stats,notice='Consistency proxies, not mask accuracy. Legitimate out-of-frame disappearance must be separated by RGB review.'))
        source=TrackingSource(proof['source_path'],max_dimension=640);output=root/name/'review';output.mkdir(exist_ok=True)
        try:
            panels=[];indices=sorted(i for i in selected if 0<=i<len(store))
            per_sheet=4 if expected_hw[0]>expected_hw[1] else 3
            for index in indices:
                panels.append(diagnostic_frame(source.read(index).image,store[index],roi,f'{name} f{index} {index/source.fps:.2f}s'))
                if len(panels)==per_sheet:
                    number=(indices.index(index)+1)//per_sheet
                    sheet=np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)]) if per_sheet==4 else np.vstack(panels)
                    cv2.imwrite(str(output/f'contact_{number:03d}.png'),sheet);panels=[]
            if panels:
                while len(panels)<per_sheet:panels.append(np.zeros_like(panels[0]))
                sheet=np.vstack([np.hstack(panels[i:i+2]) for i in range(0,len(panels),2)]) if per_sheet==4 else np.vstack(panels)
                cv2.imwrite(str(output/f'contact_{(len(indices)-1)//per_sheet+1:03d}.png'),sheet)
            write_json(output/'frames_reviewed.json',dict(source_indices=indices,uniform_spacing_frames=15,
                extra_selection='Existing area/centroid/ID diagnostics; no inference rerun or mask alteration'))
            if name=='IMG_2862':
                frame=source.read(60);components=store[60]
                image=annotate_tracking_frame(frame.image,components,{c.component_id:c.label for c in components},{},60,len(store),source.fps,
                    'SIX-OBJECT BASE TRACKING',show_iou=False)
                cv2.imwrite(str(root/name/'representative_six_components_f60.png'),image)
        finally:source.close()
        all_performance.append(proof)
        diagnostics.append(dict(video=name,components=stats,review_frames=indices))
    save_csv(root/'stability_frames.csv',all_rows)
    write_json(root/'measurements.json',dict(videos=all_performance,diagnostics=diagnostics,
        notice='One zero-intervention inference pass per video. Ratings require actual RGB/mask visual assessment, not surviving IDs alone.'))
    ratings=root/'qualitative_assessment.json'
    if not ratings.exists():
        write_json(ratings,dict(assessment_status='PENDING_VISUAL_REVIEW',rubric={
            'GOOD':'Close visible-food coverage with stable identity and no consequential drift; only minor transient errors.',
            'ACCEPTABLE':'Limited under/over-coverage or fragmentation; remains usable and recovers after manipulation without correction.',
            'POOR':'Persistent substantial loss/leakage, cross-food confusion, or failure to follow/recover visibly present food.'},
            videos=[dict(video=p['video'],overall='PENDING',components=[dict(**c,rating='PENDING',main_issue='PENDING',evidence_frames=[]) for c in p['id_mapping']],
                major_failure='PENDING',failures=[],worst_observed_frame=None,corrections_needed='PENDING') for p in all_performance],
            most_common_failure_mode='PENDING',decision='PENDING',next_step='PENDING',
            evaluation_notice='Out-of-view food and occlusion are not automatically catastrophic loss. Review actual visible food coverage, separated regions, confusion, bridging and recovery. No ground-truth IoU is claimed.'))
    print('Cache diagnostics/stills ready. Existing assessments retained; no inference run.',flush=True)


def worst_stills(root):
    ratings=json.loads((root/'qualitative_assessment.json').read_text())
    for assessment in ratings['videos']:
        name=assessment['video'];index=assessment['worst_observed_frame']
        if type(index) is not int:raise ValueError('Choose worst observed frames after visual review')
        run=root/name/'full-pipeline/rep_01';proof=json.loads((run/'validation.json').read_text())
        summary=json.loads((run/'pipeline/summary.json').read_text());store=DiskTrackingFrames(run/'pipeline/tracking_frames',summary['context'])
        source=TrackingSource(proof['source_path'],max_dimension=640)
        try:
            rgb=source.read(index).image
            image=diagnostic_frame(rgb,store[index],proof['roi'],f'{name} worst observed f{index}')
            cv2.imwrite(str(root/name/'worst_observed.png'),image)
            cv2.imwrite(str(root/name/'worst_observed_rgb.png'),rgb)
        finally:source.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('results/cutie_cross_video'))
    p.add_argument('--manifest',type=Path,default=Path('benchmarks/cutie_cross_video.yaml'));p.add_argument('--video',nargs='+')
    p.add_argument('--worst-stills',action='store_true');args=p.parse_args()
    if args.worst_stills:worst_stills(args.output)
    else:review(args.output,args.manifest,args.video or list(yaml.safe_load(args.manifest.read_text())['videos']))


if __name__=='__main__':main()
