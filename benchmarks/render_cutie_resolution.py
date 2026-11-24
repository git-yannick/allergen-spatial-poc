"""Render cached resolution-sweep comparisons; never loads an ML model."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.benchmarking.common import write_json
from src.benchmarking.tracking_rendering import annotate_tracking_frame
from src.config import load_config
from src.models import FoodComponent
from src.tracking_source import TrackingSource
from .analyze_cutie_resolution import baseline_masks, unpack, FOODS
from .sweep_cutie_resolution import label, manifest


def components(masks):
    return [FoodComponent(f'component_{i+1:02d}',food,mask,
                provenance='cached_resolution_comparison',tracking_status='MASK' if mask.any() else 'LOST')
            for i,(food,mask) in enumerate(zip(FOODS,masks))]


def render(root,manifest_path,stage='screening'):
    doc=manifest(manifest_path)
    profile=yaml.safe_load(doc['profile_config'].read_text())
    config=load_config(doc['profile_config'].parent/profile['application_config'])
    result=json.loads((root/'results.json').read_text())
    sizes=sorted({s['size'] for s in result['summaries'] if s['stage']==stage and s['size']!=-1},reverse=True)
    output=root/'visuals'/stage;output.mkdir(parents=True,exist_ok=True)
    reports=[]
    roles=['difficult'] if stage=='corrections' else ['primary','difficult']
    for role in roles:
        start=0 if role=='primary' else 740
        baseline=baseline_masks(doc['reference'][role])
        if stage=='corrections':
            with np.load(root/stage/'size_baseline'/role/'model-only/rep_01/masks.npz') as a:
                baseline={k:a[k].copy() for k in ['masks','shape']}
        source=TrackingSource(config['video'],config['sequence_fps'],start,120,config['tracking']['max_dimension'])
        try:
            for size in sizes:
                cached=root/stage/('size_'+label(size))/role/'model-only/rep_01/masks.npz'
                if not cached.exists():continue
                with np.load(cached,allow_pickle=False) as a:
                    candidate={k:a[k].copy() for k in ['masks','shape']}
                registry={f'component_{i+1:02d}':f for i,f in enumerate(FOODS)}
                positions=[{},{}]
                def frame(index):
                    image=source.read(index).image
                    columns=[]
                    for column,(archive,title) in enumerate([(baseline,'Baseline -1'),(candidate,f'max_internal_size {size}')]):
                        annotated=annotate_tracking_frame(image,components(unpack(archive,index)),registry,
                            positions[column],index,120,source.fps,title,show_iou=False,frame_offset=start)
                        annotated=cv2.copyMakeBorder(annotated,28,0,0,0,cv2.BORDER_CONSTANT,value=(20,20,20))
                        text=title+(' | SAME PERMANENT COMMIT @820' if stage=='corrections' else ' | ZERO INTERVENTION')
                        cv2.putText(annotated,text,(5,19),cv2.FONT_HERSHEY_SIMPLEX,.38,(255,255,255),1,cv2.LINE_AA)
                        columns.append(annotated)
                    return np.concatenate(columns,axis=1)
                first=frame(0);dimensions=first.shape[1],first.shape[0]
                path=output/f'{role}_baseline_vs_{size}.mp4'
                writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),source.fps,dimensions)
                if not writer.isOpened():raise RuntimeError('MP4 writer unavailable')
                review={30,60,90,119} if role=='primary' else {30,58,61,71,78,79,80,100,119}
                try:
                    writer.write(first)
                    for index in range(1,120):
                        image=frame(index);writer.write(image)
                        if index in review:cv2.imwrite(str(output/f'{role}_{size}_f{index+start}.png'),image)
                finally:writer.release()
                capture=cv2.VideoCapture(str(path));decoded=0
                try:
                    while True:
                        ok,image=capture.read()
                        if not ok:break
                        assert (image.shape[1],image.shape[0])==dimensions
                        decoded+=1
                finally:capture.release()
                assert decoded==120
                reports.append(dict(video=str(path),role=role,size=size,stage=stage,frames=decoded,
                    codec='mp4v',source_start_frame=start,source_end_frame=start+119,
                    notice='Cached masks, no inference. Baseline is a reference output, not ground truth. MASK status carries no estimated accuracy.'))
        finally:source.close()
    write_json(output/'videos.json',reports)
    print('Rendered',len(reports),'cached side-by-side videos:',output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/cutie_resolution'))
    parser.add_argument('--manifest',type=Path,default=Path('benchmarks/cutie_resolution.yaml'))
    parser.add_argument('--stage',choices=['screening','corrections'],default='screening')
    args=parser.parse_args();render(args.output,args.manifest,args.stage)


if __name__=='__main__':main()
