"""Render native B_10 versus a measured downscale, entirely from cached masks."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.benchmarking.common import write_json
from src.benchmarking.tracking_rendering import annotate_tracking_frame
from src.config import load_config
from src.tracking_source import TrackingSource
from .analyze_cutie_resolution import unpack, FOODS
from .render_cutie_resolution import components
from .sweep_cutie_resolution import manifest


def render(root,manifest_path,variant=None):
    result=json.loads((root/'results.json').read_text())
    name=variant or result['selected']
    if not name:raise ValueError('Specify --variant for a rejected candidate comparison')
    doc=manifest(manifest_path);setup=doc['configurations'][name];roi=setup['roi']
    profile=yaml.safe_load(doc['profile_config'].read_text())
    config=load_config(doc['profile_config'].parent/profile['application_config'])
    registry={f'component_{i+1:02d}':food for i,food in enumerate(FOODS)}
    path=root/'native_B_vs_selected.mp4';writer=None;shape=None;expected=0;candidate_sources=[]
    try:
        for role,start in [('primary',0),('difficult',740)]:
            with np.load(doc['reference'][role]) as a:baseline={k:a[k].copy() for k in ['masks','shape']}
            candidate_path=root/f'final/{name}/{role}/model-only/rep_01/masks.npz'
            if not candidate_path.exists():candidate_path=root/f'screening/{name}/{role}/model-only/rep_01/masks.npz'
            candidate_sources.append(str(candidate_path))
            with np.load(candidate_path) as a:candidate={k:a[k].copy() for k in ['masks','shape']}
            source=TrackingSource(config['video'],config['sequence_fps'],start,120,config['tracking']['max_dimension'])
            positions=[{},{}]
            try:
                for index in range(120):
                    frame=source.read(index).image;columns=[]
                    for column,(masks,title) in enumerate([(baseline,'Native B_10 | cap -1'),(candidate,f'B_10 | cap {setup["max_internal_size"]}')]):
                        rgb=frame.copy()
                        cv2.rectangle(rgb,(roi['x'],roi['y']),(roi['x']+roi['width']-1,roi['y']+roi['height']-1),(0,190,255),2)
                        canvas=annotate_tracking_frame(rgb,components(unpack(masks,index)),registry,positions[column],
                            index,120,source.fps,title,show_iou=False,frame_offset=start)
                        canvas=cv2.copyMakeBorder(canvas,28,0,0,0,cv2.BORDER_CONSTANT,value=(20,20,20))
                        cv2.putText(canvas,f'{role}: {title}',(5,19),cv2.FONT_HERSHEY_SIMPLEX,.38,(255,255,255),1,cv2.LINE_AA)
                        columns.append(canvas)
                    image=np.concatenate(columns,axis=1)
                    if writer is None:
                        shape=image.shape[1],image.shape[0]
                        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),source.fps,shape)
                        if not writer.isOpened():raise RuntimeError('MP4 writer unavailable')
                    writer.write(image);expected+=1
                    if index==119 or (role=='difficult' and index in {78,80}):
                        cv2.imwrite(str(root/f'comparison_{role}_f{start+index}.png'),image)
            finally:source.close()
    finally:
        if writer is not None:writer.release()
    cap=cv2.VideoCapture(str(path));decoded=0;fps=cap.get(cv2.CAP_PROP_FPS)
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            assert (frame.shape[1],frame.shape[0])==shape
            decoded+=1
    finally:cap.release()
    assert expected==decoded==240 and abs(fps-30)<.01
    write_json(root/'comparison_video.json',dict(path=str(path),variant=name,codec='mp4v',fps=fps,frames=decoded,
        dimensions=list(shape),source_ranges=[[0,119],[740,859]],inference_run=False,
        reference='Accepted native B_10',candidate_mask_sources=candidate_sources,roi=roi))
    print(path)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('results/cutie_roi_resolution'))
    p.add_argument('--manifest',type=Path,default=Path('benchmarks/cutie_roi_resolution.yaml'));p.add_argument('--variant')
    args=p.parse_args();render(args.output,args.manifest,args.variant)


if __name__=='__main__':main()
