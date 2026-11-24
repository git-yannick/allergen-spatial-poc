"""One cached difficult-sequence full-frame versus best-ROI video; no inference."""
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
from .analyze_cutie_resolution import baseline_masks,unpack,FOODS
from .benchmark_cutie_roi import roi_manifest
from .render_cutie_resolution import components


def render(root,manifest_path):
    result=json.loads((root/'results.json').read_text());name=result['best_comparison_roi']
    if not name:raise ValueError('No ROI candidate has been measured')
    doc=roi_manifest(manifest_path);roi=doc['configurations'][name]
    profile=yaml.safe_load(doc['profile_config'].read_text())
    config=load_config(doc['profile_config'].parent/profile['application_config'])
    baseline=baseline_masks(doc['reference']['difficult'])
    with np.load(root/'profile'/name/'difficult'/'model-only/rep_01/masks.npz') as archive:
        candidate={k:archive[k].copy() for k in ['masks','shape']}
    source=TrackingSource(config['video'],config['sequence_fps'],740,120,config['tracking']['max_dimension'])
    registry={f'component_{i+1:02d}':food for i,food in enumerate(FOODS)};positions=[{},{}]
    def image(index):
        frame=source.read(index).image;left=frame.copy()
        cv2.rectangle(left,(roi['x'],roi['y']),(roi['x']+roi['width']-1,roi['y']+roi['height']-1),(0,190,255),2)
        columns=[]
        for column,(rgb,masks,title) in enumerate([(left,baseline,'Full-frame CUTIE | ROI boundary'),(frame,candidate,f'Fixed ROI {name} | native pixels')]):
            canvas=annotate_tracking_frame(rgb,components(unpack(masks,index)),registry,positions[column],index,120,
                source.fps,title,show_iou=False,frame_offset=740)
            canvas=cv2.copyMakeBorder(canvas,28,0,0,0,cv2.BORDER_CONSTANT,value=(20,20,20))
            cv2.putText(canvas,title,(5,19),cv2.FONT_HERSHEY_SIMPLEX,.40,(255,255,255),1,cv2.LINE_AA)
            columns.append(canvas)
        return np.concatenate(columns,axis=1)
    path=root/'full_vs_best_roi.mp4'
    try:
        first=image(0);shape=first.shape[1],first.shape[0]
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),source.fps,shape)
        if not writer.isOpened():raise RuntimeError('MP4 encoder unavailable')
        try:
            writer.write(first)
            for i in range(1,120):
                frame=image(i);writer.write(frame)
                if i in {78,80,119}:cv2.imwrite(str(root/f'comparison_f{i+740}.png'),frame)
        finally:writer.release()
    finally:source.close()
    cap=cv2.VideoCapture(str(path));decoded=0
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            assert (frame.shape[1],frame.shape[0])==shape
            decoded+=1
        fps=cap.get(cv2.CAP_PROP_FPS)
    finally:cap.release()
    assert decoded==120 and abs(fps-30)<.01
    write_json(root/'comparison_video.json',dict(path=str(path),roi_name=name,roi=roi,codec='mp4v',frames=120,
        fps=fps,dimensions=list(shape),inference_run=False,source_frames=[740,859],roi_boundary_on_reference=True))
    print('Comparison:',path)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('results/cutie_roi'));p.add_argument('--manifest',type=Path,default=Path('benchmarks/cutie_roi.yaml'))
    a=p.parse_args();render(a.output,a.manifest)


if __name__=='__main__':main()
