"""Bounded local comparison only; no study integration or automatic backend choice."""
import argparse
import csv
import hashlib
import json
import logging
from pathlib import Path
import subprocess
from contextlib import nullcontext
from unittest.mock import patch

import cv2
import numpy as np

from src.benchmarking.common import digest, file_hash, write_json
from src.benchmarking.real_video import DiskTrackingFrames
from src.benchmarking.metrics import semantic_union
from src.benchmarking.visualization import save_predictions
from src.config import load_config
from src.continuous_tracking import run_continuous_tracking, load_initial_masks, _cached_initialization
from src.tracking_source import TrackingSource
from src.models import FoodComponent

ROOT=Path('results/lightweight_comparison')
BACKENDS=('sam2_mps','sam2_mlx','mobilesam_flow')
SEGMENTS={'primary':0,'difficult':740}
INITIAL='results/real_videos/lunch_IMG_2807/reviewed/initial_tracking_masks'
CACHED='results/real_videos/lunch_IMG_2807/sam2_optimized'


def prepare(config,root=ROOT):
    from src.meal_visualization import segmentation_overlay
    for name,start in SEGMENTS.items():
        directory=root/'inputs'/name;directory.mkdir(parents=True,exist_ok=True)
        source=TrackingSource(config['video'],config['sequence_fps'],start,120,640)
        try:
            first=source.read(0);native=source.native_frame(0)
            if start:
                components,mapping,provenance=_cached_initialization(CACHED,source,config,file_hash(source.path))
            else:
                components,mapping=load_initial_masks(INITIAL,first,config,native,source.scale_mask)
                provenance={'notice':'Original researcher-reviewed frame-zero masks'}
            save_predictions(directory/'initial_masks',components,semantic_union(components,first.image.shape[:2]))
            cv2.imwrite(str(directory/'initial_frame.png'),first.image)
            cv2.imwrite(str(directory/'native_first.png'),native.image)
            cv2.imwrite(str(directory/'initialization_review.png'),segmentation_overlay(first,components))
            frames=directory/'frames';frames.mkdir(exist_ok=True)
            hashes=[]
            for i in range(120):
                image=source.read(i).image
                cv2.imwrite(str(frames/f'{i:06d}.png'),image)
                hashes.append(hashlib.sha256(image.tobytes()).hexdigest())
            write_json(directory/'input.json',{'source':str(source.path),'source_sha256':file_hash(source.path),
                'start_frame':start,'end_frame':start+119,'count':120,'resolution':[360,640],
                'native_shape':list(native.image.shape[:2]),'fps':source.fps,
                'initialization':provenance,'id_mapping':mapping,'rgb_hashes':hashes})
        finally:source.close()


def run(backend,segment,config,root=ROOT,force=False):
    directory=root/segment/backend
    if (directory/'summary.json').exists() and not force:
        print('Existing measurement retained; no new inference:',directory)
        return json.loads((directory/'summary.json').read_text())
    kwargs={}
    source_adapter=nullcontext()
    if backend!='sam2_mps':
        from src.experimental_tracking import MLXSAM2,MobileSAMFlow,PreparedTrackingSource
        frames=(root/'inputs'/segment/'frames').resolve()
        if len(list(frames.glob('*.png')))!=120:raise ValueError('Run prepare first; exactly 120 lossless input frames are required')
        settings={'frames_directory':str(frames),'adapter_sha256':file_hash(Path('src/experimental_tracking.py'))}
        info=json.loads((frames.parent/'input.json').read_text())
        settings['input_rgb_sha256']=digest(info['rgb_hashes'])
        class ExactSource(PreparedTrackingSource):input_directory=frames.parent
        # Local to this experimental process/call. The production source and
        # tracker code remain unchanged; all candidates receive identical RGB.
        source_adapter=patch('src.continuous_tracking.TrackingSource',ExactSource)
        if backend=='sam2_mlx':
            weights=json.loads(Path('.cache/lightweight_eval/mlx_weights.json').read_text())
            settings.update(checkpoint=weights['path'],weights_revision=weights['revision'])
            kwargs['tracker_factory']=MLXSAM2
        else:
            settings.update(checkpoint=str(Path('.cache/vendor/MobileSAM-eval/weights/mobile_sam.pt').resolve()),
                mobile_source=str(Path('.cache/vendor/MobileSAM-eval').resolve()),
                mobile_dependencies=str(Path('.cache/lightweight_eval/mobile_deps').resolve()),refresh_interval=10)
            kwargs['tracker_factory']=MobileSAMFlow
        settings['checkpoint_sha256']=file_hash(settings['checkpoint'])
        config['tracking']['experimental']=settings
        config['tracking']['backend']=backend
    start=SEGMENTS[segment]
    with source_adapter:
        report=run_continuous_tracking(config,None if start else INITIAL,directory,120,force,
                start_frame=start,initial_state_from=CACHED if start else None,**kwargs)
    print(json.dumps({'backend':backend,'segment':segment,'performance':report['performance'],'tracking':report['tracking']},indent=2))
    return report


def stability(frames):
    """Consistency diagnostics only: these are deliberately not accuracy scores."""
    rows=[];previous={};initial={};registry={}
    for index in sorted(frames):
        current=list(frames[index])
        if not registry:registry={c.component_id:c.label for c in current}
        missing=set(registry)-{c.component_id for c in current}
        shape=next(iter(previous.values())).mask.shape if previous else current[0].mask.shape
        current.extend(FoodComponent(identifier,registry[identifier],np.zeros(shape,bool)) for identifier in missing)
        for c in current:
            registry.setdefault(c.component_id,c.label);initial.setdefault(c.component_id,c.area)
            before=previous.get(c.component_id)
            overlap=max((int((c.mask&other.mask).sum())/max(c.area,1) for other in current if other.component_id!=c.component_id),default=0.)
            union=int((c.mask|before.mask).sum()) if before is not None else 0
            ratio=c.area/max(before.area,1) if before is not None else 1.
            rows.append({'frame_index':index,'component_id':c.component_id,'semantic_label':c.label,
                'area_px':c.area,'initial_area_fraction':c.area/max(initial[c.component_id],1),
                'area_ratio_to_previous':ratio,'adjacent_mask_iou':float((c.mask&before.mask).sum()/union) if union else None,
                'centroid_step_px':float(np.linalg.norm(np.array(c.centroid)-before.centroid)) if before and before.centroid and c.centroid else None,
                'max_intercomponent_overlap_fraction':overlap,'empty':not bool(c.area),
                'missing_id':c.component_id in missing,
                'suspicious_area_jump':bool(before is not None and (ratio<.5 or ratio>2)),
                'id_label_changed':registry[c.component_id]!=c.label})
            previous[c.component_id]=c.copy()
    summary={}
    for identifier,label in registry.items():
        data=[r for r in rows if r['component_id']==identifier]
        def mean(key):
            values=[r[key] for r in data if r[key] is not None]
            return float(np.mean(values)) if values else None
        summary[identifier]={'label':label,'empty_frames':sum(r['empty'] for r in data),
            'suspicious_area_jumps':sum(r['suspicious_area_jump'] for r in data),
            'missing_id_frames':sum(r['missing_id'] for r in data),
            'label_changes':sum(r['id_label_changed'] for r in data),'mean_adjacent_mask_iou':mean('adjacent_mask_iou'),
            'mean_centroid_step_px':mean('centroid_step_px'),'max_overlap_fraction':max(r['max_intercomponent_overlap_fraction'] for r in data),
            'min_initial_area_fraction':min(r['initial_area_fraction'] for r in data),
            'max_initial_area_fraction':max(r['initial_area_fraction'] for r in data)}
    return rows,summary


def comparison_video(paths,output):
    captures=[cv2.VideoCapture(str(p)) for p in paths]
    writer=None;count=0
    try:
        fps=captures[0].get(cv2.CAP_PROP_FPS)
        while True:
            decoded=[capture.read() for capture in captures]
            if not any(ok for ok,_ in decoded):break
            if not all(ok for ok,_ in decoded):raise ValueError('Comparison clips have different lengths')
            image=np.hstack([im for _,im in decoded])
            if writer is None:
                writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),fps,image.shape[1::-1])
                if not writer.isOpened():raise OSError('Cannot create MP4 comparison')
            writer.write(image);count+=1
    finally:
        for c in captures:c.release()
        if writer:writer.release()
    check=cv2.VideoCapture(str(output));decoded=0
    while check.read()[0]:decoded+=1
    check.release()
    if count!=120 or decoded!=count:raise ValueError('Comparison MP4 did not decode all 120 frames')
    return {'path':str(output.resolve()),'frames':count,'codec':'mp4v'}


def summarize(root=ROOT):
    table=[]
    for segment in SEGMENTS:
        for backend in BACKENDS:
            directory=root/segment/backend
            report=json.loads((directory/'summary.json').read_text())
            frames=DiskTrackingFrames(directory/'tracking_frames',report['context'])
            if not frames.complete or len(frames)!=120:raise ValueError('A benchmark is incomplete')
            rows,proxy=stability(frames)
            for row in rows:row['frame_index']+=report['start_frame']
            with (directory/'stability.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            write_json(directory/'stability.json',{'notice':'Temporal consistency only, not segmentation accuracy or identity validation','components':proxy})
            performance=report['performance'];tracking=report['tracking']
            table.append({'segment':segment,'backend':backend,'fps':performance['effective_tracking_fps'],
                'processing_seconds':performance['tracking_active_seconds'],'total_active_seconds':performance['total_active_seconds'],
                'model_loading_seconds':tracking.get('timings',{}).get('model_initialization_seconds'),
                'peak_process_rss_bytes':performance['peak_process_rss_bytes'],'accelerator_memory':tracking.get('memory'),
                'resolution':report['resolution'],'frame_count':120,'device':tracking['device'],
                'fallback':tracking.get('fallback_reason'),'all_four_nonempty':len(proxy)==4 and all(p['empty_frames']==0 for p in proxy.values()),
                'warning':'ID persistence is not semantic identity accuracy; inspect masks against RGB'})
        comparison_video([root/segment/backend/'tracking.mp4' for backend in BACKENDS],root/segment/'side_by_side.mp4')
    write_json(root/'comparison.json',{'measurements':table,'notice':'No ground-truth segmentation exists. Human/visual review is separate from consistency diagnostics.'})
    review=root/'researcher_review.md'
    if not review.exists():
        review.write_text('# Short researcher review\n\nFor each approach and segment, watch the video and rate each food good / acceptable / poor.\n\n'
            '| Approach / segment | Rice | Broccoli | Tofu | Chicken | Worst failure + source frame | Material study impact? | Correction needed? |\n'
            '|---|---|---|---|---|---|---|---|\n'+''.join(f'| {b} / {s} | | | | | | | |\n' for s in SEGMENTS for b in BACKENDS)+
            '\nReviewer: __________  Date: __________\n\nCheck drift onto other food/hands, missing regions, area explosions, recovery after occlusion and moved broccoli coverage. These are subjective ratings, not accuracy.\n')
    print(json.dumps(table,indent=2))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run','summarize'])
    parser.add_argument('--backend',choices=BACKENDS)
    parser.add_argument('--segment',choices=list(SEGMENTS),default='primary')
    parser.add_argument('--config',default='configs/lunch_sam2_study.yaml')
    parser.add_argument('--output',type=Path,default=ROOT)
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    if args.action=='summarize':summarize(args.output)
    elif args.action=='prepare':prepare(load_config(args.config),args.output)
    else:
        if not args.backend:parser.error('run requires --backend')
        run(args.backend,args.segment,load_config(args.config),args.output,args.force)


if __name__=='__main__':main()
