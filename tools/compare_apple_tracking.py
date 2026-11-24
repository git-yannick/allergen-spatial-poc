"""Exactly SAM2 MPS, EdgeTAM MPS/CoreML and EfficientTAM ONNX; isolated evaluation."""
import argparse
import csv
import json
import logging
from pathlib import Path
import shutil
import traceback
from unittest.mock import patch

from src.benchmarking.common import file_hash,write_json
from src.config import load_config
from src.continuous_tracking import run_continuous_tracking
from src.experimental_tracking import PreparedTrackingSource
from src.tracking_performance import active_time
from src.benchmarking.real_video import DiskTrackingFrames
from tools.compare_lightweight_tracking import stability,comparison_video

ROOT=Path('results/apple_tracking_comparison')
INPUTS=Path('results/lightweight_comparison/inputs')
REFERENCE=Path('results/lightweight_comparison')
SEGMENTS={'primary':0,'difficult':740}
BACKENDS=('sam2_mps','edgetam_mps','edgetam_coreml','efficienttam_onnx')
INITIAL='results/real_videos/lunch_IMG_2807/reviewed/initial_tracking_masks'
CACHED='results/real_videos/lunch_IMG_2807/sam2_optimized'


def baseline(segment,root=ROOT):
    directory=root/segment/'sam2_mps';directory.mkdir(parents=True,exist_ok=True)
    original=REFERENCE/segment/'sam2_mps'
    report=json.loads((original/'summary.json').read_text())
    report['benchmark_reuse']={'cached_outputs':True,'new_inference':False,
        'original_measurement':str((original/'summary.json').resolve()),
        'original_measurement_sha256':file_hash(original/'summary.json'),
        'notice':'FPS/time/memory are the original uncached reference measurement; replay is not timed as inference'}
    report['tracking_cache_reference']=str((original/'tracking_frames').resolve())
    report['rendering']['video']=str((directory/'tracking.mp4').resolve())
    report['performance_scope']='Original uncached reference measurement; no current inference timing'
    report['new_tracking_inference_run']=False
    report['current_run_tracking_seconds']=0.
    write_json(directory/'summary.json',report)
    shutil.copyfile(original/'tracking.mp4',directory/'tracking.mp4')
    return report


def run(backend,segment,root=ROOT,force=False):
    if backend=='sam2_mps':return baseline(segment,root)
    directory=root/segment/backend;directory.mkdir(parents=True,exist_ok=True)
    if (directory/'summary.json').exists() and not force:
        print('Existing measurement; no inference:',directory)
        return json.loads((directory/'summary.json').read_text())
    config=load_config('configs/lunch_sam2_study.yaml')
    models=json.loads(Path('.cache/apple_tracking_eval/models.json').read_text())
    settings={'revision':models[backend]['revision'],'adapter_sha256':file_hash(Path('src/apple_tracking_backends.py'))}
    if backend=='edgetam_mps':
        from src.apple_tracking_backends import EdgeTAMMPS
        factory=EdgeTAMMPS
        settings['model_directory']=str(Path('.cache/apple_tracking_eval/edgetam_mps/path.txt').read_text()).strip()
    elif backend=='efficienttam_onnx':
        from src.apple_tracking_backends import EfficientTAMONNX
        factory=EfficientTAMONNX
        settings['model_directory']=Path('.cache/apple_tracking_eval/efficienttam_onnx/path.txt').read_text().strip()
        profiles=(directory/'profiles').resolve();profiles.mkdir(exist_ok=True)
        settings['profile_directory']=str(profiles)
    elif backend=='edgetam_coreml':
        from src.coreml_tracking_backend import EdgeTAMCoreML
        factory=EdgeTAMCoreML
        settings['model_directory']=str(Path('.cache/apple_tracking_eval/edgetam_coreml/materialized').resolve())
        settings['adapter_sha256']=file_hash(Path('src/coreml_tracking_backend.py'))
        settings['runtime_audit']=str((directory/'runtime_audit.json').resolve())
        status=directory/'status.json'
        if status.exists():status.rename(directory/'superseded_early_stop.json')
    else:raise ValueError('Backend adapter is not configured yet')
    config['tracking']['backend']=backend;config['tracking']['experimental']=settings
    class ExactSource(PreparedTrackingSource):input_directory=INPUTS/segment
    started=active_time()
    try:
        with patch('src.continuous_tracking.TrackingSource',ExactSource):
            report=run_continuous_tracking(config,INITIAL if segment=='primary' else None,directory,120,force,
                tracker_factory=factory,start_frame=SEGMENTS[segment],initial_state_from=CACHED if segment=='difficult' else None)
        report['benchmark_reuse']={'cached_outputs':False,'new_inference':True}
        failure=directory/'failure.json'
        if failure.exists():
            report['prior_failed_attempt']=json.loads(failure.read_text())
            failure.rename(directory/'prior_failed_attempt.json')
        write_json(directory/'summary.json',report)
        print(json.dumps({'backend':backend,'segment':segment,'performance':report['performance'],'tracking':report['tracking']},indent=2))
        return report
    except Exception as exc:
        failure={'status':'blocked','backend':backend,'segment':segment,'error_type':type(exc).__name__,
                 'error':str(exc),'active_seconds_until_failure':active_time()-started,'traceback':traceback.format_exc(),
                 'fallback_occurred':False,'new_inference_attempted':True,'revision':models[backend]['revision']}
        write_json(directory/'failure.json',failure)
        raise


def summarize(root=ROOT):
    import cv2
    table=[]
    for segment in SEGMENTS:
        paths=[];reference=None
        for backend in BACKENDS:
            directory=root/segment/backend
            status=directory/'status.json'
            if status.exists() and not (directory/'summary.json').exists():
                table.append({'segment':segment,'backend':backend,**json.loads(status.read_text())});continue
            report=json.loads((directory/'summary.json').read_text())
            frames=DiskTrackingFrames(Path(report.get('tracking_cache_reference',directory/'tracking_frames')),report['context'])
            if not frames.complete or len(frames)!=120:raise ValueError(f'Incomplete benchmark: {directory}')
            if reference is None:reference=report['context']
            if (report['context']['initialization']!=reference['initialization'] or
                    report['context']['source_sha256']!=reference['source_sha256']):
                raise ValueError('Benchmark initialization or source hashes do not match')
            rows,proxy=stability(frames)
            detail={}
            for index in frames:
                for c in frames[index]:
                    count,labels,stats,centers=cv2.connectedComponentsWithStats(c.mask.astype('uint8'),8)
                    areas=sorted((int(s[4]) for s in stats[1:] if s[4]>=20),reverse=True)
                    detail[(index,c.component_id)]={'region_count_ge_20px':len(areas),
                        'largest_region_fraction':areas[0]/max(c.area,1) if areas else 0.}
            for row in rows:
                row.update(detail.get((row['frame_index'],row['component_id']),{}))
                row['frame_index']+=report['start_frame']
            with (directory/'stability.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            write_json(directory/'stability.json',{'notice':'Stability diagnostics only, not ground-truth accuracy or semantic identity proof','components':proxy})
            p=report['performance'];t=report['tracking']
            table.append({'status':'ok','segment':segment,'backend':backend,'fps':p['effective_tracking_fps'],
                'model_load_seconds':t.get('timings',{}).get('model_initialization_seconds'),
                'active_propagation_seconds':t.get('timings',{}).get('propagation_seconds'),
                'active_processing_seconds':p['tracking_active_seconds'],'total_active_seconds':p['total_active_seconds'],
                'peak_process_rss_bytes':p['peak_process_rss_bytes'],'memory':t.get('memory'),
                'device':t['device'],'fallback':t.get('fallback_reason'),'whole_backend_fallback':t.get('whole_backend_fallback',False),
                'all_four_nonempty':len(proxy)==4 and all(v['empty_frames']==0 for v in proxy.values()),
                'resolution':report['resolution'],'frames':report['processed_frames'],'source_range':[report['start_frame'],report['end_frame']],
                'cached_outputs':report['benchmark_reuse']['cached_outputs'],
                'timing_notice':'Original uncached baseline timing reused' if backend=='sam2_mps' else 'New inference; profiler enabled for ONNX'})
            paths.append(directory/'tracking.mp4')
        if segment=='difficult':comparison_video(paths,root/segment/'side_by_side.mp4')
    write_json(root/'comparison.json',{'measurements':table,
        'notice':'Semantic quality requires visual review; unsuccessful runtime attempts have no measured FPS.'})
    checklist=root/'researcher_review.md'
    if not checklist.exists():
        checklist.write_text('# Researcher review\n\nRate GOOD / ACCEPTABLE / POOR against RGB; do not infer identity from a nonempty ID.\n\n'
            '| Clip / backend | Rice | Broccoli | Tofu | Fried chicken | Worst failure / source frame | Material harm to Condition B? |\n'
            '|---|---|---|---|---|---|---|\n'+''.join(f'| {s} / {b} | | | | | | |\n' for s in SEGMENTS for b in BACKENDS)+
            '\nAssign ratings only to completed native inference runs.\n\nReviewer: ______ Date: ______\n')
    print(json.dumps(table,indent=2))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend',choices=BACKENDS)
    parser.add_argument('--summarize',action='store_true',help='Cached diagnostics and one difficult comparison video; no inference')
    parser.add_argument('--segment',choices=SEGMENTS,default='primary')
    parser.add_argument('--output',type=Path,default=ROOT)
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO,format='%(levelname)s %(message)s')
    if args.summarize:summarize(args.output)
    elif args.backend:run(args.backend,args.segment,args.output,args.force)
    else:parser.error('Specify --backend or --summarize')


if __name__=='__main__':main()
