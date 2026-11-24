"""Fixed-ROI experiment using the existing CUTIE and full pipeline, no rescaling."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import yaml

from src.benchmarking.common import file_hash,write_json
from src.tracking_performance import active_time
from src.tracking_roi import FixedTrackingROI
from . import profile_cutie
from .cutie_timing import tracker_factory
from .profile_cutie_read import nested_factory
from .sweep_cutie_resolution import manifest


def roi_manifest(path):
    doc=manifest(path)
    return doc


def worker(args):
    doc=roi_manifest(args.manifest);roi=doc['configurations'][args.roi]
    output=args.output.resolve()/args.stage/args.roi
    directory=output/args.role/args.mode/f'rep_{args.rep:02d}'
    if (directory/'roi.json').exists():print('Retained:',directory);return
    if (directory/'measurement.json').exists():raise ValueError('Incomplete run: use a new output/repetition')
    capture={} if args.stage in {'profile','corrections'} else None
    original_settings=profile_cutie.settings
    def settings(p,role):
        config,sequence=original_settings(p,role)
        config['tracking']['cutie_experiment']['roi']=roi
        if args.stage=='corrections':config['tracking']['cutie_experiment']['correction']=dict(doc['correction'])
        return config,sequence
    def factory(probe,masks,detailed):
        base=nested_factory(probe,masks,True) if detailed else tracker_factory(probe,masks,False)
        class Captured(base):
            def initialize(self,frame,components):
                super().initialize(frame,components)
                if capture is not None:capture[0]=np.stack([np.packbits(c.mask.reshape(-1)) for c in components])
            def _forward(self,frame,channels=None):
                result=super()._forward(frame,channels)
                if capture is not None:capture[frame.index]=np.stack([np.packbits(c.mask.reshape(-1)) for c in result])
                return result
        return Captured
    p=argparse.Namespace(config=doc['profile_config'],video=None,frames=None,output=output,role=args.role,
        mode=args.mode,rep=args.rep,warmup=20,verify=False,normal=False,detail=args.stage=='profile')
    with patch.object(profile_cutie,'settings',settings),patch.object(profile_cutie,'tracker_factory',factory):
        result=profile_cutie.run_worker(p)
    reference=json.loads((Path(doc['reference'][args.role])/'summary.json').read_text())
    assert result['runtime_config']==reference['tracking']['runtime_config']
    assert result['runtime_config']['max_internal_size']==-1
    local=FixedTrackingROI.from_config(roi,(640,360))
    shape=[local.width,local.height] if local else [360,640]
    assert result['tracker_metadata']['input_shape_wh']==shape
    assert result['tracker_metadata']['internal_shape_wh']==[((s+15)//16)*16 for s in shape]
    sensory=next(iter(result['tracker_metadata']['memory_samples'][0]['sensory_shapes'].values()))
    assert [sensory[-1]*16,sensory[-2]*16]==result['tracker_metadata']['internal_shape_wh']
    if capture is not None:
        assert set(capture)==set(range(120))
        np.savez_compressed(directory/'masks.npz',masks=np.stack([capture[i] for i in range(120)]),shape=np.array([640,360]))
    corrections=result['tracker_metadata']['corrections']
    if args.stage=='corrections':
        assert len(corrections)==1 and corrections[0]['source_frame']==820
        before=sum(corrections[0]['permanent_before'].values());after=sum(corrections[0]['permanent_after'].values())
        final=sum(result['tracker_metadata']['memory_samples'][-1]['permanent_token_endpoints'].values())
        assert after>before and after==final
    write_json(directory/'roi.json',dict(roi_name=args.roi,roi=roi,stage=args.stage,input_wh=shape,
        encoder_wh=result['tracker_metadata']['internal_shape_wh'],scale=1,max_internal_size=-1,
        output_coordinates='full 360x640 tracking-view frame; existing source resize unchanged',
        configuration_identical_to_accepted_baseline=True,corrections=corrections,
        implementation={str(p):file_hash(p) for p in [Path(__file__),Path('src/tracking_roi.py'),Path('src/cutie_tracking_experiment.py')]}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=Path('benchmarks/cutie_roi.yaml'))
    parser.add_argument('--output',type=Path,default=Path('results/cutie_roi'))
    parser.add_argument('--stage',choices=['profile','final','corrections'],default='profile')
    parser.add_argument('--rois',nargs='+',help='Fixed configured names; default all')
    parser.add_argument('--seed',type=int,default=20261124)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--roi',default='full')
    parser.add_argument('--role',choices=['primary','difficult'],default='primary')
    parser.add_argument('--mode',choices=profile_cutie.MODES,default='model-only')
    parser.add_argument('--rep',type=int,default=1)
    args=parser.parse_args()
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')!='0':parser.error('Launch with PYTORCH_ENABLE_MPS_FALLBACK=0')
    if args.worker:worker(args);return
    doc=roi_manifest(args.manifest);names=args.rois or list(doc['configurations'])
    if any(name not in doc['configurations'] for name in names):parser.error('Unknown configured ROI')
    args.output.mkdir(parents=True,exist_ok=True)
    reps=3 if args.stage=='final' else 1
    roles=['difficult'] if args.stage=='corrections' else ['primary','difficult']
    modes=profile_cutie.MODES if args.stage=='final' else ['model-only']
    rng=random.Random(args.seed);jobs=[]
    for rep in range(1,reps+1):
        block=[(roi,role,mode,rep) for roi in names for role in roles for mode in modes]
        rng.shuffle(block);jobs+=block
    fp=dict(source_sha256=file_hash(__file__),adapter_sha256=file_hash('src/cutie_tracking_experiment.py'),
            coordinates_sha256=file_hash('src/tracking_roi.py'),manifest_sha256=file_hash(args.manifest),jobs=jobs)
    saved=args.output/f'{args.stage}_order.json'
    if saved.exists() and json.loads(saved.read_text())!=fp:parser.error('Output has different code/settings; choose a new root')
    write_json(saved,fp);started=active_time()
    for roi,role,mode,rep in jobs:
        directory=args.output/args.stage/roi/role/mode/f'rep_{rep:02d}'
        if (directory/'roi.json').exists():print('Retained:',directory,flush=True);continue
        directory.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,'-m','benchmarks.benchmark_cutie_roi','--worker','--stage',args.stage,'--roi',roi,
             '--role',role,'--mode',mode,'--rep',str(rep),'--manifest',str(args.manifest.resolve()),'--output',str(args.output.resolve())]
        print(f'Start {args.stage}: {roi}, {role}, {mode}, repetition {rep}',flush=True)
        with (directory/'runtime.log').open('w') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError(f'Inspect failed worker: {directory/"runtime.log"}')
        result=json.loads((directory/'measurement.json').read_text())
        print(f"Done: {result['total']['effective_fps']:.3f} FPS",flush=True)
    write_json(args.output/f'{args.stage}_runtime.json',dict(active_seconds=active_time()-started,physical_runs=len(jobs)))
    print('Stage complete:',args.stage,flush=True)


if __name__=='__main__':main()
