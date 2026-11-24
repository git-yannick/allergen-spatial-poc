"""Fixed B_10 + native upstream resizing. Reuses all existing inference/timers."""
import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from src.benchmarking.common import file_hash, write_json
from src.tracking_performance import active_time
from . import profile_cutie
from .sweep_cutie_resolution import geometry, manifest, resolution_factory


def worker(args):
    doc=manifest(args.manifest); variant=doc['configurations'][args.variant]
    roi=variant['roi']; size=variant['max_internal_size']
    assert size in {-1,352,336,320,304,288}
    output=args.output.resolve()/args.stage/args.variant
    directory=output/args.role/args.mode/f'rep_{args.rep:02d}'
    capture={} if args.mode=='model-only' else None
    original=profile_cutie.settings
    def configured(p,role):
        config,sequence=original(p,role)
        config['tracking']['cutie_experiment']['roi']=roi
        if args.stage=='corrections':config['tracking']['cutie_experiment']['correction']=dict(doc['correction'])
        return config,sequence
    factory=lambda probe,masks,detailed:resolution_factory(probe,masks,detailed,size,capture)
    p=argparse.Namespace(config=doc['profile_config'],video=None,frames=None,output=output,role=args.role,
        mode=args.mode,rep=args.rep,warmup=20,verify=False,normal=False,detail=args.stage=='screening')
    with patch.object(profile_cutie,'settings',configured),patch.object(profile_cutie,'tracker_factory',factory):
        result=profile_cutie.run_worker(p)
    meta=result['tracker_metadata']; expected=geometry(roi['width'],roi['height'],size)
    assert meta['input_shape_wh']==[roi['width'],roi['height']]
    assert meta['internal_shape_wh']==expected['padded_wh']
    left,right,top,bottom=meta['padding']
    actual=[meta['internal_shape_wh'][0]-left-right,meta['internal_shape_wh'][1]-top-bottom]
    assert actual==expected['resized_wh']
    sensory=next(iter(meta['memory_samples'][0]['sensory_shapes'].values()))
    assert [sensory[-1]*16,sensory[-2]*16]==expected['padded_wh']
    baseline_path=(args.manifest.resolve().parent/doc['native_runtime_reference']).resolve()
    reference=json.loads(baseline_path.read_text())['tracking']['runtime_config']
    cfg=dict(result['runtime_config']);cfg.pop('max_internal_size')
    native=dict(reference);native.pop('max_internal_size')
    assert cfg==native,'An unrelated CUTIE setting changed'
    if capture is not None:
        assert set(capture)==set(range(120))
        np.savez_compressed(directory/'masks.npz',masks=np.stack([capture[i] for i in range(120)]),shape=np.array([640,360]))
    corrections=meta['corrections']
    if args.stage=='corrections':
        assert len(corrections)==1 and corrections[0]['source_frame']==820
        before=sum(corrections[0]['permanent_before'].values());after=sum(corrections[0]['permanent_after'].values())
        final=sum(meta['memory_samples'][-1]['permanent_token_endpoints'].values())
        assert after>before and after==final
    assert meta['sequence_steps']==120 and set(meta['object_id_map'].values())=={1,2,3,4}
    write_json(directory/'proof.json',dict(stage=args.stage,variant=args.variant,roi=roi,max_internal_size=size,
        actual_unpadded_wh=actual,actual_encoder_wh=meta['internal_shape_wh'],padding=meta['padding'],
        output_shape_hw=[640,360],corrections=corrections,configuration_identical_except_max_internal_size=True,
        mask_capture='After model-only timer; full pipeline uses its original disk cache',
        inference_implementation='Unchanged CutieSmallTracker + existing resolution_factory + official InferenceCore.step'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('benchmarks/cutie_roi_resolution.yaml'))
    p.add_argument('--output',type=Path,default=Path('results/cutie_roi_resolution'))
    p.add_argument('--stage',choices=['screening','final','corrections'],default='screening')
    p.add_argument('--variants',nargs='+')
    p.add_argument('--seed',type=int,default=20261125)
    p.add_argument('--worker',action='store_true');p.add_argument('--variant')
    p.add_argument('--role',choices=['primary','difficult'],default='primary')
    p.add_argument('--mode',choices=profile_cutie.MODES,default='model-only');p.add_argument('--rep',type=int,default=1)
    args=p.parse_args()
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')!='0':p.error('Launch with PYTORCH_ENABLE_MPS_FALLBACK=0')
    if args.worker:worker(args);return
    doc=manifest(args.manifest)
    names=args.variants or [n for n in doc['configurations'] if n!='C_native']
    if any(n not in doc['configurations'] for n in names):p.error('Unknown variant')
    reps=2 if args.stage=='screening' else 3 if args.stage=='final' else 1
    roles=['difficult'] if args.stage=='corrections' else ['primary','difficult']
    modes=profile_cutie.MODES if args.stage=='final' else ['model-only']
    rng=random.Random(args.seed);jobs=[]
    for rep in range(1,reps+1):
        block=[(name,role,mode,rep) for name in names for role in roles for mode in modes]
        rng.shuffle(block);jobs+=block
    args.output.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),args.manifest,Path('src/cutie_tracking_experiment.py'),Path('src/tracking_roi.py'),
           Path('benchmarks/profile_cutie.py'),Path('benchmarks/cutie_timing.py'),Path('benchmarks/sweep_cutie_resolution.py'),Path('benchmarks/profile_cutie_read.py')]
    fingerprint=dict(seed=args.seed,jobs=jobs,sha256={str(f):file_hash(f) for f in files})
    order=args.output/f'{args.stage}_order.json'
    if order.exists() and json.loads(order.read_text())!=fingerprint:p.error('Different code/settings; use a new output root')
    write_json(order,fingerprint);started=active_time();physical=0
    for name,role,mode,rep in jobs:
        directory=args.output/args.stage/name/role/mode/f'rep_{rep:02d}'
        if (directory/'proof.json').exists():print('Retained:',directory,flush=True);continue
        if (directory/'measurement.json').exists():raise ValueError('Incomplete run: choose a fresh root')
        directory.mkdir(parents=True,exist_ok=True)
        cmd=[sys.executable,'-m','benchmarks.benchmark_cutie_roi_resolution','--worker','--stage',args.stage,
             '--variant',name,'--role',role,'--mode',mode,'--rep',str(rep),
             '--manifest',str(args.manifest.resolve()),'--output',str(args.output.resolve())]
        print(f'Start {args.stage}: {name} {role} {mode} rep {rep}',flush=True)
        with (directory/'runtime.log').open('w') as stream:r=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
        if r.returncode:raise RuntimeError(f'Worker failed: {directory/"runtime.log"}')
        physical+=1;measurement=json.loads((directory/'measurement.json').read_text())
        print(f"Done: {measurement['total']['effective_fps']:.3f} FPS",flush=True)
    write_json(args.output/f'{args.stage}_runtime.json',dict(active_seconds=active_time()-started,new_physical_runs=physical))
    print('Stage complete:',args.stage,flush=True)


if __name__=='__main__':main()
