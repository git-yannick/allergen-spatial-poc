"""Benchmark-only native CUTIE max_internal_size sweep; no production edits."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import yaml

from src.benchmarking.common import file_hash, write_json
from src.tracking_performance import active_time
from . import profile_cutie
from .cutie_timing import tracker_factory
from .profile_cutie_read import nested_factory

REQUESTED = [480, 448, 416, 384, 352, 320]


def geometry(width, height, limit):
    """Audit only: the real resize remains solely in official InferenceCore.step."""
    short = min(width, height)
    if limit > 0 and short > limit:
        width, height = int(width/short*limit), int(height/short*limit)
    return {'resized_wh': [width, height],
            'padded_wh': [((width+15)//16)*16, ((height+15)//16)*16]}


def label(size):
    return 'baseline' if size == -1 else str(size)


def manifest(path):
    path = path.resolve()
    doc = yaml.safe_load(path.read_text())
    doc['profile_config'] = (path.parent/doc['profile_config']).resolve()
    for key in ('mask', 'cached_predictions'):
        doc['correction'][key] = str((path.parent/doc['correction'][key]).resolve())
    doc['reference'] = {k:str((path.parent/v).resolve()) for k,v in doc['reference'].items()}
    return doc


def baseline_info(doc):
    reference = json.loads((Path(doc['reference']['primary'])/'summary.json').read_text())
    size = reference['tracking']['runtime_config']['max_internal_size']
    width, height = reference['resolution']
    short = min(width, height)
    effective = min(size, short) if size > 0 else short
    candidates = [s for s in REQUESTED if s < effective]
    return dict(exact_max_internal_size=size, external_wh=[width,height], effective_short_side=effective,
                candidates=candidates, excluded_no_reduction=[s for s in REQUESTED if s>=effective],
                semantics='Positive cap limits the shorter side, only when input exceeds it; -1 disables resize',
                geometry={str(s):geometry(width,height,s) for s in [size]+REQUESTED})


def resolution_factory(probe, masks, detailed, size, capture):
    base = nested_factory(probe, masks, detailed) if detailed else tracker_factory(probe, masks, False)

    class SizedCutie(base):
        def initialize(self, frame, components):
            super().initialize(frame, components)
            if capture is not None:
                # Match the existing pipeline's reviewed/cached frame-zero display.
                capture[0] = np.stack([np.packbits(c.mask.reshape(-1)) for c in components])

        def _forward(self, frame, channels=None):
            if not hasattr(self, '_resolution_hooks'):
                # Original initialization/checkpoint/configuration code already ran.
                # Only this documented inference parameter changes before step zero.
                self.processor.max_internal_size = size
                self.processor.cfg.max_internal_size = size
                self.runtime_config['max_internal_size'] = size
                self._resolution_hooks = ExitStack()
                original = self.model.encode_image
                self.actual_internal_wh = None
                def encoded(image):
                    if self.actual_internal_wh is None:
                        self.actual_internal_wh = list(image.shape[-2:][::-1])
                    return original(image)
                self._resolution_hooks.enter_context(patch.object(self.model, 'encode_image', encoded))
            result = super()._forward(frame, channels)
            if capture is not None:
                # Outside model-only frame timers; packed CPU masks never enter MPS.
                capture[frame.index] = np.stack([np.packbits(c.mask.reshape(-1)) for c in result])
            return result

        def metadata(self):
            data = super().metadata()
            data['internal_shape_wh'] = self.actual_internal_wh
            data['padding'] = list(self.processor.pad)
            data['max_internal_size'] = size
            data['resolution_sweep'] = 'Only max_internal_size differs; native upstream resizing and output restoration'
            return data

        def close(self):
            try:
                return super().close()
            finally:
                if hasattr(self, '_resolution_hooks'):
                    self._resolution_hooks.close()

    return SizedCutie


def worker(args):
    doc = manifest(args.manifest)
    info = baseline_info(doc)
    size = args.max_internal_size
    if size != info['exact_max_internal_size'] and not 0 < size <= info['effective_short_side']:
        raise ValueError(f'Only reductions below the {info["effective_short_side"]}-pixel shorter side are eligible')
    output = args.output.resolve()/args.stage/('size_'+label(size))
    directory = output/args.role/args.mode/f'rep_{args.rep:02d}'
    if (directory/'sweep.json').exists():
        print('Retained complete sweep run:', directory); return
    if (directory/'measurement.json').exists():
        raise ValueError('Incomplete sweep metadata; choose a new repetition/output rather than overwrite')
    capture = {} if args.stage in {'screening','corrections'} else None
    original_settings = profile_cutie.settings
    def configured(profile_args, role):
        config, sequence = original_settings(profile_args, role)
        config['tracking']['cutie_experiment']['max_internal_size'] = size
        if args.stage == 'corrections':
            config['tracking']['cutie_experiment']['correction'] = dict(doc['correction'])
        return config, sequence
    factory = lambda probe,masks,detailed: resolution_factory(probe,masks,detailed,size,capture)
    run_args = argparse.Namespace(config=doc['profile_config'], video=None, frames=None, output=output,
        role=args.role, mode=args.mode, rep=args.rep, warmup=20, verify=False, normal=False,
        detail=args.stage=='screening')
    with patch.object(profile_cutie,'settings',configured), patch.object(profile_cutie,'tracker_factory',factory):
        result = profile_cutie.run_worker(run_args)
    expected = geometry(*result['resolution_wh'], size)
    assert result['tracker_metadata']['internal_shape_wh'] == expected['padded_wh']
    if capture is not None:
        assert set(capture) == set(range(120))
        np.savez_compressed(directory/'masks.npz', masks=np.stack([capture[i] for i in range(120)]),
                            shape=np.array([640,360]), labels=np.array(['rice','broccoli','tofu','fried chicken']))
    cfg = dict(result['runtime_config']); cfg.pop('max_internal_size')
    baseline = json.loads((Path(doc['reference'][args.role])/'summary.json').read_text())
    expected_cfg = dict(baseline['tracking']['runtime_config']); expected_cfg.pop('max_internal_size')
    assert cfg == expected_cfg, 'An unrelated CUTIE setting changed'
    correction = result['tracker_metadata']['corrections']
    if args.stage=='corrections':
        assert len(correction)==1 and correction[0]['source_frame']==820
        before = sum(correction[0]['permanent_before'].values())
        after = sum(correction[0]['permanent_after'].values())
        final = sum(result['tracker_metadata']['memory_samples'][-1]['permanent_token_endpoints'].values())
        assert after>before and final==after
    proof = dict(stage=args.stage, max_internal_size=size, geometry=expected,
        corrected=args.stage=='corrections', source_sha256=result['source_sha256'],
        runtime_configuration_identical_except_max_internal_size=True,
        correction=correction, masks_timer_policy='Packing outside model-only timer; no extra full-pipeline capture',
        implementation={str(p):file_hash(p) for p in [Path(__file__),Path('src/cutie_tracking_experiment.py')]})
    write_json(directory/'sweep.json',proof)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=Path('benchmarks/cutie_resolution.yaml'))
    parser.add_argument('--output',type=Path,default=Path('results/cutie_resolution'))
    parser.add_argument('--stage',choices=['screening','final','corrections'],default='screening')
    parser.add_argument('--max-internal-size',type=int,help='Single benchmark-only native CUTIE shorter-side cap; -1 is unchanged baseline')
    parser.add_argument('--sizes',nargs='+',type=int,help='Explicit sweep, default unchanged baseline and eligible reductions')
    parser.add_argument('--seed',type=int,default=20261123)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--role',choices=['primary','difficult'],default='primary')
    parser.add_argument('--mode',choices=profile_cutie.MODES,default='model-only')
    parser.add_argument('--rep',type=int,default=1)
    args=parser.parse_args()
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')!='0':
        parser.error('Launch with PYTORCH_ENABLE_MPS_FALLBACK=0')
    if args.worker:
        if args.max_internal_size is None: parser.error('Worker requires --max-internal-size')
        worker(args);return
    doc=manifest(args.manifest);info=baseline_info(doc)
    sizes=args.sizes or ([args.max_internal_size] if args.max_internal_size is not None else [info['exact_max_internal_size']]+info['candidates'])
    args.output.mkdir(parents=True,exist_ok=True)
    write_json(args.output/'baseline_geometry.json',info)
    reps=2 if args.stage=='screening' else 3 if args.stage=='final' else 1
    roles=['difficult'] if args.stage=='corrections' else ['primary','difficult']
    modes=profile_cutie.MODES if args.stage=='final' else ['model-only']
    jobs=[]
    rng=random.Random(args.seed)
    for rep in range(1,reps+1):
        block=[(size,role,mode,rep) for size in sizes for role in roles for mode in modes]
        rng.shuffle(block); jobs+=block
    fingerprint=dict(stage=args.stage,sizes=sizes,seed=args.seed,
        manifest_sha256=file_hash(args.manifest),implementation_sha256=file_hash(__file__))
    order=args.output/f'{args.stage}_order.json'
    if order.exists() and json.loads(order.read_text())['fingerprint']!=fingerprint:
        parser.error('Existing stage uses different code/inputs/settings; choose a new output')
    write_json(order,dict(fingerprint=fingerprint,jobs=jobs,
        role_alias={'broccoli_stress':'difficult; exact same 740–859 frames and initialization, no independent duplicate inference'}))
    started=active_time()
    for size,role,mode,rep in jobs:
        directory=args.output/args.stage/('size_'+label(size))/role/mode/f'rep_{rep:02d}'
        if (directory/'sweep.json').exists():
            print('Retained:',directory,flush=True);continue
        directory.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,'-m','benchmarks.sweep_cutie_resolution','--worker','--stage',args.stage,
            '--max-internal-size',str(size),'--role',role,'--mode',mode,'--rep',str(rep),
            '--manifest',str(args.manifest.resolve()),'--output',str(args.output.resolve())]
        print(f'Start {args.stage}: size={size}, {role}, {mode}, repetition={rep}',flush=True)
        with (directory/'runtime.log').open('w') as stream:
            done=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
        if done.returncode: raise RuntimeError(f'Worker failed; inspect {directory/"runtime.log"}')
        result=json.loads((directory/'measurement.json').read_text())
        print(f"Done: {result['total']['effective_fps']:.3f} FPS",flush=True)
    write_json(args.output/f'{args.stage}_runtime.json',dict(total_active_seconds=active_time()-started,physical_runs=len(jobs)))
    print('Stage complete:',args.stage,flush=True)


if __name__=='__main__':
    main()
