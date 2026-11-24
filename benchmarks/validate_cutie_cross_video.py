"""One zero-intervention full pass per held-out meal; frozen accepted CUTIE."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import yaml

from src.benchmarking.common import file_hash, write_json
from src import cutie_tracking_experiment
from src.tracking_review import accept_review
from . import profile_cutie
from .prepare_cutie_cross_video import b10_roi
from .sweep_cutie_resolution import geometry, resolution_factory

ORIGINAL_CHANNELS=cutie_tracking_experiment.full_mask_channels


def validation_channels(components):
    """Lift only the old benchmark's four-item input restriction, not CUTIE logic.

    Four-object inputs delegate to the existing helper unchanged. The same
    sorting/checks/stack operation supplies 3/5/6 channels to the official API.
    This patch is scoped to validation workers; production files stay untouched.
    """
    if len(components)==4:return ORIGINAL_CHANNELS(components)
    ordered=sorted(components,key=lambda c:c.component_id)
    if not ordered or any(not c.mask.any() for c in ordered):raise ValueError('Nonempty reviewed masks required')
    if len({c.component_id for c in ordered})!=len(ordered) or len({c.mask.shape for c in ordered})!=1:
        raise ValueError('Reviewed IDs/geometry are invalid')
    return ordered,np.stack([c.mask for c in ordered]).astype(np.float32)


def reviewed_setup(root,name,case):
    directory=root/name/'setup';review=json.loads((directory/'review.json').read_text())
    if review.get('accepted') is not True or not review.get('researcher_confirmation'):
        raise ValueError(f'Researcher initialization review pending: {directory/"initialization_review.png"}; no tracking run')
    inspection=json.loads((directory/'inspection.json').read_text())
    if review['source_video_sha256']!=inspection['source_sha256']:raise ValueError('Review source changed')
    if file_hash(directory/'initial_frame.png')!=review['initialization_rgb_sha256']:raise ValueError('Reviewed RGB changed')
    expected=b10_roi(case['base_workspace_xywh'],inspection['tracking_wh'][::-1])
    if review['roi']!=expected:raise ValueError('Fixed setup ROI differs from the frozen B_10 margin policy')
    hashes=review.get('reviewed_mask_sha256',{})
    paths=list((directory/'proposals').glob('instance_*.png'))
    if len(paths)!=case['objects'] or set(hashes)!={p.name for p in paths}:raise ValueError('Reviewed mask set incomplete')
    if any(file_hash(p)!=hashes[p.name] for p in paths):raise ValueError('Masks changed since researcher review')
    return directory,review,inspection


def worker(args):
    doc=yaml.safe_load(args.manifest.read_text());case=doc['videos'][args.video]
    assert doc['max_internal_size']==288 and doc['roi_margin_fraction']==.10 and doc['warmup_frames']==20
    directory,review,inspection=reviewed_setup(args.output,args.video,case)
    path=args.video_dir/f'{args.video}.MOV'
    if file_hash(path)!=inspection['source_sha256']:raise ValueError('Original validation video changed')
    output=args.output/args.video/'full-pipeline/rep_01'
    if (output/'validation.json').exists():print('Completed run retained; no new inference:',output);return
    original_settings=profile_cutie.settings
    def configured(p,role):
        config,sequence=original_settings(p,'primary')
        config['video']=str(path.resolve());config['food_labels']=[c['label'] for c in case['components']]
        config['tracking']['cutie_experiment']['roi']=review['roi']
        initial=directory/'accepted_initialization'
        if not (initial/'index.json').exists():accept_review(directory/'review.json',config,directory)
        sequence.update(video=config['video'],start_frame=0,frames=inspection['frame_count'],
            initial_masks=str(initial.resolve()),initial_state_from=None,cached_reference=None)
        return config,sequence
    def factory(probe,masks,detailed):
        base=resolution_factory(probe,masks,False,288,None)
        class HeldOut(base):
            def initialize(self,frame,components):
                if len(components)!=case['objects']:raise ValueError('Reviewed semantic object count changed')
                super().initialize(frame,components)
            def metadata(self):
                data=super().metadata()
                data['initial_mask_api']=f'{len(self.templates)} full mask channels, idx_mask=False'
                data['final_object_ids']=list(self.processor.object_manager.all_obj_ids)
                data['final_permanent_token_endpoints']=dict(self.processor.memory.work_mem.perm_end_pt)
                data['initialization_review_sha256']=file_hash(directory/'review.json')
                data['validation_input_adapter']='Only input cardinality check lifted; existing sorting and float32 full-channel stack; inference unchanged'
                return data
        return HeldOut
    profile_path=(args.manifest.parent/doc['accepted_profile']).resolve()
    p=argparse.Namespace(config=profile_path,video=None,frames=None,output=args.output,role=args.video,
        mode='full-pipeline',rep=1,warmup=20,verify=False,normal=False,detail=False)
    if (output/'measurement.json').exists():
        # A completed full measurement can be finalized after a postprocessing
        # interruption without repeating any model inference.
        r=json.loads((output/'measurement.json').read_text())
        print('Finalizing completed measurement; no inference rerun:',output,flush=True)
    else:
        with patch.object(profile_cutie,'settings',configured),patch.object(profile_cutie,'tracker_factory',factory),\
             patch.object(cutie_tracking_experiment,'full_mask_channels',validation_channels):
            r=profile_cutie.run_worker(p)
    accepted=json.loads((args.manifest.parent/doc['accepted_runtime']).read_text())
    assert r['runtime_config']==accepted['runtime_config'],'Frozen CUTIE settings changed'
    assert r['adapter_sha256']==accepted['adapter_sha256'],'Existing inference source changed'
    meta=r['tracker_metadata'];roi=review['roi'];expected=geometry(roi['width'],roi['height'],288)
    assert r['source_sha256']==inspection['source_sha256']
    assert meta['initialization_review_sha256']==file_hash(directory/'review.json'),'Reviewed initialization changed'
    assert meta['internal_shape_wh']==expected['padded_wh']
    left,right,top,bottom=meta['padding']
    assert [meta['internal_shape_wh'][0]-left-right,meta['internal_shape_wh'][1]-top-bottom]==expected['resized_wh']
    assert meta['final_object_ids']==list(range(1,case['objects']+1))
    assert r['cpu_fallback_count']==0 and r['processed_frames']==inspection['frame_count'] and not meta['corrections']
    assert set(meta['parameter_devices'])=={'mps:0'} and set(meta['prediction_output_devices'])=={'mps:0'}
    measured=[f for f in r['frames'] if f['phase']=='measured']
    model_seconds=sum(f['model_processing_seconds'] for f in measured)
    pipeline=json.loads((output/'pipeline/summary.json').read_text())
    windows={}
    for key in ['easy_frames','manipulation_frames']:
        lo,hi=case[key];frames=[f for f in measured if lo<=f['source_frame']<=hi]
        windows[key]=dict(source_range=[lo,hi],measured_frames=len(frames),
            model_fps=len(frames)/sum(f['model_processing_seconds'] for f in frames),
            pipeline_fps=len(frames)/sum(f['total_seconds'] for f in frames))
    proof=dict(video=args.video,objects=case['objects'],source_sha256=inspection['source_sha256'],
        source_path=str(path.resolve()),frame_count=r['processed_frames'],measured_frames=r['measured_frames'],
        resolution_wh=r['resolution_wh'],native_wh=inspection['decoded_wh'],roi=roi,geometry=expected,
        max_internal_size=288,model_load_seconds=r['model_load_seconds'],first_frame_seconds=r['first_frame_initialization_seconds'],
        model_only_fps=len(measured)/model_seconds,full_pipeline_fps=r['total']['effective_fps'],
        model_seconds=model_seconds,total_active_processing_seconds=r['active_pipeline_runtime_seconds'],
        total_worker_runtime_seconds=r['total_runtime_seconds'],
        peak_rss_bytes=pipeline['performance']['peak_process_rss_bytes'],memory=r['memory'],
        paging_before=r['paging_before'],paging_after=r['paging_after'],cpu_fallback_count=0,
        id_mapping=[dict(component_id=f'component_{i+1:02d}',label=c['label'],description=c.get('display_name',c['label'])) for i,c in enumerate(case['components'])],
        zero_intervention=True,correction_diagnostic_run=False,windows=windows,
        model_timing_scope='Isolated existing forward spans within this single full-pipeline pass; no separate model-only inference rerun',
        pipeline_timing_scope='Existing synchronized benchmark: full tracking+two-pass rendering/writing/validation; frame zero and 20 warmup frames excluded from steady FPS',
        settings_match_accepted_candidate=True,inference_source_unchanged=True,
        approved_initialization=str(directory/'accepted_review.json'),
        implementation_sha256={str(f):file_hash(f) for f in [Path(__file__),args.manifest,Path('benchmarks/cutie_timing.py'),Path('benchmarks/sweep_cutie_resolution.py')]})
    write_json(output/'validation.json',proof)
    link=args.output/args.video/'tracking.mp4'
    if not link.exists():link.symlink_to('full-pipeline/rep_01/pipeline/tracking.mp4')
    print(json.dumps(proof,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,default=Path('benchmarks/cutie_cross_video.yaml'))
    p.add_argument('--output',type=Path,default=Path('results/cutie_cross_video'))
    p.add_argument('--video-dir',type=Path,required=True);p.add_argument('--video',choices=['IMG_3032','IMG_3013','IMG_2862'])
    p.add_argument('--worker',action='store_true');args=p.parse_args()
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')!='0':p.error('Launch with PYTORCH_ENABLE_MPS_FALLBACK=0')
    if args.worker:
        if args.video is None:p.error('--worker requires --video')
        worker(args);return
    doc=yaml.safe_load(args.manifest.read_text());names=[args.video] if args.video else list(doc['videos'])
    # Check every required review before launching any tracking inference.
    for name in names:reviewed_setup(args.output,name,doc['videos'][name])
    for name in names:
        destination=args.output/name/'full-pipeline/rep_01';destination.mkdir(parents=True,exist_ok=True)
        if (destination/'validation.json').exists():print('Retained:',name,flush=True);continue
        cmd=[sys.executable,'-m','benchmarks.validate_cutie_cross_video','--worker','--video',name,
            '--video-dir',str(args.video_dir.resolve()),'--manifest',str(args.manifest.resolve()),'--output',str(args.output.resolve())]
        print('Start one full zero-intervention run:',name,flush=True)
        with (destination/'runtime.log').open('a') as stream:run=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
        if run.returncode:raise RuntimeError(f'Validation worker failed; inspect {destination/"runtime.log"}; do not rerun blindly')
        result=json.loads((destination/'validation.json').read_text())
        print(name,f"model {result['model_only_fps']:.3f} FPS; pipeline {result['full_pipeline_fps']:.3f} FPS",flush=True)


if __name__=='__main__':main()
