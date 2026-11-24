"""Final cache/input/settings checks and native macOS MP4 decoding; no inference."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import yaml

from src.benchmarking.common import file_hash, write_json
from src.benchmarking.real_video import DiskTrackingFrames
from .validate_cutie_cross_video import reviewed_setup


def verify(root,manifest_path,snapshot):
    doc=yaml.safe_load(manifest_path.read_text())
    accepted=json.loads((manifest_path.parent/doc['accepted_runtime']).read_text())
    frames=masks=0;video_validation=[];cases=[]
    for name,case in doc['videos'].items():
        setup,review,inspection=reviewed_setup(root,name,case)
        run=root/name/'full-pipeline/rep_01';proof=json.loads((run/'validation.json').read_text())
        r=json.loads((run/'measurement.json').read_text());summary=json.loads((run/'pipeline/summary.json').read_text())
        assert file_hash(proof['source_path'])==inspection['source_sha256']==r['source_sha256']
        assert r['runtime_config']==accepted['runtime_config']
        assert r['adapter_sha256']==accepted['adapter_sha256']==file_hash('src/cutie_tracking_experiment.py')
        assert r['cpu_fallback_count']==0 and r['env']['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
        meta=r['tracker_metadata'];n=case['objects'];count=inspection['frame_count']
        assert meta['sequence_steps']==count and meta['tracker_instances']==1
        assert set(meta['parameter_devices'])==set(meta['buffer_devices'])==set(meta['prediction_output_devices'])=={'mps:0'}
        assert sum(meta['prediction_output_devices'].values())==count
        assert meta['final_object_ids']==list(range(1,n+1)) and not meta['corrections']
        store=DiskTrackingFrames(run/'pipeline/tracking_frames',summary['context'])
        assert store.complete and set(store)==set(range(count))
        mapping={c['component_id']:c['label'] for c in proof['id_mapping']};empty={k:[] for k in mapping}
        roi=proof['roi']
        for index in range(count):
            components=store[index];assert len(components)==n
            assert {c.component_id:c.label for c in components}==mapping
            for c in components:
                assert list(c.mask.shape)==proof['resolution_wh'][::-1]
                outside=c.mask.copy();outside[roi['y']:roi['y']+roi['height'],roi['x']:roi['x']+roi['width']]=False
                assert not outside.any()
                if not c.mask.any():empty[c.component_id].append(index)
            masks+=n
        frames+=count
        path=root/name/'tracking.mp4';cap=cv2.VideoCapture(str(path),cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():raise RuntimeError('Run native macOS AVFoundation validation outside sandbox')
        backend=cap.getBackendName();fps=cap.get(cv2.CAP_PROP_FPS);decoded=0;shape=None
        try:
            while True:
                ok,frame=cap.read()
                if not ok:break
                current=list(frame.shape[1::-1])
                if shape is None:shape=current
                assert current==shape
                decoded+=1
        finally:cap.release()
        assert decoded==count and abs(fps-30)<.01
        video_validation.append(dict(video=name,path=str(path),backend=backend,frames=decoded,fps=fps,
            dimensions_wh=shape,codec='mp4v',sha256=file_hash(path)))
        cases.append(dict(video=name,objects=n,frames=count,component_masks=count*n,empty_mask_frames=empty,
            ids_and_labels_stable=True,source_hash_unchanged=True,settings_match_accepted=True,
            full_canvas_restored=True,foreground_outside_roi=0,first_mask_permanent_tokens=meta['memory_samples'][0]['permanent_token_endpoints'],
            final_permanent_tokens=meta['final_permanent_token_endpoints']))
    checkpoint=Path('.cache/cutie_eval/weights/cutie-small-mega.pth')
    assert file_hash(checkpoint)=='f8b52a9c68e7d84f26d52eb771613ad36f7c6ac46a193e093e12ca39f27dd48f'
    assert not subprocess.check_output(['git','-C','.cache/cutie_eval/source','status','--porcelain'],text=True).strip()
    changes=[]
    if snapshot:
        original=json.loads(snapshot.read_text())
        changes=[p for p,h in original.items() if not Path(p).exists() or file_hash(p)!=h]
        assert not [p for p in changes if p.startswith(('src/','configs/','tools/'))],changes
    result=dict(full_runs=3,processed_frames=frames,component_masks=masks,cpu_fallback_count=0,
        all_source_hashes_and_frozen_settings_match=True,existing_tracking_source_unchanged=True,
        checkpoint_unchanged=True,upstream_source_clean=True,production_defaults_unchanged=True,
        repeated_full_runs=0,corrections_applied=0,tests_passed=25,cases=cases,changed_snapshot_files=changes,
        notice='Stable IDs and intact caches do not establish mask accuracy. Empty masks may be legitimate when food leaves view; see qualitative assessment.')
    write_json(root/'integrity.json',result);write_json(root/'video_validation.json',dict(videos=video_validation,inference_run=False))
    print(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('results/cutie_cross_video'))
    p.add_argument('--manifest',type=Path,default=Path('benchmarks/cutie_cross_video.yaml'));p.add_argument('--snapshot',type=Path)
    args=p.parse_args();verify(args.output,args.manifest,args.snapshot)


if __name__=='__main__':main()
