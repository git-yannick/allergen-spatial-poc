"""Post-run cache/source checks. Run only after all timing workers finish."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from src.benchmarking.common import file_hash, write_json
from .analyze_cutie_resolution import baseline_masks
from .sweep_cutie_resolution import manifest


def verify(root,manifest_path,snapshot_path):
    doc=manifest(manifest_path);result=json.loads((root/'results.json').read_text())
    refs={}
    for role,path in doc['reference'].items():
        with np.load(path) as a:refs[role]={k:a[k].copy() for k in ['shape','masks']}
    checked=0;repeat_matches=[];native_matches=[];all_ids=True
    for run in result['raw_runs']:
        raw=run['raw'];proof=run['proof'];directory=Path(run['measurement']).parent
        assert raw['cpu_fallback_count']==0 and raw['env']['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
        meta=raw['tracker_metadata']
        assert set(meta['parameter_devices'])=={'mps:0'} and set(meta['buffer_devices'])=={'mps:0'}
        assert set(meta['prediction_output_devices'])=={'mps:0'} and sum(meta['prediction_output_devices'].values())==120
        assert set(meta['object_id_map'].values())=={1,2,3,4} and meta['sequence_steps']==120
        assert all(s['object_ids']==[1,2,3,4] for s in meta['memory_samples'])
        assert raw['processed_frames']==120 and raw['measured_frames']==99
        archive=directory/'masks.npz'
        if archive.exists():
            with np.load(archive) as a:candidate={k:a[k].copy() for k in ['shape','masks']}
        else:candidate=baseline_masks(directory/'pipeline')
        assert list(candidate['shape'])==[640,360]
        assert candidate['masks'].shape==(120,4,28800)
        roi=proof['roi']
        # Verify the entire restored canvas, including zeros outside the crop.
        for packed in candidate['masks']:
            masks=np.unpackbits(packed,axis=1).reshape(4,640,360)
            assert not masks[:,:roi['y']].any() and not masks[:,roi['y']+roi['height']:].any()
            assert masks.any(axis=(1,2)).all()
        checked+=480
        if run['stage']!='corrections':
            if run['variant']=='B_native':
                equal=bool(np.array_equal(candidate['masks'],refs[run['role']]['masks']))
                native_matches.append(dict(run=run['measurement'],exact=equal))
            refpath=root/f"screening/{run['variant']}/{run['role']}/model-only/rep_01/masks.npz"
            if run['variant']=='C_native':
                refpath=Path(f"results/cutie_roi/profile/C_safe/{run['role']}/model-only/rep_01/masks.npz")
            with np.load(refpath) as a:equal=bool(np.array_equal(candidate['masks'],a['masks']))
            repeat_matches.append(dict(run=run['measurement'],exact=equal))
    # A mismatch is reported explicitly rather than hidden by divergence metrics.
    source_changes=[]
    if snapshot_path:
        snapshot=json.loads(snapshot_path.read_text())
        if 'files' in snapshot:snapshot=snapshot['files']
        for path,before in snapshot.items():
            if not isinstance(before,str):continue
            p=Path(path)
            if p.exists() and file_hash(p)!=before:source_changes.append(str(p))
    checkpoint=Path('.cache/cutie_eval/weights/cutie-small-mega.pth')
    pin='f8b52a9c68e7d84f26d52eb771613ad36f7c6ac46a193e093e12ca39f27dd48f'
    assert file_hash(checkpoint)==pin
    upstream=subprocess.check_output(['git','-C','.cache/cutie_eval/source','status','--porcelain'],text=True)
    assert not upstream.strip()
    source_commit=subprocess.check_output(['git','-C','.cache/cutie_eval/source','rev-parse','HEAD'],text=True).strip()
    assert source_commit=='ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a'
    proof=dict(valid_runs=len(result['raw_runs']),compared_component_masks=checked,
        native_b_exact_against_accepted=all(r['exact'] for r in native_matches),native_b_runs=native_matches,
        repeated_and_pipeline_masks_exact=all(r['exact'] for r in repeat_matches),repeat_checks=repeat_matches,
        full_shape_hw=[640,360],outside_roi_foreground_pixels=0,empty_masks=0,all_four_ids=True,cpu_fallback_count=0,
        checkpoint_sha256=pin,upstream_commit=source_commit,upstream_clean=True,
        changed_preexisting_files=source_changes,
        caveat='Exactness covers this seeded recorded input and runtime, not a guarantee of deterministic MPS execution on all systems.')
    write_json(root/'integrity.json',proof);print(json.dumps({k:v for k,v in proof.items() if k not in {'repeat_checks','native_b_runs'}},indent=2))
    return proof


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('results/cutie_roi_resolution'))
    p.add_argument('--manifest',type=Path,default=Path('benchmarks/cutie_roi_resolution.yaml'))
    p.add_argument('--snapshot',type=Path)
    args=p.parse_args();verify(args.output,args.manifest,args.snapshot)


if __name__=='__main__':main()
