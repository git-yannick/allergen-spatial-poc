"""Cache-only fixed-ROI coverage, reference-divergence and timing analysis."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from src.benchmarking.common import write_json
from src.tracking_roi import FixedTrackingROI
from .analyze_cutie_resolution import baseline_masks,compare,regions,unpack,save_csv
from .benchmark_cutie_roi import roi_manifest
from .profile_cutie import stats

POLICY=dict(min_component_mean_iou=.95,min_component_p05_iou=.90,min_component_worst_iou=.80,
            min_full_pipeline_speedup=1.15,target_full_pipeline_fps=4.,largest_roi_within_fastest_fraction=.90,
            max_additional_bridge_frames=2,final_broccoli_coverage=.80)


def analyze(root,manifest_path):
    doc=roi_manifest(manifest_path);refs={role:baseline_masks(path) for role,path in doc['reference'].items()}
    labels,parts=regions(unpack(refs['difficult'],119)[1]);anchors=[labels==i for i in sorted(parts,key=lambda i:-parts[i])[:2]]
    raw=[];quality=[];qrows=[];frames=[];coverage=[]
    for name,config in doc['configurations'].items():
        roi=FixedTrackingROI.from_config(config,(640,360));outside=0
        for role,reference in refs.items():
            for index in range(120):
                masks=unpack(reference,index)
                if roi:outside+=int(masks.sum()-roi.mask_to_local(masks).sum())
        coverage.append(dict(roi_name=name,accepted_mask_pixels_outside=outside,
            roi=config,input_wh=[roi.width,roi.height] if roi else [360,640],
            encoder_wh=[((w+15)//16)*16 for w in ([roi.width,roi.height] if roi else [360,640])],
            fixed_for_both_clips=True,scale=1))
        assert outside==0,f'Setup ROI clips accepted meal support: {name}'
    for p in sorted(root.glob('*/*/*/*/rep_*/roi.json')):
        proof=json.loads(p.read_text());r=json.loads((p.parent/'measurement.json').read_text())
        row=dict(stage=proof['stage'],roi_name=proof['roi_name'],role=r['role'],mode=r['mode'],repetition=r['repetition'],
                 proof=proof,measurement=str(p.parent/'measurement.json'),raw=r)
        raw.append(row)
        archive=p.parent/'masks.npz'
        if archive.exists():
            with np.load(archive) as a:q=compare(refs[r['role']],a,r['source_start_frame'],anchors if r['role']=='difficult' else None)
            ident={k:row[k] for k in ['stage','roi_name','role','mode','repetition']}
            quality.append(ident|q)
            qrows += [ident|c for c in q['components']]
            frames += [ident|c for c in q['per_frame']]
    groups=defaultdict(list)
    for r in raw:groups[r['stage'],r['roi_name'],r['role'],r['mode']].append(r)
    summary=[];timings=[]
    for (stage,name,role,mode),runs in groups.items():
        measured=[f for r in runs for f in r['raw']['frames'] if f['phase']=='measured']
        internal=set(k for f in measured for k in f['internal_seconds'])
        summary.append(dict(stage=stage,roi_name=name,role=role,mode=mode,repetitions=len(runs),
            mean_fps=float(np.mean([r['raw']['total']['effective_fps'] for r in runs])),
            median_fps=float(np.median([r['raw']['total']['effective_fps'] for r in runs])),
            frame_time=stats([f['total_seconds'] for f in measured]),
            cutie_step=stats([f['stages_seconds']['cutie_inference'] for f in measured]),
            internal={k:stats([f['internal_seconds'].get(k,0.) for f in measured]) for k in internal},
            max_live_mps_bytes=max(r['raw']['memory']['sampled_peak_mps_live_bytes'] for r in runs),
            max_driver_mps_bytes=max(r['raw']['memory']['sampled_peak_mps_driver_bytes'] for r in runs)))
        for run in runs:
            r=run['raw'];t=r['total']
            timings.append(dict(stage=stage,roi_name=name,sequence=role,mode=mode,repetition=r['repetition'],
                fps=t['effective_fps'],mean_ms=t['mean_ms'],p50_ms=t['p50_ms'],p95_ms=t['p95_ms'],p99_ms=t['p99_ms'],
                live_mps_bytes=r['memory']['sampled_peak_mps_live_bytes'],driver_mps_bytes=r['memory']['sampled_peak_mps_driver_bytes'],
                paging_before=r['paging_before'],paging_after=r['paging_after'],cpu_fallback_count=r['cpu_fallback_count'],
                model_load_seconds=r['model_load_seconds'],first_frame_seconds=r['first_frame_initialization_seconds'],
                runtime_seconds=r['total_runtime_seconds'],processed_frames=r['processed_frames'],measured_frames=r['measured_frames']))
    by={(s['stage'],s['roi_name'],s['role'],s['mode']):s for s in summary}
    stage='final' if all(('final',name,role,'full-pipeline') in by for name in doc['configurations'] for role in refs) else 'profile'
    mode='full-pipeline' if stage=='final' else 'model-only'
    decision=[]
    for workspace in coverage:
        name=workspace['roi_name'];timed=[by.get((stage,name,role,mode)) for role in refs]
        if not all(timed):continue
        q=[q for q in quality if q['stage']=='profile' and q['roi_name']==name]
        components=[c for item in q for c in item['components']]
        stresses=[q['stress'] for q in q if q['role']=='difficult']
        base_events=stresses[0]['baseline_post_relocation_bridge_events']
        candidate_events=stresses[0]['post_relocation_bridge_events']
        longest=lambda events:max([e['duration_frames'] for e in events] or [0])
        passed=(min(c['mean_iou'] for c in components)>=POLICY['min_component_mean_iou'] and
                min(c['p05_iou'] for c in components)>=POLICY['min_component_p05_iou'] and
                min(c['worst_iou'] for c in components)>=POLICY['min_component_worst_iou'] and
                all(c['disappeared_frames']==0 and c['identity_confusion_frames']==0 for c in components) and
                all(s['both_regions_retained_at_859'] and not s['bridge_persists_at_859'] and not s['low_coverage_frames'] for s in stresses) and
                longest(candidate_events)<=longest(base_events)+POLICY['max_additional_bridge_frames'])
        corrected=[q for q in quality if q['stage']=='corrections' and q['roi_name']==name]
        corrpass=bool(corrected) and all(q['stress']['both_regions_retained_at_859'] and not q['stress']['bridge_persists_at_859'] and
                 all(c['disappeared_frames']==0 and c['identity_confusion_frames']==0 for c in q['components']) for q in corrected)
        decision.append(dict(roi_name=name,input_wh=workspace['input_wh'],encoder_wh=workspace['encoder_wh'],
            pixels=int(np.prod(workspace['encoder_wh'])),pixel_reduction=1-float(np.prod(workspace['encoder_wh']))/(368*640),
            fps=2/sum(1/t['mean_fps'] for t in timed),stage=stage,mode=mode,
            quality_pass=passed,correction_pass=corrpass,
            minimum_component_mean_iou=min(c['mean_iou'] for c in components),
            minimum_component_p05_iou=min(c['p05_iou'] for c in components),
            worst_iou=min(c['worst_iou'] for c in components),
            driver_mps_bytes=max(t['max_driver_mps_bytes'] for t in timed)))
    base=next((d for d in decision if d['roi_name']=='full'),None)
    for d in decision:
        d['speedup']=d['fps']/base['fps'] if base else None
        d['promising']=stage=='final' and d['roi_name']!='full' and d['quality_pass'] and d['correction_pass'] and d['speedup']>=POLICY['min_full_pipeline_speedup']
    eligible=[d for d in decision if d['promising']]
    best=None
    if eligible:
        fastest=max(d['fps'] for d in eligible)
        target=[d for d in eligible if d['fps']>=fastest*POLICY['largest_roi_within_fastest_fraction']]
        best=max(target,key=lambda d:d['pixels'])['roi_name']
    comparison=best or (max([d for d in decision if d['roi_name']!='full'],key=lambda d:d['minimum_component_p05_iou'])['roi_name'] if len(decision)>1 else None)
    result=dict(runtime_max_internal_size=-1,scale=1,policy=POLICY,workspace=doc['workspace'],coverage=coverage,
        summaries=summary,quality=quality,decision=decision,best_roi=best,best_comparison_roi=comparison,
        final_recommendation='ADOPT FIXED ROI' if best else 'KEEP FULL FRAME',raw_runs=raw,
        metric_notice='Output divergence from accepted cached masks, not ground-truth accuracy',
        coordinates='Masks restored to full tracking-view frame; existing native-source resize remains unchanged',
        limitations=['MPS live/driver are allocator samples, not true peak physical RAM','Paging is system-wide',
                     'GPU temperature/frequency and background applications are not controlled','Workspace was selected offline from these recorded clips, not automatically detected at runtime'])
    write_json(root/'results.json',result);save_csv(root/'timings.csv',timings);save_csv(root/'quality.csv',qrows);save_csv(root/'quality_frames.csv',frames);save_csv(root/'decision.csv',decision)
    for d in decision:print(d['roi_name'],f"{d['fps']:.3f} FPS",f"{d['speedup'] or 0:.3f}x",'quality',d['quality_pass'],'correction',d['correction_pass'])
    print('Recommendation:',result['final_recommendation'],best)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('results/cutie_roi'));p.add_argument('--manifest',type=Path,default=Path('benchmarks/cutie_roi.yaml'))
    a=p.parse_args();analyze(a.output,a.manifest)


if __name__=='__main__':main()
