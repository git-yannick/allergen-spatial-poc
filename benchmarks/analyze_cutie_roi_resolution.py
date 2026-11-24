"""Cache-only timing and divergence analysis for B_10 plus internal resizing."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from src.benchmarking.common import write_json
from .analyze_cutie_resolution import baseline_masks, compare, regions, unpack, save_csv
from .profile_cutie import stats
from .sweep_cutie_resolution import manifest

POLICY=dict(min_mean_iou=.95,min_p05_iou=.90,min_worst_iou=.80,
            min_final_broccoli_coverage=.80,max_additional_bridge_frames=2,
            min_full_pipeline_speedup=1.10,target_fps_each_sequence=4.)


def longest(events):return max([e['duration_frames'] for e in events] or [0])


def quality_pass(items):
    components=[c for q in items for c in q['components']]
    stresses=[q['stress'] for q in items if q['stress'] is not None]
    return bool(components and stresses) and (
        min(c['mean_iou'] for c in components)>=POLICY['min_mean_iou'] and
        min(c['p05_iou'] for c in components)>=POLICY['min_p05_iou'] and
        min(c['worst_iou'] for c in components)>=POLICY['min_worst_iou'] and
        all(c['disappeared_frames']==0 and c['identity_confusion_frames']==0 for c in components) and
        all(s['both_regions_retained_at_859'] and not s['bridge_persists_at_859'] and not s['low_coverage_frames'] and
            longest(s['post_relocation_bridge_events'])<=longest(s['baseline_post_relocation_bridge_events'])+2 for s in stresses))


def analyze(root,manifest_path):
    doc=manifest(manifest_path);refs={}
    for role,path in doc['reference'].items():
        with np.load(path) as a:refs[role]={k:a[k].copy() for k in ['shape','masks']}
    labels,parts=regions(unpack(refs['difficult'],119)[1])
    anchors=[labels==i for i in sorted(parts,key=lambda i:-parts[i])[:2]]
    assert len(anchors)==2
    corrected_ref=root/'corrections/B_native/difficult/model-only/rep_01/masks.npz'
    corrected=None
    if corrected_ref.exists():
        with np.load(corrected_ref) as a:corrected={k:a[k].copy() for k in ['shape','masks']}
    raw=[];quality=[];qrows=[];qframes=[];timings=[];tframes=[]
    for path in sorted(root.glob('*/*/*/*/rep_*/proof.json')):
        proof=json.loads(path.read_text());r=json.loads((path.parent/'measurement.json').read_text())
        ident=dict(stage=proof['stage'],variant=proof['variant'],role=r['role'],mode=r['mode'],repetition=r['repetition'])
        raw.append(ident|dict(proof=proof,measurement=str(path.parent/'measurement.json'),raw=r))
        reference=corrected if proof['stage']=='corrections' and corrected is not None else refs[r['role']]
        archive=path.parent/'masks.npz'
        if archive.exists():
            with np.load(archive) as a:q=compare(reference,a,r['source_start_frame'],anchors if r['role']=='difficult' else None)
        else:
            q=compare(reference,baseline_masks(path.parent/'pipeline'),r['source_start_frame'],anchors if r['role']=='difficult' else None)
        for c in q['components']:
            frames=[f for f in q['per_frame'] if f['component']==c['component']]
            c['max_absolute_area_change_pixels']=max(f['absolute_area_change_pixels'] for f in frames)
            c['max_absolute_area_change_fraction']=max(f['absolute_area_change_fraction'] for f in frames)
        q['reference']='Corrected native B_10' if proof['stage']=='corrections' and corrected is not None else 'Accepted uncorrected native B_10'
        quality.append(ident|q);qrows.extend(ident|c for c in q['components']);qframes.extend(ident|f for f in q['per_frame'])
        page=r['paging_before'];after=r['paging_after'];size=page.get('page_size',0)
        paging={k+'_bytes':(after.get(k,0)-page.get(k,0))*size for k in ['Pageins','Pageouts','Swapins','Swapouts']}
        row=ident|dict(fps=r['total']['effective_fps'],mean_ms=r['total']['mean_ms'],p50_ms=r['total']['p50_ms'],
            p95_ms=r['total']['p95_ms'],p99_ms=r['total']['p99_ms'],
            mean_instantaneous_fps=r['total']['mean_instantaneous_fps'],median_instantaneous_fps=r['total']['median_instantaneous_fps'],
            live_mps_bytes=r['memory']['sampled_peak_mps_live_bytes'],driver_mps_bytes=r['memory']['sampled_peak_mps_driver_bytes'],
            model_load_seconds=r['model_load_seconds'],first_frame_seconds=r['first_frame_initialization_seconds'],
            total_runtime_seconds=r['total_runtime_seconds'],processed_frames=r['processed_frames'],measured_frames=r['measured_frames'],
            cutie_percentage=r['cutie_percentage'],**paging,
            paging_scope='System-wide whole worker including load/warmup/export; not attributable to CUTIE or steady frames alone')
        for group,prefix in [('stages',''),('internal_stages','internal.')]:
            for name,s in r[group].items():
                for stat in ['mean_ms','p50_ms','p95_ms']:row[prefix+name+'.'+stat]=s[stat]
        timings.append(row)
        for f in r['frames']:
            tframes.append(ident|{k:v for k,v in f.items() if k not in {'stages_seconds','internal_seconds'}}|
                {'stage.'+k:v for k,v in f['stages_seconds'].items()}|{'internal.'+k:v for k,v in f['internal_seconds'].items()})
    groups=defaultdict(list)
    for r in raw:groups[r['stage'],r['variant'],r['role'],r['mode']].append(r)
    summaries=[]
    for (stage,name,role,mode),runs in groups.items():
        frames=[f for r in runs for f in r['raw']['frames'] if f['phase']=='measured']
        names=set(k for f in frames for k in f['internal_seconds'])
        stage_names=set(k for f in frames for k in f['stages_seconds'])
        summaries.append(dict(stage=stage,variant=name,role=role,mode=mode,repetitions=len(runs),
            mean_fps=float(np.mean([r['raw']['total']['effective_fps'] for r in runs])),
            median_fps=float(np.median([r['raw']['total']['effective_fps'] for r in runs])),
            frame_time=stats([f['total_seconds'] for f in frames]),
            stages={k:stats([f['stages_seconds'].get(k,0.) for f in frames]) for k in stage_names},
            internal={k:stats([f['internal_seconds'].get(k,0.) for f in frames]) for k in names},
            live_mps_bytes=max(r['raw']['memory']['sampled_peak_mps_live_bytes'] for r in runs),
            driver_mps_bytes=max(r['raw']['memory']['sampled_peak_mps_driver_bytes'] for r in runs)))
    by={(s['stage'],s['variant'],s['role'],s['mode']):s for s in summaries}
    decisions=[]
    for name,config in doc['configurations'].items():
        screen=[q for q in quality if q['stage']=='screening' and q['variant']==name]
        final=[q for q in quality if q['stage']=='final' and q['variant']==name]
        stage='final' if all(('final',name,role,'full-pipeline') in by for role in refs) else 'screening'
        mode='full-pipeline' if stage=='final' else 'model-only'
        ts=[by.get((stage,name,role,mode)) for role in refs]
        if not all(ts):continue
        qs=final if stage=='final' else screen
        cs=[c for q in qs for c in q['components']]
        corr=[q for q in quality if q['stage']=='corrections' and q['variant']==name]
        corrpass=bool(corr) and all(q['stress']['both_regions_retained_at_859'] and not q['stress']['bridge_persists_at_859'] and
            all(c['disappeared_frames']==0 and c['identity_confusion_frames']==0 for c in q['components']) for q in corr)
        decisions.append(dict(variant=name,max_internal_size=config['max_internal_size'],stage=stage,mode=mode,
            mean_fps=2/sum(1/t['mean_fps'] for t in ts),sequence_fps={t['role']:t['mean_fps'] for t in ts},
            quality_pass=quality_pass(qs),correction_pass=corrpass,
            minimum_mean_iou=min(c['mean_iou'] for c in cs),minimum_p05_iou=min(c['p05_iou'] for c in cs),
            worst_iou=min(c['worst_iou'] for c in cs),live_mps_bytes=max(t['live_mps_bytes'] for t in ts),
            driver_mps_bytes=max(t['driver_mps_bytes'] for t in ts)))
    base=next((d for d in decisions if d['variant']=='B_native'),None)
    for d in decisions:
        d['speedup_native_b']=d['mean_fps']/base['mean_fps'] if base and base['stage']==d['stage'] else None
        d['reaches_target_each_sequence']=min(d['sequence_fps'].values())>=POLICY['target_fps_each_sequence']
        d['eligible']=(d['stage']=='final' and d['variant'].startswith('B_') and d['variant']!='B_native' and
            d['quality_pass'] and d['correction_pass'] and (d['speedup_native_b'] or 0)>=POLICY['min_full_pipeline_speedup'])
    eligible=[d for d in decisions if d['eligible']]
    targets=[d for d in eligible if d['reaches_target_each_sequence']]
    selected=max(targets or eligible,key=lambda d:d['max_internal_size'])['variant'] if eligible else None
    result=dict(policy=POLICY,summaries=summaries,decisions=decisions,selected=selected,raw_runs=raw,quality=quality,
        coordinates=dict(roi_xywh=[0,48,360,464],roi_half_open_xyxy=[0,48,360,512],base_workspace_xyxy=[0,96,360,464]),
        metric_notice='Divergence from accepted native B_10, not ground-truth accuracy. Corrections compare with corrected native B_10.',
        timing_notice='Screening has additional nested synchronization probes. Use fresh final stage for practical comparative FPS. Frame 0 and 20 warmup frames excluded; 99 measured frames per run.',
        paging_notice='System-wide before/after worker counters include setup, warmup and export. These cannot isolate steady-frame paging or attribute it to CUTIE.',
        defaults='Application code and production defaults untouched; resizing exists only in benchmark factory.')
    write_json(root/'results.json',result);save_csv(root/'timings.csv',timings);save_csv(root/'timing_frames.csv',tframes)
    save_csv(root/'quality.csv',qrows);save_csv(root/'quality_frames.csv',qframes);save_csv(root/'decision.csv',decisions)
    for d in decisions:print(d['variant'],f"{d['mean_fps']:.3f} FPS",d['sequence_fps'],'quality',d['quality_pass'],'correction',d['correction_pass'])
    print('Selected:',selected or 'retain native B_10; no eligible downscale')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('results/cutie_roi_resolution'))
    p.add_argument('--manifest',type=Path,default=Path('benchmarks/cutie_roi_resolution.yaml'))
    args=p.parse_args();analyze(args.output,args.manifest)


if __name__=='__main__':main()
