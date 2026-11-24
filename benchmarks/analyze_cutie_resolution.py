"""Cache-only output-divergence, topology and Pareto analysis; no model calls."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.benchmarking.common import write_json
from src.benchmarking.real_video import DiskTrackingFrames
from .profile_cutie import stats
from .sweep_cutie_resolution import baseline_info, label, manifest

FOODS=['rice','broccoli','tofu','fried chicken']
MIN_REGION=20
GATES=dict(min_component_mean_iou=.95,min_component_p05_iou=.90,min_component_worst_iou=.80,
           final_region_coverage=.80,min_speedup=1.15)


def unpack(archive,index):
    shape=tuple(int(x) for x in archive['shape'])
    return np.unpackbits(archive['masks'][index],axis=1)[:,:int(np.prod(shape))].reshape(4,*shape).astype(bool)


def baseline_masks(directory):
    directory=Path(directory);summary=json.loads((directory/'summary.json').read_text())
    store=DiskTrackingFrames(directory/'tracking_frames',summary['context'])
    packed=[]
    for i in range(120):
        rows=sorted(store[i],key=lambda c:c.component_id)
        packed.append(np.stack([np.packbits(c.mask.reshape(-1)) for c in rows]))
    return dict(masks=np.stack(packed),shape=np.array([640,360]))


def regions(mask):
    _,labels,details,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),connectivity=8)
    ids=[i for i in range(1,len(details)) if details[i,cv2.CC_STAT_AREA]>=MIN_REGION]
    return labels,{i:int(details[i,cv2.CC_STAT_AREA]) for i in ids}


def centroid(mask):
    y,x=np.nonzero(mask)
    return np.array([x.mean(),y.mean()]) if len(x) else None


def intervals(flags,start,fps=30.):
    result=[];begin=None
    for i,on in enumerate(list(flags)+[False]):
        if on and begin is None:begin=i
        if not on and begin is not None:
            result.append(dict(start_frame=start+begin,end_frame=start+i-1,
                               duration_frames=i-begin,duration_seconds=(i-begin)/fps))
            begin=None
    return result


def merge_relative(reference_labels,reference_regions,candidate_labels,candidate_regions):
    """Additional topological merge: a candidate CC covers >=10% of two reference CCs."""
    if len(reference_regions)<2:return False
    for identifier in candidate_regions:
        pixels=reference_labels[candidate_labels==identifier]
        overlap=np.bincount(pixels,minlength=max(reference_regions)+1)
        hits=sum(overlap[k]>=max(MIN_REGION,.10*area) for k,area in reference_regions.items())
        if hits>=2:return True
    return False


def anchor_bridge(labels,anchors):
    hits=[]
    for anchor in anchors:
        values=np.bincount(labels[anchor])
        hits.append({i for i in range(1,len(values)) if values[i]>=max(MIN_REGION,.10*anchor.sum())})
    return bool(hits[0]&hits[1])


def compare(reference,candidate,start=0,anchors=None):
    records=[];merges=defaultdict(list);bridges=[];reference_bridges=[];coverage=[]
    for frame in range(120):
        a=unpack(reference,frame);b=unpack(candidate,frame)
        intersections=np.array([[np.count_nonzero(x&y) for y in a] for x in b])
        areas_a=a.sum(axis=(1,2));areas_b=b.sum(axis=(1,2))
        confusion=intersections/np.maximum(1,areas_b[:,None]+areas_a[None,:]-intersections)
        for k,food in enumerate(FOODS):
            la,ra=regions(a[k]);lb,rb=regions(b[k])
            ca,cb=centroid(a[k]),centroid(b[k])
            merged=merge_relative(la,ra,lb,rb);merges[food].append(merged)
            records.append(dict(frame_index=frame,source_frame=start+frame,component=food,
                iou=float(confusion[k,k]) if areas_a[k]+areas_b[k] else 1.,
                area_delta_pixels=int(areas_b[k])-int(areas_a[k]),
                absolute_area_change_pixels=abs(int(areas_b[k])-int(areas_a[k])),
                absolute_area_change_fraction=abs(float(areas_b[k])-float(areas_a[k]))/max(1,float(areas_a[k])),
                centroid_displacement_pixels=float(np.linalg.norm(ca-cb)) if ca is not None and cb is not None else None,
                disappears=not bool(areas_b[k]),baseline_disappears=not bool(areas_a[k]),
                baseline_cc=len(ra),candidate_cc=len(rb),cc_differs=len(ra)!=len(rb),additional_merge=merged,
                identity_confusion=bool(np.argmax(confusion[k])!=k and np.max(confusion[k])>=.2)))
            if k==1 and anchors is not None:
                bridges.append(anchor_bridge(lb,anchors));reference_bridges.append(anchor_bridge(la,anchors))
                coverage.append(dict(source_frame=start+frame,
                    baseline=[float((a[k]&region).sum()/region.sum()) for region in anchors],
                    candidate=[float((b[k]&region).sum()/region.sum()) for region in anchors]))
    components=[]
    for food in FOODS:
        rows=[r for r in records if r['component']==food]
        dist=[r['centroid_displacement_pixels'] for r in rows if r['centroid_displacement_pixels'] is not None]
        events=intervals(merges[food],start)
        components.append(dict(component=food,frames=120,mean_iou=float(np.mean([r['iou'] for r in rows])),
            p05_iou=float(np.percentile([r['iou'] for r in rows],5)),worst_iou=min(r['iou'] for r in rows),
            worst_source_frames=[r['source_frame'] for r in rows if r['iou']==min(x['iou'] for x in rows)],
            mean_absolute_area_change_pixels=float(np.mean([r['absolute_area_change_pixels'] for r in rows])),
            mean_absolute_area_change_fraction=float(np.mean([r['absolute_area_change_fraction'] for r in rows])),
            mean_centroid_displacement_pixels=float(np.mean(dist)) if dist else None,
            max_centroid_displacement_pixels=max(dist) if dist else None,
            disappeared_frames=sum(r['disappears'] for r in rows),
            cc_difference_frames=sum(r['cc_differs'] for r in rows),
            temporal_cc_change_frames=sum(rows[i]['candidate_cc']!=rows[i-1]['candidate_cc'] for i in range(1,120)),
            identity_confusion_frames=sum(r['identity_confusion'] for r in rows),
            additional_merge_events=events,additional_merge_count=len(events),
            additional_merge_duration_frames=sum(e['duration_frames'] for e in events)))
    stress=None
    if anchors is not None:
        required=[c for c in coverage if c['source_frame']>=798 and min(c['baseline'])>=.8]
        final=coverage[-1]
        stress=dict(anchor_source='Two largest >=20-pixel baseline broccoli regions at source frame 859',
            final_region_coverage=final['candidate'],both_regions_retained_at_859=min(final['candidate'])>=GATES['final_region_coverage'],
            required_visible_frames=len(required),
            low_coverage_frames=[c for c in required if min(c['candidate'])<.5],
            minimum_required_region_coverage=[min(c['candidate'][i] for c in required) for i in range(2)],
            bridge_events=intervals(bridges,start),baseline_bridge_events=intervals(reference_bridges,start),
            post_relocation_bridge_events=intervals([on and start+i>=811 for i,on in enumerate(bridges)],start),
            baseline_post_relocation_bridge_events=intervals([on and start+i>=811 for i,on in enumerate(reference_bridges)],start),
            bridge_persists_at_859=bridges[-1],coverage=coverage,
            notice='Anchor connectivity and merges are geometric proxies, not judgments of true food or false chopstick support')
    return dict(components=components,stress=stress,per_frame=records,
                metric_notice='OUTPUT DIVERGENCE FROM ACCEPTED BASELINE; not segmentation accuracy or ground truth')


def save_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fields);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def analyze(root,manifest_path):
    doc=manifest(manifest_path);info=baseline_info(doc)
    refs={r:baseline_masks(d) for r,d in doc['reference'].items()}
    final_broccoli=unpack(refs['difficult'],119)[1]
    labels,parts=regions(final_broccoli)
    top=sorted(parts,key=lambda k:-parts[k])[:2]
    assert len(top)==2
    anchors=[labels==k for k in top]
    raw=[];quality=[];quality_rows=[];frame_rows=[]
    for p in sorted(root.glob('*/*/*/*/rep_*/sweep.json')):
        proof=json.loads(p.read_text());run=json.loads((p.parent/'measurement.json').read_text())
        row=dict(stage=proof['stage'],size=proof['max_internal_size'],role=run['role'],mode=run['mode'],
                 repetition=run['repetition'],measurement=str(p.parent/'measurement.json'),proof=proof,raw=run)
        raw.append(row)
        masks=p.parent/'masks.npz'
        if masks.exists():
            with np.load(masks,allow_pickle=False) as archive:
                comp=compare(refs[run['role']],archive,run['source_start_frame'],anchors if run['role']=='difficult' else None)
            quality.append({k:row[k] for k in ('stage','size','role','mode','repetition')}|comp)
            for c in comp['components']:
                quality_rows.append({k:row[k] for k in ('stage','size','role','repetition')}|c)
            for c in comp['per_frame']:
                frame_rows.append({k:row[k] for k in ('stage','size','role','repetition')}|c)
    corrected_reference=root/'corrections'/'size_baseline'/'difficult'/'model-only'/'rep_01'/'masks.npz'
    correction_comparisons=[]
    if corrected_reference.exists():
        with np.load(corrected_reference) as archive:corrected={k:archive[k].copy() for k in ['masks','shape']}
        for row in raw:
            if row['stage']!='corrections':continue
            with np.load(Path(row['measurement']).parent/'masks.npz') as archive:
                comp=compare(corrected,archive,740,anchors)
            # Compare post-commit frames to the corrected full-resolution control.
            post=[f for f in comp['per_frame'] if f['source_frame']>=820]
            correction_comparisons.append(dict(size=row['size'],reference='Same corrected baseline -1',
                post_commit_components=[dict(component=food,
                    mean_iou=float(np.mean([f['iou'] for f in post if f['component']==food])),
                    worst_iou=min(f['iou'] for f in post if f['component']==food),
                    disappears=sum(f['disappears'] for f in post if f['component']==food),
                    identity_confusion_frames=sum(f['identity_confusion'] for f in post if f['component']==food)) for food in FOODS],
                permanent_memory=row['proof']['correction'],
                final_permanent_tokens=row['raw']['tracker_metadata']['memory_samples'][-1]['permanent_token_endpoints']))
    groups=defaultdict(list)
    for row in raw:groups[row['stage'],row['size'],row['role'],row['mode']].append(row)
    summaries=[]
    for (stage,size,role,mode),items in groups.items():
        frames=[f for item in items for f in item['raw']['frames'] if f['phase']=='measured']
        detail_names=set(k for f in frames for k in f['internal_seconds'])
        stages={k:stats([f['internal_seconds'].get(k,0.) for f in frames]) for k in detail_names}
        summaries.append(dict(stage=stage,size=size,role=role,mode=mode,repetitions=len(items),
            mean_fps=float(np.mean([x['raw']['total']['effective_fps'] for x in items])),
            median_fps=float(np.median([x['raw']['total']['effective_fps'] for x in items])),
            frame_time=stats([f['total_seconds'] for f in frames]),
            cutie_step=stats([f['stages_seconds']['cutie_inference'] for f in frames]),internal=stages,
            peak_mps_live_bytes=max(x['raw']['memory']['sampled_peak_mps_live_bytes'] for x in items),
            peak_mps_driver_bytes=max(x['raw']['memory']['sampled_peak_mps_driver_bytes'] for x in items)))
    by={(s['stage'],s['size'],s['role'],s['mode']):s for s in summaries}
    for s in summaries:
        base=by.get((s['stage'],info['exact_max_internal_size'],s['role'],s['mode']))
        s['speedup']=s['mean_fps']/base['mean_fps'] if base else None
    # The broccoli role is the identical range and initialization. Reuse explicitly;
    # do not invent independent timing repetitions or double statistical weight.
    alias_summaries=[dict(s,role='broccoli_stress',measurement_alias_of='difficult') for s in summaries if s['role']=='difficult']
    alias_quality=[dict(q,role='broccoli_stress',measurement_alias_of='difficult') for q in quality_rows if q['role']=='difficult']
    timing_rows=[]
    for row in raw:
        run=row['raw'];r=dict(stage=row['stage'],size=row['size'],sequence=row['role'],mode=row['mode'],repetition=row['repetition'],
            fps=run['total']['effective_fps'],mean_frame_ms=run['total']['mean_ms'],
            p50_ms=run['total']['p50_ms'],p95_ms=run['total']['p95_ms'],p99_ms=run['total']['p99_ms'],
            processed_frames=run['processed_frames'],measured_frames=run['measured_frames'],
            live_mps_bytes=run['memory']['sampled_peak_mps_live_bytes'],driver_mps_bytes=run['memory']['sampled_peak_mps_driver_bytes'],
            paging_before=run['paging_before'],paging_after=run['paging_after'],
            measurement_alias_of='',physical_measurement=row['measurement'])
        for name in ['cutie_inference']:
            for pctl in ['p50_ms','p95_ms']:r[name+'_'+pctl]=run['stages'][name][pctl]
        for name,d in run['internal_stages'].items():
            for pctl in ['mean_ms','p50_ms','p95_ms']:r[name+'_'+pctl]=d[pctl]
        timing_rows.append(r)
        if row['role']=='difficult':timing_rows.append(dict(r,sequence='broccoli_stress',measurement_alias_of='difficult'))
    frame_groups=defaultdict(list)
    component_groups=defaultdict(list)
    for f in frame_rows:frame_groups[f['stage'],f['size'],f['role'],f['component']].append(f)
    for q in quality_rows:component_groups[q['stage'],q['size'],q['role'],q['component']].append(q)
    aggregate_quality=[]
    for (stage,size,role,food),frames in frame_groups.items():
        runs=component_groups[stage,size,role,food]
        displacements=[f['centroid_displacement_pixels'] for f in frames if f['centroid_displacement_pixels'] is not None]
        aggregate_quality.append(dict(stage=stage,size=size,role=role,component=food,repetitions=len(runs),frames=len(frames),
            mean_iou=float(np.mean([f['iou'] for f in frames])),
            p05_iou=float(np.percentile([f['iou'] for f in frames],5)),worst_iou=min(f['iou'] for f in frames),
            mean_absolute_area_change_pixels=float(np.mean([f['absolute_area_change_pixels'] for f in frames])),
            mean_absolute_area_change_fraction=float(np.mean([f['absolute_area_change_fraction'] for f in frames])),
            mean_centroid_displacement_pixels=float(np.mean(displacements)) if displacements else None,
            max_disappeared_frames_per_run=max(q['disappeared_frames'] for q in runs),
            max_cc_difference_frames_per_run=max(q['cc_difference_frames'] for q in runs),
            mean_additional_merge_events_per_run=float(np.mean([q['additional_merge_count'] for q in runs])),
            max_merge_duration_frames=max([e['duration_frames'] for q in runs for e in q['additional_merge_events']] or [0]),
            identity_confusion_frames=sum(q['identity_confusion_frames'] for q in runs)))
    pareto=[]
    stage='final' if any(s['stage']=='final' for s in summaries) else 'screening'
    mode='full-pipeline' if stage=='final' else 'model-only'
    for size in [info['exact_max_internal_size']]+info['candidates']:
        timing=[by.get((stage,size,role,mode)) for role in ['primary','difficult']]
        if not all(timing):continue
        qual=[q for q in aggregate_quality if q['stage']=='screening' and q['size']==size]
        if not qual:continue
        stress=[q['stress'] for q in quality if q['stage']=='screening' and q['size']==size and q['role']=='difficult']
        corrected=[q for q in quality if q['stage']=='corrections' and q['size']==size]
        correction_pass=bool(corrected) and all(q['stress']['both_regions_retained_at_859'] and
            not q['stress']['bridge_persists_at_859'] and not q['stress']['low_coverage_frames'] and
            all(c['disappeared_frames']==0 and c['identity_confusion_frames']==0 for c in q['components']) for q in corrected)
        quality_pass=(min(q['mean_iou'] for q in qual)>=GATES['min_component_mean_iou'] and
            min(q['p05_iou'] for q in qual)>=GATES['min_component_p05_iou'] and
            min(q['worst_iou'] for q in qual)>=GATES['min_component_worst_iou'] and
            all(q['max_disappeared_frames_per_run']==0 and q['identity_confusion_frames']==0 for q in qual) and
            all(s['both_regions_retained_at_859'] and not s['bridge_persists_at_859'] and not s['low_coverage_frames'] for s in stress))
        pareto.append(dict(size=size,timing_stage=stage,mode=mode,
            fps=2/sum(1/t['mean_fps'] for t in timing),mean_frame_ms=float(np.mean([t['frame_time']['mean_ms'] for t in timing])),
            peak_mps_driver_bytes=max(t['peak_mps_driver_bytes'] for t in timing),
            min_component_mean_iou=min(q['mean_iou'] for q in qual),min_component_p05_iou=min(q['p05_iou'] for q in qual),
            worst_iou=min(q['worst_iou'] for q in qual),both_broccoli_regions_at_859=all(s['both_regions_retained_at_859'] for s in stress),
            persistent_bridge=any(s['bridge_persists_at_859'] for s in stress),quality_pass=quality_pass,
            correction_pass=correction_pass))
    baseline=next((p for p in pareto if p['size']==info['exact_max_internal_size']),None)
    for p in pareto:
        p['speedup']=p['fps']/baseline['fps'] if baseline else None
        p['nondominated']=not any(q is not p and q['fps']>=p['fps'] and
            q['min_component_p05_iou']>=p['min_component_p05_iou'] and q['peak_mps_driver_bytes']<=p['peak_mps_driver_bytes'] and
            (q['fps']>p['fps'] or q['min_component_p05_iou']>p['min_component_p05_iou'] or q['peak_mps_driver_bytes']<p['peak_mps_driver_bytes']) for q in pareto)
        p['promising']=p['size']!=info['exact_max_internal_size'] and p['speedup'] is not None and p['speedup']>=GATES['min_speedup'] and p['quality_pass'] and p['correction_pass']
    result=dict(baseline=info,acceptance_gates=GATES,minimum_region_pixels=MIN_REGION,
        role_alias={'broccoli_stress':'difficult, same physical measurement; not independent evidence'},
        metric_notice='Output divergence from accepted baseline, not ground-truth segmentation accuracy',
        summaries=summaries+alias_summaries,quality=quality,
        quality_aggregate=aggregate_quality+[dict(q,role='broccoli_stress',measurement_alias_of='difficult') for q in aggregate_quality if q['role']=='difficult'],pareto=pareto,
        correction_comparisons=correction_comparisons,raw_runs=raw,
        limitations=['Synchronized diagnostics perturb overlap; screening and final timings have different instrumentation',
                     'MPS allocator stage samples are not a true peak; shared system paging is not process attributed',
                     'M1 temperature/frequency and external application load are not controlled or directly measured'])
    write_json(root/'results.json',result)
    save_csv(root/'timings.csv',timing_rows)
    save_csv(root/'quality.csv',quality_rows+alias_quality)
    save_csv(root/'quality_aggregate.csv',aggregate_quality+[dict(q,role='broccoli_stress',measurement_alias_of='difficult') for q in aggregate_quality if q['role']=='difficult'])
    save_csv(root/'quality_frames.csv',frame_rows)
    save_csv(root/'pareto.csv',pareto)
    for s in sorted(summaries,key=lambda s:(s['stage'],s['size'],s['role'],s['mode'])):
        print(s['stage'],s['size'],s['role'],s['mode'],f"{s['mean_fps']:.3f} FPS",f"{s['speedup'] or 0:.3f}x")
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/cutie_resolution'))
    parser.add_argument('--manifest',type=Path,default=Path('benchmarks/cutie_resolution.yaml'))
    args=parser.parse_args();analyze(args.output,args.manifest)


if __name__=='__main__':main()
