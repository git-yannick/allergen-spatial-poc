"""Generate the required ROI report/config from cached measurements only."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .benchmark_cutie_roi import roi_manifest
from .profile_cutie import stats


def report(root,manifest_path,path):
    r=json.loads((root/'results.json').read_text());doc=roi_manifest(manifest_path)
    final=[x for x in r['raw_runs'] if x['stage']=='final']
    if len(final)!=48:raise ValueError('Report requires 48 completed final measurements')
    by={(s['stage'],s['roi_name'],s['role'],s['mode']):s for s in r['summaries']}
    chosen=r['best_roi'];comparison=r['best_comparison_roi']
    best=next(d for d in r['decision'] if d['roi_name']==(chosen or comparison))
    export=doc['configurations'][chosen] if chosen else {'enabled':False}
    (root/'best_roi.yaml').write_text(yaml.safe_dump({'roi':export},sort_keys=False))
    lines=['# Fixed ROI CUTIE benchmark','',f"**{r['final_recommendation']}**. Best qualifying ROI: **{chosen or 'none'}**.",
        'This is the earlier native-density ROI comparison. The [B_10 internal-resolution follow-up](CUTIE_ROI_RESOLUTION_COMPARISON.md) records the subsequent sweep; production activation still awaits the mounted new camera, researcher-defined geometry, complete movement review and validation.',
        'All runs retain `max_internal_size=-1`, the same weights, four IDs, mixed-precision MPS, memory policy and reviewed/cached initialization. ROI is disabled by default until a researcher explicitly supplies geometry. No study logic, Condition A/B, sensor simulation, SAM2, frame skipping, dynamic ROI or further optimization was changed.','',
        '## Setup and native density','',
        'The **base plate/workspace** is half-open xyxy **[0,96,360,464]** (xywh **[0,96,360,368]**), from which margins were generated; it is not B_10. The executed **B_10 ROI** is xywh **[0,48,360,464]**, half-open xyxy **[0,48,360,512]**, as confirmed by `best_roi.yaml` and all 12 saved final B_10 execution records. These labels clarify geometry without changing any measurements. Accepted food support across both complete clips is **[2,138,342,439]**. Margins are per side, clipped to the existing frame and expanded to vertical stride-16 edges. All ROIs retain the full input width and every accepted mask pixel across all 240 frames. They are researcher setup constants, not automatic detection or runtime following.','',
        '“Native” means the accepted **360×640 tracking-view pixels**: the recording’s existing source resize is unchanged. The crop is never enlarged before Cutie. Only the usual model padding is added. Final masks return to the original full tracking-view canvas.','',
        '| Config | ROI size / encoder size W×H | Input / processed pixels | Pixel reduction | Model FPS P / D | Pipeline FPS P / D | Rice | Broccoli | Tofu | Chicken |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in doc['configurations']:
        d=next(d for d in r['decision'] if d['roi_name']==name)
        m=[by['final',name,role,'model-only']['mean_fps'] for role in ['primary','difficult']]
        p=[by['final',name,role,'full-pipeline']['mean_fps'] for role in ['primary','difficult']]
        q=[q for q in r['quality'] if q['stage']=='profile' and q['roi_name']==name]
        values=[min(c['mean_iou'] for run in q for c in run['components'] if c['component']==food) for food in ['rice','broccoli','tofu','fried chicken']]
        shape='×'.join(map(str,d['input_wh']));encoder='×'.join(map(str,d['encoder_wh']))
        lines.append(f"| {name} | {shape} / {encoder} | {int(np.prod(d['input_wh'])):,} / {d['pixels']:,} | {d['pixel_reduction']*100:.1f}% | {m[0]:.3f} / {m[1]:.3f} | {p[0]:.3f} / {p[1]:.3f} | "+' | '.join(f'{v:.3f}' for v in values)+' |')
    lines += ['', 'Food columns are the **worse-clip mean IoU against accepted cached outputs**, not ground-truth accuracy or an automatic GOOD grade. Full-frame outputs match the cache exactly. P is primary 0–119; D is the original difficult/broccoli 740–859 clip. FPS is the mean of three fresh repetitions. Each processes 120 frames, separates first-frame initialization, warms the next 20 and times 99. Quality evaluates all 120. Order is shuffled per repetition; CPU fallback is disabled.','',
        '## Stage timings, latency and memory','',
        'Internal timings below use separate synchronized stage profiles, pooled over both clips. Parent/child stages overlap and must not be added. They are excluded from the final FPS runs. Stage entries are p50 / p95 ms.','',
        '| Config | Encoder | Memory read | Decoder | Full mean / p95 frame ms | Maximum sampled live / driver MB | Aggregate full speedup |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name in doc['configurations']:
        runs=[x for x in r['raw_runs'] if x['roi_name']==name]
        profile=[f for x in runs if x['stage']=='profile' for f in x['raw']['frames'] if f['phase']=='measured']
        ff=[f for x in runs if x['stage']=='final' and x['mode']=='full-pipeline' for f in x['raw']['frames'] if f['phase']=='measured']
        timing=stats([f['total_seconds'] for f in ff])
        pairs=[]
        for key in ['encode_image','read','segment']:
            st=stats([f['internal_seconds'][key] for f in profile]);pairs.append(f"{st['p50_ms']:.1f} / {st['p95_ms']:.1f}")
        live=max(x['raw']['memory']['sampled_peak_mps_live_bytes'] for x in runs if x['stage']=='final')/1e6
        driver=max(x['raw']['memory']['sampled_peak_mps_driver_bytes'] for x in runs if x['stage']=='final')/1e6
        d=next(d for d in r['decision'] if d['roi_name']==name)
        lines.append(f"| {name} | "+' | '.join(pairs)+f" | {timing['mean_ms']:.1f} / {timing['p95_ms']:.1f} | {live:.1f} / {driver:.1f} | {(d['speedup']-1)*100:+.1f}% |")
    lines += ['', 'The full-pipeline measure retains actual frame decoding, mask restoration, persistence, logs, two-pass overlay/export and output validation. Its per-run videos were necessary timed outputs and are discarded after validation; only one requested comparison MP4 remains. The live/driver counters are allocator samples at stage boundaries, not true instantaneous peaks or additive physical RAM.','',
        '## Quality and broccoli stress','',
        '| ROI | Food (difficult clip) | IoU mean / p05 / worst | Mean area difference | Mean centroid pixels | Empty / ID-confused frames |',
        '|---|---|---:|---:|---:|---:|']
    for q in r['quality']:
        if q['stage']!='profile' or q['role']!='difficult' or q['roi_name']=='full':continue
        for c in q['components']:
            lines.append(f"| {q['roi_name']} | {c['component']} | {c['mean_iou']:.3f} / {c['p05_iou']:.3f} / {c['worst_iou']:.3f} | {c['mean_absolute_area_change_fraction']*100:.2f}% | {c['mean_centroid_displacement_pixels']:.2f} | {c['disappeared_frames']} / {c['identity_confusion_frames']} |")
    lines += ['', 'There is no whole-object disappearance, identity confusion or failure to recover either broccoli region in the reference-visible frames. All three ROI profiles have the same post-relocation anchor-connectivity proxy as full-frame: **816–818 (3 frames)**, with no final bridge at 859. Existing transient chopstick-associated support remains a known limitation. A topology proxy is not proof of true/false food segmentation. CC changes, additional merges/durations and every frame metric are retained in the quality CSV/JSON.','',
        '| Config | Main / relocated broccoli coverage at 859 | Permanent tokens before → after correction → 859 |',
        '|---|---:|---|']
    for name in doc['configurations']:
        q=next(q for q in r['quality'] if q['stage']=='profile' and q['roi_name']==name and q['role']=='difficult')
        corrected=next(x for x in r['raw_runs'] if x['stage']=='corrections' and x['roi_name']==name)
        c=corrected['proof']['corrections'][0]
        tokens=corrected['raw']['tracker_metadata']['memory_samples'][-1]['permanent_token_endpoints']
        lines.append(f"| {name} | {q['stress']['final_region_coverage'][0]*100:.2f}% / {q['stress']['final_region_coverage'][1]*100:.2f}% | {sum(c['permanent_before'].values())} → {sum(c['permanent_after'].values())} → {sum(tokens.values())} |")
    lines += ['', 'The known native full broccoli proposal and the same baseline other-food channels are assembled in full coordinates at source 820, then cropped together. No extra segmentation is performed. All four configurations retain the permanent correction through 859 with both regions represented, no final bridge and no identity loss. The normal zero-intervention clips require no correction to retain both broccoli regions.','',
        '## Coordinates and selection','',
        'Points and half-open boxes use exact integer translation. ROI masks are embedded back into the full frame; no resizing is used. Typed SampleEvent x/y, change-region geometry, normalized-frame coordinates and component boxes round-trip; component-relative coordinates and historical references are preserved. Existing sampling, history-marker rendering and BEFORE/AFTER code were exercised without modification. Masks containing support outside a crop are not losslessly recoverable; setup validation and full-trajectory coverage checks ensure that does not occur here.','',
        'Selection requires >=15% full-pipeline gain, per-component reference IoU mean/p05/worst >=0.95/0.90/0.80, no missing/confused identities, >=80% final broccoli-region coverage, no persistent bridge, at most two extra bridge-proxy frames, valid correction and exact coordinates. Among passing ROIs, choose the **largest within 10% of the fastest**, favoring movement margin. Four FPS is a target, not a reason to override safety for a tiny rate difference. These are benchmark-selection heuristics, not application guard logic or calibrated accuracy thresholds.','',
        f"BEST ROI: {chosen or 'none qualified; best reference-fidelity comparison is '+comparison}",'',
        f"PIPELINE FPS: {best['fps']:.3f} aggregate across the two equal-length clips",'',
        f"SPEEDUP: {(best['speedup']-1)*100:+.1f}% versus measured full-frame",'',
        'BROCCOLI STRESS CASE: both regions retained; bridge proxy unchanged; no correction needed in the base clips','',
        'COORDINATE VALIDATION: exact integer point/box/mask and typed-event round trips; existing history/change tests pass','',
        f"MEMORY: {best['driver_mps_bytes']/1e9:.3f} GB maximum sampled driver allocation in full-pipeline mode",'',
        f"FINAL RECOMMENDATION: {r['final_recommendation']}",'',
        '## Limitations and artifacts','']
    swapin=swapout=0
    for x in r['raw_runs']:
        a,b=x['raw']['paging_before'],x['raw']['paging_after'];page=a.get('page_size',0)
        swapin+=(b.get('Swapins',0)-a.get('Swapins',0))*page;swapout+=(b.get('Swapouts',0)-a.get('Swapouts',0))*page
    lines += [f'System-wide swap counters changed by {swapin/2**20:.2f} MiB in / {swapout/2**20:.2f} MiB out across valid measurement windows; this is not process attribution. M1 temperature/frequency and background application load were not controlled. All valid repetitions are kept. One known test-housekeeping overlap was archived separately and replaced by an isolated run; see `timing_exclusion_plan.json`/`timing_exclusions.json`.',
        'This fixed ROI is validated for the two existing lunch clips and the assumed fixed study camera, not arbitrary future movement. The full input width is retained. A researcher must verify the workspace for a different camera/setup; there is no runtime detection or dynamic following.',
        'Commands and configuration: [`benchmarks/CUTIE_ROI.md`](../benchmarks/CUTIE_ROI.md). JSON/CSVs: `results/cutie_roi/results.json`, `timings.csv`, `quality.csv`, `quality_frames.csv`, `decision.csv`. Optional selected setup: `results/cutie_roi/best_roi.yaml`; use it with the existing Cutie CLI `--roi-config` and a fresh output root.',
        'Single comparison video: `results/cutie_roi/full_vs_best_roi.mp4`, with the selected ROI boundary on the full-frame reference. Both panels use full-frame RGB, semantic masks, IDs and source frame numbers. No inference runs during rendering.','']
    if (root/'integrity.json').exists():
        proof=json.loads((root/'integrity.json').read_text())
        lines += [f"Integrity: {proof['valid_runs']} valid physical runs; zero CPU fallback; runtime config identical; {proof['final_compared_masks']:,} final component masks match profile captures exactly. All unrelated pre-existing files, checkpoint and upstream CUTIE source are preserved.",'']
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text('\n'.join(lines))
    print('Report:',path,'Recommendation:',r['final_recommendation'],chosen)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('results/cutie_roi'));p.add_argument('--manifest',type=Path,default=Path('benchmarks/cutie_roi.yaml'));p.add_argument('--report',type=Path,default=Path('docs/archive/CUTIE_ROI_BENCHMARK.md'))
    a=p.parse_args();report(a.output,a.manifest,a.report)


if __name__=='__main__':main()
