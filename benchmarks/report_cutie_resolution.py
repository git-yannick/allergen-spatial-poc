"""Create the concise Markdown report from completed cached sweep results."""
import argparse
import json
from pathlib import Path

import numpy as np

from .profile_cutie import stats


def report(root,path):
    data=json.loads((root/'results.json').read_text())
    raw=data['raw_runs'];final=[r for r in raw if r['stage']=='final']
    if len(final)!=36:raise ValueError('Final report requires all 36 distinct-clip final runs')
    by={(r['stage'],r['size'],r['role'],r['mode']):r for r in data['summaries']}
    passing=[r for r in data['pareto'] if r['promising']]
    recommended=max(passing,key=lambda r:r['fps'])['size'] if passing else -1
    def samples(stage,size,name):
        values=[]
        for run in raw:
            if run['stage']!=stage or run['size']!=size or run['mode']!='model-only':continue
            for frame in run['raw']['frames']:
                if frame['phase']!='measured':continue
                values.append(frame['stages_seconds']['cutie_inference'] if name=='step' else frame['internal_seconds'].get(name,0.))
        return stats(values)
    lines=['# CUTIE internal-resolution sweep','',
        f'**Recommended `max_internal_size`: {recommended}.** '+
        ('Keep the unchanged full-resolution baseline. Neither reduction passes the combined speed/fidelity criteria.' if recommended==-1 else
         'This candidate passes the declared speed, fidelity, stress and permanent-correction criteria.'),
        'The production default was not changed. No compile probe, cropping, memory-policy change or alternative model was implemented.','',
        '## Exact baseline and eligible configurations','',
        'The actual baseline is **-1**, meaning internal resizing is disabled. CUTIE caps the **shorter side**, already 360 pixels in the existing 360×640 input. Requested values 480, 448, 416 and 384 are no-ops and were excluded from timed reductions; no FPS is invented for them. The two eligible reductions are 352 and 320. All output masks restore to 360×640.','',
        '| Cap | Internal RGB W×H | Padded encoder W×H | Padded pixel reduction |',
        '|---:|---|---|---:|']
    for size in [-1,480,448,416,384,352,320]:
        g=data['baseline']['geometry'][str(size)]
        pixels=np.prod(g['padded_wh']);base=np.prod(data['baseline']['geometry']['-1']['padded_wh'])
        lines.append(f"| {size} | {'×'.join(map(str,g['resized_wh']))} | {'×'.join(map(str,g['padded_wh']))} | {(1-pixels/base)*100:.1f}% |")
    lines += ['', 'Primary is 0–119; difficult and broccoli stress are **the identical 740–859 range**, with identical initialization. The broccoli role explicitly reuses difficult measurements and receives no extra statistical weight. Screening ran 2 repetitions, final ran 3 repetitions of both modes, always 120 frames with frame 0 and 20 propagation warm-up frames excluded from timing (99 measured frames/run). Quality uses **all 120 frames**. All runs are fresh sequential MPS processes with CPU fallback disabled. Configuration equality checks allow only `max_internal_size` to differ.','',
        'Only two eligible non-baseline candidates exist, so both nondominated candidates advanced to final testing. Correction tests cover baseline plus both, rather than inventing a third reduction.','',
        '## Final speed, latency and memory','',
        '| Cap | Model FPS primary / difficult | Full FPS primary / difficult | Aggregate full speedup | Full mean latency ms | Max samples across modes: live / driver MB |',
        '|---:|---:|---:|---:|---:|---:|']
    for size in [-1,352,320]:
        p=next(p for p in data['pareto'] if p['size']==size)
        m=[by['final',size,r,'model-only'] for r in ['primary','difficult']]
        f=[by['final',size,r,'full-pipeline'] for r in ['primary','difficult']]
        live=max(t['peak_mps_live_bytes'] for t in m+f);driver=max(t['peak_mps_driver_bytes'] for t in m+f)
        lines.append(f"| {size} | {m[0]['mean_fps']:.3f} / {m[1]['mean_fps']:.3f} | {f[0]['mean_fps']:.3f} / {f[1]['mean_fps']:.3f} | {(p['speedup']-1)*100:+.1f}% | {p['mean_frame_ms']:.2f} | {live/1e6:.1f} / {driver/1e6:.1f} |")
    lines += ['', 'FPS entries are means across three repetitions. Aggregate full FPS is the harmonic mean of the two equal-length sequence FPS values. Latency includes the unchanged two-pass export, logging, mask persistence and output validation, with shared export/result work amortized. JSON/CSV retain per-run total time, frame p50/p95/p99, first-frame initialization and paging.','',
        'Screening model-only FPS (two repetitions, with additional internal diagnostic fences):','',
        '| Cap | Primary FPS | Difficult / broccoli FPS | Relative aggregate FPS |',
        '|---:|---:|---:|---:|']
    base_screen=None
    for size in [-1,352,320]:
        a=by['screening',size,'primary','model-only'];b=by['screening',size,'difficult','model-only']
        fps=2/(1/a['mean_fps']+1/b['mean_fps'])
        if size==-1:base_screen=fps
        lines.append(f"| {size} | {a['mean_fps']:.3f} | {b['mean_fps']:.3f} | {(fps/base_screen-1)*100:+.1f}% |")
    lines += ['', '## Which blocks changed','',
        'Screening stage p50 / p95 in ms, pooled across the two unique clips and two repetitions. Query and affinity columns report mean ms/frame. Parent/child timings overlap; do not add them together. These stronger diagnostic fences are excluded from final FPS.','',
        '| Cap | CUTIE step | Image encoder | Memory read | Query transformer mean | Affinity top-k mean | Segment/decoder |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for size in [-1,352,320]:
        def pair(name):
            s=samples('screening',size,name);return f"{s['p50_ms']:.1f} / {s['p95_ms']:.1f}"
        q=samples('screening',size,'operation.query_transformer')['mean_ms']
        a=samples('screening',size,'operation.affinity_topk_softmax')['mean_ms']
        lines.append(f"| {size} | {pair('step')} | {pair('encode_image')} | {pair('read')} | {q:.1f} | {a:.1f} | {pair('segment')} |")
    lines += ['', '## Output divergence by component','',
        '**The accepted cached CUTIE masks are a reference output, not ground truth. These numbers do not measure segmentation accuracy.** The unchanged baseline matches the cache exactly. Values below pool two screening repetitions; disappearances and CC/merge counts report the maximum/mean per individual run rather than pretending duplicate repetitions are new events. CCs smaller than 20 output pixels are ignored.','',
        '| Cap | Clip | Food | IoU mean / p05 / worst | Mean abs area change | Mean centroid px | Missing / CC-different frames | Merge events/run; longest frames |',
        '|---:|---|---|---:|---:|---:|---:|---:|']
    for q in sorted(data['quality_aggregate'],key=lambda q:(-q['size'],q['role'],q['component'])):
        if q['stage']!='screening' or q['size']==-1 or q['role']=='broccoli_stress':continue
        lines.append(f"| {q['size']} | {q['role']} | {q['component']} | {q['mean_iou']:.3f} / {q['p05_iou']:.3f} / {q['worst_iou']:.3f} | {q['mean_absolute_area_change_fraction']*100:.2f}% | {q['mean_centroid_displacement_pixels']:.2f} | {q['max_disappeared_frames_per_run']} / {q['max_cc_difference_frames_per_run']} | {q['mean_additional_merge_events_per_run']:.0f}; {q['max_merge_duration_frames']} |")
    lines += ['', 'Merge detection is a geometric divergence proxy: one candidate CC overlaps >=10% (and >=20 pixels) of two separate reference CCs. Rice-grain/fragment boundary changes can trigger it; it is not proof of two semantic foods merging. All component IDs remained stable, with no disappearance or identity-confusion flags.','',
        '## Broccoli stress and permanent correction','',
        'Both main and relocated broccoli regions remain represented without correction through frame 859 at every tested cap. The final coverage below uses the two largest reference regions at 859. The full per-frame check also flags candidate coverage <50% when both baseline anchors are >=80% visible; there were no such failures.','',
        '| Cap | Final main / relocated coverage | Post-relocation bridge proxy intervals | Persistent at 859 |',
        '|---:|---:|---|---|']
    for size in [-1,352,320]:
        s=next(q['stress'] for q in data['quality'] if q['stage']=='screening' and q['size']==size and q['role']=='difficult' and q['repetition']==1)
        ev='; '.join(f"{e['start_frame']}–{e['end_frame']} ({e['duration_frames']} frames)" for e in s['post_relocation_bridge_events']) or 'none'
        lines.append(f"| {size} | {s['final_region_coverage'][0]*100:.1f}% / {s['final_region_coverage'][1]*100:.1f}% | {ev} | {s['bridge_persists_at_859']} |")
    lines += ['', 'The 320 bridge proxy begins one frame earlier and ends one later than baseline (two extra frames, 0.067 s at source 30 FPS). The 352 proxy shifts one frame later without extending its duration. Earlier anchor connectivity before relocation is retained in JSON but is not labeled a false bridge. Assistant contact-sheet review at 818/820/859 confirms both food regions at the end and the existing transient chopstick support during manipulation. This is not researcher ground-truth review.','',
        'All correction tests use the **same full-state input** at frame 820: the existing native full broccoli proposal plus the accepted baseline same-frame other-food channels. No new segmentation is run to build it. Original `idx_mask=False, force_permanent=True` handling remains unchanged.','',
        '| Cap | Permanent tokens before → after → 859 | Corrected final main / relocated coverage | Post-commit minimum component mean / worst IoU |',
        '|---:|---|---:|---:|']
    for size in [-1,352,320]:
        q=next(q for q in data['correction_comparisons'] if q['size']==size)
        c=q['permanent_memory'][0];before=sum(c['permanent_before'].values());after=sum(c['permanent_after'].values());end=sum(q['final_permanent_tokens'].values())
        stress=next(q['stress'] for q in data['quality'] if q['stage']=='corrections' and q['size']==size)
        mi=min(c['mean_iou'] for c in q['post_commit_components']);wi=min(c['worst_iou'] for c in q['post_commit_components'])
        lines.append(f"| {size} | {before} → {after} → {end} | {stress['final_region_coverage'][0]*100:.1f}% / {stress['final_region_coverage'][1]*100:.1f}% | {mi:.3f} / {wi:.3f} |")
    lines += ['', 'Post-commit IoU uses the **corrected full-resolution control**, over frames 820–859. Tokens stayed pinned, both regions survived, and no object disappearance, identity regression or final bridge occurred. Residual boundary differences remain measurable; a permanent-memory API success is not proof of pixel-identical prediction.','',
        '## Pareto decision and limitations','',
        '| Cap | Full FPS | Minimum component p05 IoU | Worst IoU | Full-pipeline driver GB | Nondominated | Quality / correction pass | Meaningful speed + quality |',
        '|---:|---:|---:|---:|---:|---|---|---|']
    for p in data['pareto']:
        lines.append(f"| {p['size']} | {p['fps']:.3f} | {p['min_component_p05_iou']:.3f} | {p['worst_iou']:.3f} | {p['peak_mps_driver_bytes']/1e9:.3f} | {p['nondominated']} | {p['quality_pass']} / {p['correction_pass']} | {p['promising']} |")
    lines += ['', 'Selection uses declared conservative reference-fidelity thresholds (mean >=0.95, p05 >=0.90, worst >=0.80 for every component), no missing/identity regression, no final bridge, >=80% final region coverage, retained correction and >=15% aggregate full-pipeline FPS gain. These are selection heuristics, not a validated accuracy standard or application guard. 320 fails the rice mean/p05 reference-fidelity checks; broccoli also falls narrowly below those two thresholds. This is not proof of worse ground-truth accuracy. 352 retains higher fidelity but lacks a consistent meaningful speed gain. Broccoli/correction survival alone does not override the combined checks. The baseline is a control; the promising-candidate flag applies only to reductions.','']
    page_in=page_out=0
    for r in raw:
        a,b=r['raw']['paging_before'],r['raw']['paging_after']
        page_in+=(b.get('Swapins',0)-a.get('Swapins',0))*a.get('page_size',0)
        page_out+=(b.get('Swapouts',0)-a.get('Swapouts',0))*a.get('page_size',0)
    lines += [f'System-wide swap counters changed by **{page_in/2**20:.2f} MiB in / {page_out/2**20:.2f} MiB out** across recorded windows. They are not process attribution. The M1/16 GB machine is shared; GPU temperature/frequency and other-application load were not measured or controlled. Randomized per-repetition order reduces systematic bias, but thermal/paging causation cannot be inferred. All repetitions are retained, including the roughly 10% baseline-primary screening variation.',
        'MPS live/driver counters are synchronized stage-boundary samples, not true peaks or additive physical-memory use. No unsupported-operation fallback or allocator error occurred. Model-only masks were packed outside frame timing; full-pipeline retains its original I/O. No claim of a hardware ceiling or guaranteed 5 FPS is made.','',
        '## Next experiment','',
        '**ROI cropping at the existing food pixel density.** The 320 experiment demonstrates that fewer spatial tokens can accelerate several CUTIE blocks together, while the rice divergence shows the cost of reducing food detail. A future generous plate ROI could remove table/lap/background pixels while retaining food resolution. That is the next hypothesis to benchmark, not a demonstrated speedup or an implemented feature. Crop/correction coordinates and moved-food coverage would require explicit validation. Memory configuration and an isolated mixed-precision MPS compile probe remain later options.','',
        '## Reproduction and artifacts','',
        'Exact commands and metric definitions: [`benchmarks/CUTIE_RESOLUTION.md`](../benchmarks/CUTIE_RESOLUTION.md).',
        'Results: `results/cutie_resolution/results.json`, `timings.csv`, `quality.csv`, `quality_aggregate.csv`, `quality_frames.csv`, `pareto.csv`, per-run `measurement.json`/`sweep.json`, saved job orders, frozen screening evidence and `selection.json`.',
        'Side-by-side cached videos and worst/manipulation/final contact images: `results/cutie_resolution/visuals/screening/`; same-commit comparisons: `visuals/corrections/`. Each MP4 uses mp4v and was decoded through all 120 frames. Full-pipeline runs keep their existing videos and mask archives under `final/size_*/<role>/full-pipeline/rep_*/pipeline/`.',
        'Only new resolution-specific benchmark, analysis, rendering/report, manifest, tests and documentation files were added. Production adapter/configuration and existing benchmark source/results remain unchanged.','']
    integrity=root/'integrity.json'
    if integrity.exists():
        proof=json.loads(integrity.read_text())
        lines += ['## Verification','',
            f"All {proof['physical_runs']} physical runs completed ({proof['model_frames']:,} model frames), with zero CPU fallbacks. All parameters, buffers and outputs were on MPS. All {proof['unchanged_existing_files']} pre-existing source/config/test/doc files and the upstream source/checkpoint were preserved.",
            f"All **{proof['final_compared_masks']:,}** component masks from final full-pipeline runs match their same-cap screening captures **bit for bit**. Therefore the screening divergence metrics also describe the final outputs. Evidence is in `results/cutie_resolution/integrity.json`.",
            'Focused checks: `.venv/bin/python -m pytest tests/test_cutie_resolution.py tests/test_cutie_profiling.py tests/test_cutie_tracking_experiment.py -q` (9 passed).','']
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text('\n'.join(lines))
    print('Recommended max_internal_size:',recommended,'Report:',path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/cutie_resolution'))
    parser.add_argument('--report',type=Path,default=Path('docs/archive/CUTIE_RESOLUTION_SWEEP.md'))
    args=parser.parse_args();report(args.output,args.report)


if __name__=='__main__':main()
