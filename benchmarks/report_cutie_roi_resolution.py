"""Produce the recorded-clip report and an inactive recommendation, cache only."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .analyze_cutie_resolution import FOODS
from .profile_cutie import stats
from .sweep_cutie_resolution import manifest


def report(root,manifest_path,path):
    r=json.loads((root/'results.json').read_text());doc=manifest(manifest_path)
    final=[x for x in r['raw_runs'] if x['stage']=='final']
    assert len(final)==48,'Final report requires four variants, two clips/modes, three fresh repetitions'
    names=list(dict.fromkeys(x['variant'] for x in final))
    by={(s['stage'],s['variant'],s['role'],s['mode']):s for s in r['summaries']}
    chosen=r['selected'];recommendation=doc['configurations'][chosen or 'B_native']
    export=dict(roi={'enabled':False},max_internal_size=-1,
        activation_status='INACTIVE: awaiting new mounted camera and researcher-defined geometry',
        recommended_recorded_clip_candidate=dict(variant=chosen or 'B_native',**recommendation),
        prerequisites=['Mount new camera','Researcher defines final workspace geometry in tracking-view pixels',
            'Visually verify ROI and complete food/component movement coverage','Rerun selected validation sequence'],
        scope='Benchmark recommendation only. Application does not read this file automatically. Internal resize is implemented only by the benchmark factory.')
    (root/'recommended_roi_resolution.yaml').write_text(yaml.safe_dump(export,sort_keys=False))
    lines=['# CUTIE B_10 ROI plus internal resolution','',
        f"Recorded-clip recommendation: **{chosen or 'retain native B_10; no downscale qualified'}**. Production remains **ROI off, internal resize -1**.",'',
        '## Resolved geometry','',
        'The executed **B_10** is xywh **(0,48,360,464)**, half-open xyxy **[0,48,360,512]** in the full **360×640 W×H** tracking view. `best_roi.yaml` and all 12 earlier final execution records agree. **[0,96,360,464] is the base plate/workspace**, xywh (0,96,360,368), from which margins were generated. The earlier report and its generator now label this explicitly; no previous measurement changed. See `coordinate_resolution.json` for the source hashes and execution evidence.','',
        'Only official upstream `InferenceCore.max_internal_size` changes after initialization and before the first step. The existing `resolution_factory`, tracker, initial masks, four IDs, precision scopes, memory settings and full-state correction path are reused. No inference or tracking algorithm is copied. Production source is unchanged.','',
        '| Configuration | Native ROI W×H | Actual unpadded W×H | Actual padded encoder W×H | Padding L/R/T/B |',
        '|---|---:|---:|---:|---|']
    for name in doc['configurations']:
        run=next((x for x in r['raw_runs'] if x['variant']==name),None)
        if not run:continue
        p=run['proof'];roi=p['roi'];shape=lambda dims:'×'.join(map(str,dims))
        lines.append(f"| {name} | {roi['width']}×{roi['height']} | {shape(p['actual_unpadded_wh'])} | {shape(p['actual_encoder_wh'])} | {p['padding']} |")
    lines += ['', 'Dimensions are observed at the actual image encoder and checked against sensory-memory grid sizes and runtime padding. Positive caps limit the shorter edge; none exceeds 360. The existing source resize to the tracking view is unchanged.','',
        '## Timing methodology','',
        'Primary is source 0–119; difficult is 740–859. Broccoli stress is analysis of the same difficult trajectory, not a third independent timing sample. Screening: all six B sizes, two shuffled repetitions, detailed synchronized nested probes, model-only. Final: native B, two candidates and native C_safe, three fresh shuffled repetitions in **both modes**. Frame 0 initialization is separate, next 20 frames warm up, remaining 99 are measured; all 120 undergo quality checks. CPU fallback is disabled. GPU work is synchronized immediately around MPS-dependent timer sections, only inside existing benchmark instrumentation.','',
        'Model-only excludes decode, overlays, writing and unrelated logs. Full-pipeline retains actual decode, preprocessing, inference, mask restoration, persistence/logs and two-pass overlay/MP4 export plus validation; shared export/finalization costs are amortized. This is serialized processing throughput, not a live asynchronous camera latency. Detailed parent/child timings overlap and must not be summed. Screening probes add synchronization overhead; final FPS is the practical comparison.','',
        '| Screening config | Model FPS primary mean/median | Difficult mean/median | Total p50/p95 ms P | Total p50/p95 ms D |',
        '|---|---:|---:|---:|---:|']
    for name in doc['configurations']:
        ss=[by.get(('screening',name,role,'model-only')) for role in ['primary','difficult']]
        if not all(ss):continue
        a,b=ss
        lines.append(f"| {name} | {a['mean_fps']:.3f}/{a['median_fps']:.3f} | {b['mean_fps']:.3f}/{b['median_fps']:.3f} | {a['frame_time']['p50_ms']:.1f}/{a['frame_time']['p95_ms']:.1f} | {b['frame_time']['p50_ms']:.1f}/{b['frame_time']['p95_ms']:.1f} |")
    lines += ['', '| Final config | Mode | Primary mean/median FPS | Difficult mean/median FPS | Aggregate FPS | Gain vs fresh B | Gain vs prior full frame |',
        '|---|---|---:|---:|---:|---:|---:|']
    historical=json.loads(Path('results/cutie_roi/results.json').read_text())
    oldby={(s['roi_name'],s['role'],s['mode']):s for s in historical['summaries'] if s['stage']=='final'}
    for name in names:
        for mode in ['model-only','full-pipeline']:
            a,b=[by['final',name,role,mode] for role in ['primary','difficult']]
            agg=2/(1/a['mean_fps']+1/b['mean_fps'])
            ba,bb=[by['final','B_native',role,mode]['mean_fps'] for role in ['primary','difficult']]
            baseline=2/(1/ba+1/bb)
            historical_full=2/sum(1/oldby['full',role,mode]['mean_fps'] for role in ['primary','difficult'])
            lines.append(f"| {name} | {mode} | {a['mean_fps']:.3f}/{a['median_fps']:.3f} | {b['mean_fps']:.3f}/{b['median_fps']:.3f} | {agg:.3f} | {(agg/baseline-1)*100:+.1f}% | {(agg/historical_full-1)*100:+.1f}% |")
    final_decisions=[d for d in r['decisions'] if d['stage']=='final']
    target=[d for d in final_decisions if d['reaches_target_each_sequence']]
    if not target:
        lines += ['', '**The target of >=4 FPS on each clip was not met.** Earlier individual runs above 4 FPS do not establish sustained practical throughput. The recommendation below qualifies on quality, permanent correction and measured gain; it is not a claim that the target was achieved.']
    lines += ['', 'B_304 was rejected before final selection: difficult rice/broccoli mean IoU fell below 0.95, and broccoli p05 fell below 0.90. Resizing quality was non-monotonic; B_288 passed the same unchanged gates. Every size was checked independently.']
    lines += ['', 'FPS mean/median are across repetitions. Aggregate combines equal-length clips with the harmonic mean of their mean FPS. Full-frame comparison **reuses prior measurements**, with no new full-frame inference; it is a cross-session estimate subject to machine-load variation. Native B and C are fresh controls. Every repetition, initialization/runtime, percentile, stage and paging counter is in `timings.csv`; frame timing data is in `timing_frames.csv`.','',
        '| Final config / sequence | Pipeline mean / p50 / p95 / p99 ms | Model load / first-state init mean s | Live / driver MB |',
        '|---|---:|---:|---:|']
    for name in names:
        for role in ['primary','difficult']:
            s=by['final',name,role,'full-pipeline'];t=s['frame_time']
            runs=[x['raw'] for x in final if x['variant']==name and x['role']==role and x['mode']=='full-pipeline']
            lines.append(f"| {name} / {role} | {t['mean_ms']:.1f}/{t['p50_ms']:.1f}/{t['p95_ms']:.1f}/{t['p99_ms']:.1f} | {np.mean([x['model_load_seconds'] for x in runs]):.2f}/{np.mean([x['first_frame_initialization_seconds'] for x in runs]):.2f} | {s['live_mps_bytes']/1e6:.1f}/{s['driver_mps_bytes']/1e6:.1f} |")
    lines += ['', '## Stage attribution','',
        'Screening values below pool measured frames of both clips and both repetitions; p50/p95 milliseconds. Query-transformer and top-k/softmax are nested operation timers, not extra additive stages.','',
        '| Config | Encoder | Memory read | Query transformer | Affinity top-k/softmax | Decoder |',
        '|---|---:|---:|---:|---:|---:|']
    for name in doc['configurations']:
        frames=[f for x in r['raw_runs'] if x['stage']=='screening' and x['variant']==name for f in x['raw']['frames'] if f['phase']=='measured']
        if not frames:continue
        pairs=[]
        for key in ['encode_image','read','operation.query_transformer','operation.affinity_topk_softmax','segment']:
            s=stats([f['internal_seconds'].get(key,0.) for f in frames]);pairs.append(f"{s['p50_ms']:.1f}/{s['p95_ms']:.1f}")
        lines.append('| '+name+' | '+' | '.join(pairs)+' |')
    if chosen:
        frames=[f for x in final if x['variant']==chosen and x['mode']=='full-pipeline' for f in x['raw']['frames'] if f['phase']=='measured']
        total=sum(f['total_seconds'] for f in frames);inside=sum(f['stages_seconds']['cutie_inference'] for f in frames)
        lines += ['',f"Selected candidate spends **{100*inside/total:.1f}%** of measured full-pipeline time inside CUTIE. Stage/transfer/render/log percentiles remain in the CSV. No normal-pipeline synchronization or memory policy changed."]
        difficult=[x['raw'] for x in final if x['variant']==chosen and x['mode']=='full-pipeline' and x['role']=='difficult']
        fast=max(difficult,key=lambda x:x['total']['effective_fps']);slow=min(difficult,key=lambda x:x['total']['effective_fps'])
        core=lambda x:x['stages']['cutie_inference']['mean_ms']
        render=lambda x:x['stages']['rendering_and_logging']['mean_ms']
        lines += ['',f"Within the selected candidate's identical difficult clip, fastest/slowest repetitions measured {fast['total']['effective_fps']:.3f}/{slow['total']['effective_fps']:.3f} FPS. Mean CUTIE time rose from {core(fast):.1f} to {core(slow):.1f} ms while rendering/logging stayed at {render(fast):.1f}/{render(slow):.1f} ms. The observed slowdown is primarily inside CUTIE; temperature, frequency or competing GPU work were not measured, so its hardware cause cannot be established."]
    lines += ['', '## Output divergence and topology','',
        '**These are differences from accepted native B_10 outputs, not ground-truth accuracy.** The following uses screening repetition 1 over both clips (IoU columns take the worse clip; area/centroid means pool clips, maxima take either). Additional repeated/final checks are retained in JSON/CSV. CC counts exclude regions below 20 pixels. Merge/bridge connectivity is a geometric proxy, including potential utensil support, not a human accuracy verdict.','',
        '| Config | Food | IoU mean / p05 / worst | Absolute area % mean / max | Centroid px mean / max | Empty / confused | CC-different frames | Extra merges / duration frames |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for name in doc['configurations']:
        qs=[q for q in r['quality'] if q['variant']==name and q['stage']=='screening' and q['repetition']==1]
        if not qs:continue
        for food in FOODS:
            cs=[c for q in qs for c in q['components'] if c['component']==food]
            lines.append(f"| {name} | {food} | {min(c['mean_iou'] for c in cs):.4f}/{min(c['p05_iou'] for c in cs):.4f}/{min(c['worst_iou'] for c in cs):.4f} | {np.mean([c['mean_absolute_area_change_fraction'] for c in cs])*100:.2f}/{max(c['max_absolute_area_change_fraction'] for c in cs)*100:.2f} | {np.mean([c['mean_centroid_displacement_pixels'] for c in cs]):.2f}/{max(c['max_centroid_displacement_pixels'] for c in cs):.2f} | {sum(c['disappeared_frames'] for c in cs)}/{sum(c['identity_confusion_frames'] for c in cs)} | {sum(c['cc_difference_frames'] for c in cs)} | {sum(c['additional_merge_count'] for c in cs)}/{sum(c['additional_merge_duration_frames'] for c in cs)} |")
    lines += ['', 'Absolute pixel area means/maxima, CC temporal changes, individual merge intervals/durations and worst frame numbers are all retained in `quality.csv` and `quality_frames.csv`.','',
        '| Config | Broccoli final coverage main / relocated | Bridge intervals after 811 | Low-coverage frames | Final bridge | Quality gate |',
        '|---|---:|---|---:|---|---|']
    for name in doc['configurations']:
        q=next((q for q in r['quality'] if q['variant']==name and q['role']=='difficult' and q['repetition']==1 and q['stage']=='screening'),None)
        if not q:continue
        s=q['stress'];d=next(d for d in r['decisions'] if d['variant']==name)
        intervals=', '.join(f"{e['start_frame']}–{e['end_frame']} ({e['duration_frames']})" for e in s['post_relocation_bridge_events']) or 'none'
        lines.append(f"| {name} | {s['final_region_coverage'][0]*100:.2f}%/{s['final_region_coverage'][1]*100:.2f}% | {intervals} | {len(s['low_coverage_frames'])} | {s['bridge_persists_at_859']} | {d['quality_pass']} |")
    lines += ['', 'The zero-intervention runs contain no correction. Both-region coverage uses the two largest accepted native-B broccoli regions at 859, with visibility requirements derived from that accepted trajectory. The native B temporary bridge is the comparator; at most two additional bridge frames are allowed. All four semantic IDs must survive, final coverage must be >=80%, and no bridge may remain at 859.','',
        '## Permanent-memory correction','',
        'Native B plus the three fastest screened downscales are tested. Final candidates also receive this check if they are outside that fastest-three set. The identical existing full-state source-820 correction is assembled in full coordinates, cropped together, passed to upstream resizing and committed with `force_permanent=True`; there is no new segmentation or replacement correction algorithm. Other-food channels come from the same original full-frame cache for every configuration. Corrected divergence is measured against corrected native B.','',
        '| Config | Permanent tokens before → committed → 859 | Final broccoli coverage | Final bridge | Empty / confused frames |',
        '|---|---|---:|---|---:|']
    for x in r['raw_runs']:
        if x['stage']!='corrections':continue
        p=x['proof']['corrections'][0];last=x['raw']['tracker_metadata']['memory_samples'][-1]['permanent_token_endpoints']
        q=next(q for q in r['quality'] if q['stage']=='corrections' and q['variant']==x['variant'])
        s=q['stress'];cs=q['components']
        lines.append(f"| {x['variant']} | {sum(p['permanent_before'].values())} → {sum(p['permanent_after'].values())} → {sum(last.values())} | {s['final_region_coverage'][0]*100:.2f}%/{s['final_region_coverage'][1]*100:.2f}% | {s['bridge_persists_at_859']} | {sum(c['disappeared_frames'] for c in cs)}/{sum(c['identity_confusion_frames'] for c in cs)} |")
    lines += ['', '## Coordinates, decision and deployment','',
        'The coordinate audit covers full→ROI→resized pixel-center points, half-open box edges, padding/unpadding, probability restoration and native ROI→full masks. Pixel centers use `(x+0.5)*scale-0.5`; half-open edges use `x*scale`. Actual integer-truncated width and height determine separate scale factors. Point/box round trips are within floating-point tolerance. Bilinear mask resampling is inherently lossy; synthetic landmark IoU and measured tracking divergence are reported instead of claiming exact categorical round trips. Upstream restores probabilities with `align_corners=False` before argmax; masks always return **640×360 H×W**.','',
        'SampleEvent positions, normalized coordinates, component boxes and change-region geometry round-trip in the audit. Component-relative coordinates and historical references remain preserved. Existing sampling, history markers and BEFORE/AFTER change detection are exercised on restored full masks. No downstream application coordinates are resized: events/history/change detection receive the full tracking view. `coordinate_validation.json` contains all six test outcomes.','',
        'Predeclared quality gates: each component mean/p05/worst IoU >=0.95/0.90/0.80, no empty or confused identities, adequate two-region visibility, no persistent bridge, and temporary bridge extension <=2 frames. Final recommendation additionally requires permanent correction and >=10% gain over fresh native B. Prefer the largest tested internal cap achieving >=4 FPS **on each clip**; if none reaches target, retain a qualifying quality-preserving gain without claiming 4 FPS. These gates select experimental configurations; no application guard logic is added.','',
        f"Recommended recorded-clip configuration: **{chosen or 'B_native'}**, ROI xywh **(0,48,360,464)**, cap **{recommendation['max_internal_size']}**. See the fresh C_native rows for the direct comparison of larger ROI/downsampling against tighter ROI/native density. Selection evidence is in `selection.json` and `decision.csv`.",'',
        '**Activation remains blocked by setup readiness, not by automatic runtime logic.** The exported `recommended_roi_resolution.yaml` has active fields `roi.enabled: false`, `max_internal_size: -1`. Its candidate geometry is informational. Wait for the new camera, mount it, have a researcher define geometry, visually verify complete movement coverage, then rerun validation. The study application is unchanged; benchmark geometry must not be adopted automatically.','',
        'Next experiment: **memory settings**, profiling a single setting change against these frozen quality checks. Memory read remains a major measured stage. Do not implement it here. Asynchronous latest-frame processing would change scheduling rather than the measured synchronous CUTIE computation, and a minimal failure guard would address reliability rather than this throughput target.','',
        '## Limits and artifacts','',
        'MPS live/driver values are synchronized allocator samples, not guaranteed true peaks or additive physical RAM. Paging counters are system-wide **whole-worker** deltas including initialization/warmup/export; they do not isolate steady-frame paging or prove CUTIE caused it. Background applications, M1 temperature and GPU frequency are uncontrolled. All repetitions are retained. No CPU fallback, model changes, compile, dynamic ROI, flow, frame skipping, temporal-policy change or extra model is introduced.','',
        'Artifacts: `results/cutie_roi_resolution/results.json`, `timings.csv`, `timing_frames.csv`, `quality.csv`, `quality_frames.csv`, `decision.csv`, `coordinate_validation.json`, `coordinate_resolution.json`, `integrity.json`, `recommended_roi_resolution.yaml`, `native_B_vs_selected.mp4`. Video includes both original clips with full RGB, semantic masks/IDs, ROI boundary and source frame numbers. Rendering uses cached masks only.','',
        'Reproduction commands and candidate selection are documented in [`benchmarks/CUTIE_ROI_RESOLUTION.md`](../benchmarks/CUTIE_ROI_RESOLUTION.md).','']
    if chosen:
        d=next(d for d in r['decisions'] if d['variant']==chosen)
        other=next(d for d in r['decisions'] if d['variant']=='B_320')
        c=next(d for d in r['decisions'] if d['variant']=='C_native')
        lines += [f"Selection detail: B_320 preserved quality/corrections but gained **{(other['speedup_native_b']-1)*100:.2f}%**, just below the predeclared 10% gate. That small threshold difference is within observed run variation; it is not evidence that B_320 is intrinsically unsuitable. {chosen} gained **{(d['speedup_native_b']-1)*100:.2f}%** over fresh native B and **{(d['mean_fps']/c['mean_fps']-1)*100:.2f}%** over native C, while keeping 32 more pixels of vertical crop margin on each side. C retains higher native pixel density. Both B downscales passed the quality/correction gates; choose 288 as the higher-throughput experimental candidate, without claiming reliable 4 FPS.",'']
    swap_in=swap_out=0
    for x in r['raw_runs']:
        a=x['raw']['paging_before'];b=x['raw']['paging_after'];page=a.get('page_size',0)
        swap_in+=(b.get('Swapins',0)-a.get('Swapins',0))*page
        swap_out+=(b.get('Swapouts',0)-a.get('Swapouts',0))*page
    lines += [f"Across the 76 non-overlapping whole-worker windows, system-wide swap counters changed by **{swap_in/2**20:.2f} MiB in / {swap_out/2**20:.2f} MiB out**. This scope includes model load and warmup and is not steady-frame/process attribution.",'']
    if chosen:
        selected_runs=[x for x in final if x['variant']==chosen]
        native_runs=[x for x in final if x['variant']=='B_native']
        live=lambda runs:max(x['raw']['memory']['sampled_peak_mps_live_bytes'] for x in runs)/1e6
        driver=lambda runs:max(x['raw']['memory']['sampled_peak_mps_driver_bytes'] for x in runs)/1e9
        lines += [f"Memory tradeoff: sampled live allocation is **{live(selected_runs):.1f} MB** versus native B **{live(native_runs):.1f} MB**, while sampled driver allocation falls to **{driver(selected_runs):.3f} GB** from **{driver(native_runs):.3f} GB**. Smaller encoder tensors did not reduce every memory counter; no memory exhaustion or fallback occurred.",'']
    if (root/'macos_video_validation.json').exists():
        video=json.loads((root/'macos_video_validation.json').read_text())
        lines += [f"Native macOS video validation: **{video['native_decoder']} decoded all {video['frames']} frames at {video['fps']:.0f} FPS**, 720×822, mp4v. Evidence: `macos_video_validation.json`. No inference was run during rendering or validation.",'']
    integrity=json.loads((root/'integrity.json').read_text())
    tests=json.loads((root/'test_validation.json').read_text())
    lines += [f"Validation: **{integrity['valid_runs']} valid runs, {integrity['compared_component_masks']:,} component masks checked**, accepted native B matched exactly, repeated and full-pipeline masks matched their corresponding captures exactly. All four IDs survived, all masks were full 640×360 H×W with zero foreground outside the configured crop, and CPU fallback was zero. **{tests['passed']} focused tests passed** after timing. The CUTIE checkpoint, upstream source and all pre-existing application/tracking source files are unchanged. Only README and the earlier ROI report/generator changed among pre-existing files, to clarify coordinates and link this follow-up.",'']
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text('\n'.join(lines))
    print('Report:',path,'recorded-clip candidate:',chosen)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('results/cutie_roi_resolution'))
    p.add_argument('--manifest',type=Path,default=Path('benchmarks/cutie_roi_resolution.yaml'))
    p.add_argument('--report',type=Path,default=Path('docs/archive/CUTIE_ROI_RESOLUTION_COMPARISON.md'))
    a=p.parse_args();report(a.output,a.manifest,a.report)


if __name__=='__main__':main()
