"""Render held-out validation report from frozen run data and visual assessments."""
import argparse
import json
from pathlib import Path

import yaml

from src.benchmarking.common import write_json
from .analyze_cutie_resolution import save_csv

VERDICTS={'CUTIE GENERALIZES SUFFICIENTLY','CUTIE REQUIRES FURTHER WORK BEFORE STUDY USE'}


def report(root,manifest_path,path):
    doc=yaml.safe_load(manifest_path.read_text())
    measurement=json.loads((root/'measurements.json').read_text())
    assessment=json.loads((root/'qualitative_assessment.json').read_text())
    assert assessment['assessment_status']=='COMPLETE' and assessment['decision'] in VERDICTS
    assert len(measurement['videos'])==len(assessment['videos'])==3
    by={r['video']:r for r in measurement['videos']};qa={r['video']:r for r in assessment['videos']}
    rows=[]
    for name in doc['videos']:
        r=by[name];q=qa[name]
        assert q['overall'] in {'GOOD','ACCEPTABLE','POOR'}
        assert all(c['rating'] in {'GOOD','ACCEPTABLE','POOR'} for c in q['components'])
        rows.append(dict(video=name,objects=r['objects'],model_fps=r['model_only_fps'],pipeline_fps=r['full_pipeline_fps'],
            peak_rss_bytes=r['peak_rss_bytes'],peak_mps_driver_bytes=r['memory']['sampled_peak_mps_driver_bytes'],
            peak_mps_live_bytes=r['memory']['sampled_peak_mps_live_bytes'],overall=q['overall'],
            corrections_needed=q['corrections_needed'],frame_count=r['frame_count'],measured_frames=r['measured_frames'],
            total_active_seconds=r['total_active_processing_seconds'],model_load_seconds=r['model_load_seconds'],
            cpu_fallback_count=r['cpu_fallback_count'],major_failure=q['major_failure']))
    save_csv(root/'summary.csv',rows)
    lines=['# CUTIE cross-video validation','',f"**{assessment['decision']}**",'',
        'BASE TRACKING RESULT: one full zero-intervention run for each held-out recording, after user-confirmed first-frame masks and semantic assignments. No tracker tuning or corrections were applied. IMG_2807 remains development data.','',
        '| Video | Objects | Model FPS | Pipeline FPS | Memory (RSS / MPS driver GB) | Overall Tracking | Corrections Needed |',
        '|---|---:|---:|---:|---:|---|---|']
    for r in rows:
        lines.append(f"| {r['video']} | {r['objects']} | {r['model_fps']:.3f} | {r['pipeline_fps']:.3f} | {r['peak_rss_bytes']/1e9:.3f} / {r['peak_mps_driver_bytes']/1e9:.3f} | {r['overall']} | {r['corrections_needed']} |")
    lines += ['', 'Model FPS is isolated processing time measured within the same full-pipeline pass; no second model-only inference run was performed. Full-pipeline includes original 4K decode, preprocessing, CUTIE, mask conversion/restoration, existing mask/log writing and two-pass video export/validation. First-frame initialization and 20 warmup frames are excluded from steady FPS, but are processed, cached and included in quality assessment. Active processing time below includes setup, load, all tracked frames and export.','',
        '## Frozen implementation and methodology','',
        'The same official CUTIE-Small checkpoint/source, mixed float16/float32 MPS path, cap **288**, memory configuration, full-mask API, permanent-memory mechanism and coordinate restoration are reused. Runtime configuration and inference-source hashes are checked against the accepted B_288 run. Production defaults, experiment/sampling/sensor/Condition A/B/logging/UI/camera source are unchanged. No compile, alternative tracker, flow, skipping, dynamic ROI or mask-threshold change is introduced.','',
        'The old adapter enforced exactly four input masks. A validation-worker-only patch lifts that cardinality check for 3/5/6, retaining the same sorting and float32 full-channel stack into the unchanged official multi-object API. Four-object calls delegate to the original helper and the patch restores on exit. This required input adaptation changes no model or inference logic; it is tested separately.','',
        'Researcher acceptance: the user explicitly confirmed “Accept all three initialization states and these semantic groupings.” Each proposal mask and RGB/source identity was hashed before acceptance. The existing acceptance path supplies the reviewed initialization. SAM2-Tiny was used only to prepare these first-frame masks from explicit box/point prompts; food recognition was not evaluated. The pale sprouts are labelled “soybeans” as supplied/confirmed; tofu with sauce retains the existing canonical tracker label `tofu`.','',
        'Uniform RGB/mask samples every 15 frames, plus existing area/centroid/ID diagnostic transitions, guide visual inspection. Ratings judge actual visible-food masks, separated regions, drift/leakage, bridging, fragmentation, adjacent-food confusion and recovery. They are qualitative judgments, not ground-truth IoU. Out-of-frame absence is distinguished from failed tracking of visible food.','',
        'GOOD: close visible-food coverage with stable identity and no consequential drift. ACCEPTABLE: limited under/over-coverage or fragmentation while remaining usable and recovering without correction. POOR: persistent substantial loss/leakage, confusion, or failure to follow/recover visibly present food. This rubric and the easy/manipulation ranges were set before tracking.','',
        '## Inputs, geometry and performance','',
        'All originals remain unmodified H.264/30-FPS recordings. No working video copies were necessary. The existing 640-pixel source view preserves aspect ratio; there is no crop upscaling. Workspace setup uses the same 10% margin on each side, clipping to source bounds and expanding vertical edges to stride-16 boundaries. Every ROI remains fixed throughout its clip.','',
        '| Video | Duration / frames | Native → tracking W×H | Fixed ROI xywh / half-open xyxy | Actual unpadded → padded encoder W×H |',
        '|---|---|---|---|---|']
    shape=lambda v:'×'.join(map(str,v))
    for name,r in by.items():
        inspect=json.loads((root/name/'setup/inspection.json').read_text());roi=r['roi']
        xywh=[roi[k] for k in ['x','y','width','height']];xyxy=[roi['x'],roi['y'],roi['x']+roi['width'],roi['y']+roi['height']]
        lines.append(f"| {name} | {inspect['duration_seconds']:.3f}s / {r['frame_count']} | {shape(r['native_wh'])} → {shape(r['resolution_wh'])} | {xywh} / {xyxy} | {shape(r['geometry']['resized_wh'])} → {shape(r['geometry']['padded_wh'])} |")
    lines += ['', 'IMG_3032 is landscape; IMG_3013/IMG_2862 are portrait, with zero rotation metadata. IMG_2862 needs the full tracking canvas because of the late zoom; its B_10 expansion naturally clips to full frame. Geometry was set from RGB inspection before tracking, not from tracking outcomes. Final masks retain each full tracking-view shape.','',
        '| Video | Model load / first-state init s | Total active s | Measured frames | MPS live / driver MB | Swap in / out MiB | CPU fallback |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in by.items():
        a,b=r['paging_before'],r['paging_after'];page=a.get('page_size',0)
        sin=(b.get('Swapins',0)-a.get('Swapins',0))*page/2**20;sout=(b.get('Swapouts',0)-a.get('Swapouts',0))*page/2**20
        lines.append(f"| {name} | {r['model_load_seconds']:.3f} / {r['first_frame_seconds']:.3f} | {r['total_active_processing_seconds']:.2f} | {r['measured_frames']} | {r['memory']['sampled_peak_mps_live_bytes']/1e6:.1f} / {r['memory']['sampled_peak_mps_driver_bytes']/1e6:.1f} | {sin:.2f} / {sout:.2f} | {r['cpu_fallback_count']} |")
    lines += ['', 'RSS is process-lifetime peak; MPS live/driver are stage-boundary allocator samples, not guaranteed physical-memory peaks and not additive. Swap is system-wide whole-worker activity including load/warmup/export, not steady-frame or process attribution. GPU temperature/frequency and competing applications are uncontrolled. MPS-dependent timings use the existing benchmark synchronization; no synchronization was added to the application.','',
        '| Video | Easy source frames: model / pipeline FPS | Manipulation source frames: model / pipeline FPS |',
        '|---|---:|---:|']
    for name,r in by.items():
        cells=[]
        for key in ['easy_frames','manipulation_frames']:
            s=r['windows'][key];cells.append(f"{s['source_range']}: {s['model_fps']:.3f} / {s['pipeline_fps']:.3f}")
        lines.append('| '+name+' | '+' | '.join(cells)+' |')
    for name in doc['videos']:
        q=qa[name];r=by[name]
        lines += ['',f'## {name}','',f"**BASE TRACKING RESULT: {q['overall']}**. {q['major_failure']}",'',
            '| Component | Rating | Main issue |','|---|---|---|']
        for c in q['components']:
            evidence=', '.join(map(str,c.get('evidence_frames',[])))
            lines.append(f"| {c.get('description',c['label'])} (`{c['component_id']}`) | {c['rating']} | {c['main_issue']}"+(f" Evidence frames: {evidence}." if evidence else '')+' |')
        lines += ['',f"RGB visibility/setup notes: {doc['videos'][name]['visibility_notes']}",'']
        for observation in q.get('observations',[]):lines.append(observation+'\n')
        if q['failures']:
            lines += ['| Source frame | Component | Failure type | Observation |','|---:|---|---|---|']
            for failure in q['failures']:
                lines.append(f"| {failure['frame']} | {failure['component']} | {failure['type']} | {failure['description']} |")
            lines.append('')
        lines += [f"Corrections needed (visual assessment): **{q['corrections_needed']}**. Applied: **0**. No correction diagnostic was run and no CORRECTED RESULT substitutes for this base run.",'',
            f"[Annotated full video](../results/cutie_cross_video/{name}/tracking.mp4) · [Worst observed RGB/mask still, frame {q['worst_observed_frame']}](../results/cutie_cross_video/{name}/worst_observed.png)",'']
        if name=='IMG_2862':lines += [f'[Representative tracked frame with all six components](../results/cutie_cross_video/{name}/representative_six_components_f60.png)','']
    lines += ['## Cross-video observations','',
        'These are **practical cross-video scaling observations**, not strict causal object-count scaling. Object count, orientation, duration/memory history, encoder area, manipulation/occlusion and source decode load differ. The development reference uses 120-frame segments and a smaller 288×384 padded encoder; held-out full runs contain 330/496/716 frames and decode original 4K video. Historical separate-pass model-only FPS is not perfectly equivalent to same-pass isolated spans.','',
        '| Objects / video | Model FPS | Pipeline FPS | Sampled MPS driver GB |','|---|---:|---:|---:|',
        '| 4 / IMG_2807 accepted development reference | 5.032 | 3.998 | 1.538 |']
    for r in rows:lines.append(f"| {r['objects']} / {r['video']} | {r['model_fps']:.3f} | {r['pipeline_fps']:.3f} | {r['peak_mps_driver_bytes']/1e9:.3f} |")
    lines += ['']+['- '+s for s in assessment.get('cross_video_observations',[])]+['',
        f"Most common failure mode: **{assessment['most_common_failure_mode']}**",'',
        '## Decision','',f"**{assessment['decision']}**",'']+['- '+s for s in assessment.get('decision_reasons',[])]+['',
        'No implementation changes follow from this decision. Production ROI/internal resizing remain disabled pending the mounted study camera, researcher-defined geometry, movement-coverage review and validation.','',
        f"NEXT STEP: **{assessment['next_step']}**",'',
        '## Reproduction and evidence','',
        'The researcher-confirmed masks, acceptance records and source hashes are under `results/cutie_cross_video/<video>/setup/`. Run once from the repository root:',
        '', '```bash', "PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 caffeinate -i .venv/bin/python \\",
        "  -m benchmarks.validate_cutie_cross_video --video-dir '/path/to/test videos'",
        '.venv/bin/python -m benchmarks.review_cutie_cross_video',
        '# Complete qualitative_assessment.json after inspecting cached RGB/masks.',
        '.venv/bin/python -m benchmarks.review_cutie_cross_video --worst-stills',
        '.venv/bin/python -m benchmarks.report_cutie_cross_video','```','',
        'Exact original paths are recorded in local JSON, not hardcoded in the implementation. Completed measurements/proofs are retained; finalization can resume from cached measurements without new inference. Review/tests were run outside timed GPU workers.','',
        'Evidence: `results/cutie_cross_video/measurements.json`, `summary.csv`, `qualitative_assessment.json`, `stability_frames.csv`, per-video `stability.csv`, `topology.csv`, review contact sheets, and each `full-pipeline/rep_01/{measurement,validation}.json`. Existing tracking-frame caches contain every mask.','']
    if (root/'integrity.json').exists():
        integrity=json.loads((root/'integrity.json').read_text());lines += [f"Integrity: {integrity['full_runs']} full runs; {integrity['processed_frames']} frames; {integrity['component_masks']} component masks checked; all source hashes and frozen CUTIE settings match; no CPU fallback. {integrity['tests_passed']} focused tests passed. Native MP4 decoder evidence is in `video_validation.json`.",'']
    reviewed=assessment.get('reviewed_source_frame_counts',{})
    lines += [f"Visual assessment covered **{sum(reviewed.values())} sampled RGB/mask frame comparisons** ({reviewed}), plus binary-mask detail checks and the mixed-food comparison. All-frame diagnostics cover every cached frame, but these qualitative ratings do not constitute dense per-pixel ground truth.",'']
    path.write_text('\n'.join(lines));write_json(root/'final_summary.json',dict(summary=rows,decision=assessment['decision'],next_step=assessment['next_step']))
    print(path,assessment['decision'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('results/cutie_cross_video'))
    p.add_argument('--manifest',type=Path,default=Path('benchmarks/cutie_cross_video.yaml'))
    p.add_argument('--report',type=Path,default=Path('docs/archive/CUTIE_CROSS_VIDEO_VALIDATION.md'))
    args=p.parse_args();report(args.output,args.manifest,args.report)


if __name__=='__main__':main()
