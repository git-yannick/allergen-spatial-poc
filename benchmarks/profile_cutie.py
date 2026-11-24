"""Reproducible synchronized CUTIE baseline; optimization is deliberately absent."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import yaml

from src.benchmarking.common import file_hash, package_versions, write_json
from src.config import load_config
from src.continuous_tracking import _cached_initialization, load_initial_masks, run_continuous_tracking
from src.cutie_tracking_experiment import CutieSmallTracker
from src.tracking_performance import active_time, clock_description
from src.tracking_source import TrackingSource
from .cutie_timing import Probe, pipeline_hooks, tracker_factory

MODES = ('model-only', 'full-pipeline')
ROLES = ('primary', 'difficult', 'broccoli_stress')


def stats(seconds):
    values = np.asarray(seconds, dtype=float)
    if not len(values):
        return {'count': 0}
    return dict(count=len(values), total_seconds=float(values.sum()),
                mean_ms=float(values.mean()*1000),
                p50_ms=float(np.percentile(values, 50)*1000),
                p95_ms=float(np.percentile(values, 95)*1000),
                p99_ms=float(np.percentile(values, 99)*1000))


def frame_stats(seconds):
    values = np.asarray(seconds, dtype=float)
    return {**stats(values), 'effective_fps': float(len(values)/values.sum()),
            'mean_instantaneous_fps': float(np.mean(1/values)),
            'median_instantaneous_fps': float(np.median(1/values))}


def settings(args, role):
    path = args.config.resolve()
    document = yaml.safe_load(path.read_text())
    def resolve(value):
        return str((path.parent/value).resolve())
    sequence = dict(document['sequences'][role])
    for key in ('video', 'initial_masks', 'initial_state_from', 'cached_reference'):
        if sequence.get(key):
            sequence[key] = resolve(sequence[key])
    if args.video:
        sequence['video'] = str(args.video.resolve())
    if args.frames is not None:
        if args.frames < 2:
            raise ValueError('--frames must include initialization plus propagation')
        sequence['frames'] = min(args.frames, sequence['frames'])
    cutie = dict(document['cutie'])
    for key in ('source', 'dependencies', 'checkpoint'):
        cutie[key] = resolve(cutie[key])
    actual_commit = subprocess.check_output(['git', '-C', cutie['source'], 'rev-parse', 'HEAD'], text=True).strip()
    if actual_commit != cutie['source_commit'] or file_hash(cutie['checkpoint']) != cutie['checkpoint_sha256']:
        raise ValueError('CUTIE source/checkpoint differs from the pinned benchmark configuration')
    config = load_config(resolve(document['application_config']))
    config['video'] = sequence['video']
    config['tracking']['backend'] = 'cutie_small'
    config['tracking']['cutie_experiment'] = {**cutie, 'amp': True}
    return config, sequence


def initialize_inputs(config, sequence, count=None):
    source = TrackingSource(config['video'], config['sequence_fps'], sequence['start_frame'],
                            count or sequence['frames'], config['tracking']['max_dimension'])
    try:
        first = source.read(0)
        if sequence.get('initial_state_from'):
            components, mapping, _ = _cached_initialization(sequence['initial_state_from'], source, config, file_hash(source.path))
        else:
            components, mapping = load_initial_masks(sequence['initial_masks'], first, config,
                                                    source.native_frame(0), source.scale_mask)
        return source, components, mapping
    except BaseException:
        source.close()
        raise


def mask_digest(components):
    return {c.component_id: dict(label=c.label, shape=list(c.mask.shape),
                sha256=hashlib.sha256(c.mask.tobytes()).hexdigest()) for c in components}


def paging():
    # vm_stat gives system-wide counters; report deltas, never claim process attribution.
    try:
        text = subprocess.check_output(['vm_stat'], text=True)
        import re
        return {'page_size': int(re.search(r'page size of (\d+)', text)[1]),
                **{name: int(re.search(name+r':\s+(\d+)', text)[1])
                   for name in ('Pageins', 'Pageouts', 'Swapins', 'Swapouts')}}
    except (OSError, subprocess.SubprocessError, TypeError):
        return {}


def run_worker(args):
    started = active_time()
    import torch
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0':
        raise ValueError('Launch with PYTORCH_ENABLE_MPS_FALLBACK=0; fallback is never enabled here')
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable; CPU substitution is forbidden')
    torch.manual_seed(0)
    config, sequence = settings(args, args.role)
    if sequence['frames'] <= args.warmup+1:
        raise ValueError('Need at least one measured frame after first frame + warm-up')
    directory = args.output/args.role/args.mode/f'rep_{args.rep:02d}'
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/'measurement.json').exists():
        raise ValueError(f'Refusing to overwrite a completed measurement: {directory}')
    probe = Probe(torch)
    hashes = {}
    def record(index, components):
        # Only used in the separate correctness pass, never in FPS measurements.
        hashes[index] = mask_digest(components)
    observed_factory = tracker_factory(probe, record if args.verify else None, args.detail)
    before_paging = paging()
    tracker = source = None
    model_load = first_frame = 0.
    measured_start = args.warmup+1
    runtime_config = None
    run_started = active_time()
    if args.mode == 'model-only':
        try:
            source, components, _ = initialize_inputs(config, sequence)
            decode_start = active_time()
            frames = [source.read(i) for i in range(source.frame_count)]
            resolution = list(frames[0].image.shape[1::-1])
            probe.shared['predecode_excluded'] = active_time()-decode_start
            # Bounded 120 RGB frames (~83 MB) outside model-only timing; never MPS cache.
            factory = CutieSmallTracker if args.normal else observed_factory
            tracker = factory(config, source, config['device'])
            tracker.initialize(frames[0], components)
            normal_totals = {}
            for frame in frames[1:]:
                if args.normal:
                    before = active_time()
                    result = tracker.update(frame)
                    normal_totals[frame.index] = active_time()-before
                    record(frame.index, result)
                else:
                    tracker.update(frame)
            model_load = tracker.timings['model_initialization_seconds']
            first_frame = tracker.timings['state_initialization_seconds']
            metadata = tracker.metadata()
            runtime_config = metadata['runtime_config']
            totals = probe.forward_totals
            if args.normal:
                totals = normal_totals  # Verification timings excluded from baseline.
        finally:
            if tracker is not None:
                tracker.close()
            if source is not None:
                source.close()
    else:
        with pipeline_hooks(probe):
            report = run_continuous_tracking(config, sequence.get('initial_masks'), directory/'pipeline',
                max_frames=sequence['frames'], force=True, tracker_factory=observed_factory,
                start_frame=sequence['start_frame'], initial_state_from=sequence.get('initial_state_from'))
        metadata = report['tracking']
        model_load = metadata['timings']['model_initialization_seconds']
        first_frame = metadata['timings']['state_initialization_seconds']
        runtime_config = metadata['runtime_config']
        resolution = report['resolution']
        # Offline export includes registry reads, writer finalization and full MP4
        # decode validation. Amortize these shared costs; keep their raw total too.
        shared_export = max(0., probe.shared['export_total']-sum(probe.export_totals.values()))
        per_frame_export = shared_export/sequence['frames']
        per_frame_result = probe.shared['result_writing']/sequence['frames']
        totals = {i: probe.track_totals[i]+probe.export_totals[i]+per_frame_export+per_frame_result
                  for i in range(sequence['frames'])}
        for i in totals:
            probe.rows[i]['export_shared_amortized'] = per_frame_export
            probe.rows[i]['result_shared_amortized'] = per_frame_result
    pipeline_seconds = active_time()-run_started
    if metadata['cpu_fallback_count'] != 0 or metadata['device'] != 'mps':
        raise RuntimeError('Unexpected CPU fallback/device')
    if metadata['sequence_steps'] != sequence['frames']:
        raise RuntimeError('Missing or skipped CUTIE frames')
    rows = []
    for i in range(sequence['frames']):
        stages = dict(probe.rows[i])
        stages['preprocessing'] = sum(stages.get(k, 0.) for k in
                                      ('preprocessing', 'tensor_preprocessing', 'frame_decoding_and_resize'))
        stages['transfer_and_postprocessing'] = sum(stages.get(k, 0.) for k in
            ('cpu_to_mps', 'mask_conversion', 'output_transfer', 'mask_postprocessing'))
        stages['rendering_and_logging'] = stages.get('rendering', 0.)+stages.get('logging', 0.)
        rows.append(dict(frame_index=i, source_frame=i+sequence['start_frame'],
            phase='initialization' if not i else 'warmup' if i <= args.warmup else 'measured',
            total_seconds=totals.get(i), model_processing_seconds=probe.forward_totals.get(i),
            tracking_pass_seconds=probe.track_totals.get(i), export_pass_seconds=probe.export_totals.get(i),
            stages_seconds=stages, internal_seconds=dict(probe.detail[i])))
    steady = [row for row in rows if row['phase'] == 'measured']
    stage_names = sorted(set().union(*(row['stages_seconds'] for row in steady)))
    aggregate = {name: stats([row['stages_seconds'].get(name, 0.) for row in steady]) for name in stage_names}
    total = frame_stats([row['total_seconds'] for row in steady])
    detail_names = sorted(set().union(*(row['internal_seconds'] for row in steady)))
    result = dict(status='ok', role=args.role, alias_of=sequence.get('alias_of'), mode=args.mode,
        repetition=args.rep, warmup_frames=args.warmup, measured_start_frame=measured_start,
        processed_frames=sequence['frames'], measured_frames=len(steady),
        source_start_frame=sequence['start_frame'], source_sha256=file_hash(config['video']),
        resolution_wh=resolution, initialization=sequence.get('initial_masks') or sequence.get('initial_state_from'),
        timing_clock=clock_description(), stages=aggregate, total=total,
        model_load_seconds=model_load, first_frame_initialization_seconds=first_frame,
        active_pipeline_runtime_seconds=pipeline_seconds, total_runtime_seconds=active_time()-started,
        cutie_percentage=100*aggregate.get('cutie_inference', {}).get('total_seconds', 0.)/total['total_seconds'],
        memory=dict(sampled_peak_mps_live_bytes=probe.peak_live,
                    sampled_peak_mps_driver_bytes=probe.peak_driver,
                    true_peak_supported=hasattr(torch.mps, 'max_memory_allocated'),
                    note='Synchronized stage-boundary allocator samples; may miss transient intra-stage peaks. Counters are not additive.'),
        synchronization=dict(calls=probe.sync_calls, cumulative_wait_seconds=probe.sync_wait_seconds,
                             scope='Benchmark only; existing adapter synchronization also remains unchanged'),
        paging_before=before_paging, paging_after=paging(),
        cpu_fallback_count=0, env={k: os.environ.get(k) for k in
            ('PYTORCH_ENABLE_MPS_FALLBACK', 'PYTORCH_MPS_HIGH_WATERMARK_RATIO', 'PYTORCH_MPS_FAST_MATH', 'PYTORCH_MPS_PREFER_METAL')},
        machine=dict(platform=platform.platform(), machine=platform.machine()), versions=package_versions(),
        runtime_config=runtime_config, tracker_metadata=metadata,
        adapter_sha256=file_hash('src/cutie_tracking_experiment.py'),
        pipeline_sha256=file_hash('src/continuous_tracking.py'), shared_seconds=dict(probe.shared),
        frames=rows, verification_hashes=hashes,
        internal_stages={name: stats([row['internal_seconds'].get(name, 0.) for row in steady]) for name in detail_names},
        scope='Verification only, not a performance measurement' if args.verify else
              'Serialized internal diagnostic; excluded from baseline' if args.detail else
              'Synchronized stage baseline; not directly equivalent to earlier uninstrumented cold FPS')
    write_json(directory/'measurement.json', result)
    print(f"{args.role} {args.mode} rep {args.rep}: {total['effective_fps']:.3f} FPS, "
          f"p50/p95 {total['p50_ms']:.1f}/{total['p95_ms']:.1f} ms, CUTIE {result['cutie_percentage']:.1f}%", flush=True)
    return result


def summarize(root, per_frame=False):
    runs = [json.loads(path.read_text()) for path in sorted(root.glob('*/*/rep_*/measurement.json'))]
    if not runs:
        raise ValueError('No completed baseline measurements')
    groups = defaultdict(list)
    for run in runs:
        if run['scope'].startswith(('Verification', 'Serialized')):
            continue
        groups[(run['role'], run['mode'])].append(run)
    summaries = []
    for (role, mode), items in groups.items():
        frames = [f for run in items for f in run['frames'] if f['phase'] == 'measured']
        stage_names = sorted(set().union(*(f['stages_seconds'] for f in frames)))
        stages = {k: stats([f['stages_seconds'].get(k, 0.) for f in frames]) for k in stage_names}
        combined = frame_stats([f['total_seconds'] for f in frames])
        summaries.append(dict(role=role, mode=mode, repetitions=len(items),
            mean_fps=float(np.mean([r['total']['effective_fps'] for r in items])),
            median_fps=float(np.median([r['total']['effective_fps'] for r in items])),
            frame_time=combined, stages=stages,
            cutie_percentage=100*stages['cutie_inference']['total_seconds']/combined['total_seconds'],
            sampled_peak_mps_driver_bytes=max(r['memory']['sampled_peak_mps_driver_bytes'] for r in items),
            sampled_peak_mps_live_bytes=max(r['memory']['sampled_peak_mps_live_bytes'] for r in items)))
    write_json(root/'results.json', dict(schema_version=1, summaries=summaries, repetitions=runs,
        timing_semantics='FPS = measured frames / synchronized processing time; mean/median FPS across repetitions. Frame percentiles pooled. No ground-truth accuracy metric.',
        full_pipeline_semantics='Actual two-pass pipeline. Per-frame tracking + export + amortized export registry/finalization/MP4 validation. Setup/model load/first frame/warmup excluded from steady FPS; total runtime retained.'))
    fields = ['sequence', 'mode', 'repetition', 'processed_frames', 'measured_frames', 'fps', 'mean_frame_ms',
              'mean_instantaneous_fps', 'median_instantaneous_fps',
              'p50_ms', 'p95_ms', 'p99_ms', 'model_load_s', 'first_frame_s', 'total_runtime_s',
              'peak_mps_live_bytes', 'peak_mps_driver_bytes', 'cutie_percent']
    timing_columns = ('cutie_inference', 'preprocessing', 'cpu_to_mps', 'mask_conversion', 'output_transfer',
                      'mask_postprocessing', 'transfer_and_postprocessing', 'rendering', 'logging',
                      'rendering_and_logging', 'video_decode', 'mask_writing', 'video_writing')
    fields += [f'{stage}_{percentile}_ms' for stage in timing_columns for percentile in ('p50', 'p95')]
    with (root/'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields); writer.writeheader()
        for r in runs:
            if r['scope'].startswith(('Verification', 'Serialized')):
                continue
            writer.writerow(dict(sequence=r['role'], mode=r['mode'], repetition=r['repetition'],
                processed_frames=r['processed_frames'], measured_frames=r['measured_frames'],
                fps=r['total']['effective_fps'], mean_frame_ms=r['total']['mean_ms'],
                mean_instantaneous_fps=r['total']['mean_instantaneous_fps'],
                median_instantaneous_fps=r['total']['median_instantaneous_fps'],
                p50_ms=r['total']['p50_ms'], p95_ms=r['total']['p95_ms'], p99_ms=r['total']['p99_ms'],
                model_load_s=r['model_load_seconds'], first_frame_s=r['first_frame_initialization_seconds'],
                total_runtime_s=r['total_runtime_seconds'], peak_mps_live_bytes=r['memory']['sampled_peak_mps_live_bytes'],
                peak_mps_driver_bytes=r['memory']['sampled_peak_mps_driver_bytes'], cutie_percent=r['cutie_percentage'],
                **{f'{stage}_{percentile}_ms':r['stages'].get(stage, {}).get(percentile+'_ms', 0.)
                   for stage in timing_columns for percentile in ('p50', 'p95')}))
    if per_frame:
        names = sorted({k for r in runs for f in r['frames'] for k in f['stages_seconds']})
        with (root/'frames.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, ['sequence', 'mode', 'repetition', 'frame_index', 'source_frame',
                                            'phase', 'total_seconds']+[k+'_seconds' for k in names])
            writer.writeheader()
            for r in runs:
                for f in r['frames']:
                    writer.writerow(dict(sequence=r['role'], mode=r['mode'], repetition=r['repetition'],
                        **{k:f[k] for k in ('frame_index', 'source_frame', 'phase', 'total_seconds')},
                        **{k+'_seconds':f['stages_seconds'].get(k, 0.) for k in names}))
    lines = ['sequence/mode                 mean/median FPS   frame p50/p95/p99 ms  CUTIE %   MPS driver MB']
    for r in summaries:
        t = r['frame_time']
        lines.append(f"{r['role']+'/'+r['mode']:<30} {r['mean_fps']:5.2f}/{r['median_fps']:5.2f}       "
            f"{t['p50_ms']:.1f}/{t['p95_ms']:.1f}/{t['p99_ms']:.1f}       {r['cutie_percentage']:.1f}      "
            f"{r['sampled_peak_mps_driver_bytes']/1e6:.1f}")
        for stage in ('cutie_inference', 'preprocessing', 'transfer_and_postprocessing', 'rendering_and_logging'):
            s = r['stages'].get(stage, {'p50_ms':0., 'p95_ms':0.})
            lines.append(f"  {stage:<30} p50/p95 {s['p50_ms']:.3f}/{s['p95_ms']:.3f} ms")
    terminal = '\n'.join(lines)+'\n'
    (root/'terminal_summary.txt').write_text(terminal)
    print(terminal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('benchmarks/cutie_sequences.yaml'))
    parser.add_argument('--video', type=Path, help='Override the shared video path; masks must still match')
    parser.add_argument('--output', type=Path, default=Path('results/cutie_profile'))
    parser.add_argument('--warmup', type=int, default=20, help='Propagation frames after frame zero; memory is not reset')
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--sequences', nargs='+', choices=ROLES, default=list(ROLES))
    parser.add_argument('--frames', type=int, help='Optional prefix limit, including initial frame')
    parser.add_argument('--per-frame', action='store_true')
    parser.add_argument('--summarize-only', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--role', choices=ROLES, help=argparse.SUPPRESS)
    parser.add_argument('--mode', choices=MODES, default='model-only', help=argparse.SUPPRESS)
    parser.add_argument('--rep', type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument('--verify', action='store_true', help='Separate short correctness pass; not baseline timings')
    parser.add_argument('--normal', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--detail', action='store_true', help='Separate synchronized internal diagnostic; not baseline')
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.warmup < 0:
        parser.error('--warmup must be nonnegative')
    if args.summarize_only:
        summarize(args.output, args.per_frame); return
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0':
        parser.error('Launch with PYTORCH_ENABLE_MPS_FALLBACK=0 (no automatic fallback)')
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    if args.worker:
        run_worker(args); return
    if args.verify:
        verify(args); return
    if args.detail:
        parser.error('--detail requires --worker --role; see benchmarks/README.md')
    if args.repetitions < 3:
        parser.error('Baseline requires at least three repetitions')
    if (args.output/'results.json').exists():
        parser.error('Choose a new output directory; completed baselines are never overwritten')
    args.output.mkdir(parents=True, exist_ok=True)
    fingerprint = dict(config_sha256=file_hash(args.config), warmup=args.warmup,
                       repetitions=args.repetitions, sequences=args.sequences, frames=args.frames,
                       video=str(args.video.resolve()) if args.video else None,
                       harness_sha256=file_hash(__file__), timers_sha256=file_hash(Path(__file__).with_name('cutie_timing.py')))
    invocation = args.output/'invocation.json'
    if invocation.exists() and json.loads(invocation.read_text())['fingerprint'] != fingerprint:
        parser.error('Existing output belongs to different inputs/settings/code; choose a new output directory')
    write_json(invocation, {'argv': sys.argv, 'cwd': str(Path.cwd()), 'env': {
        k:v for k,v in os.environ.items() if k.startswith('PYTORCH_')},
        'fingerprint':fingerprint, 'parent_started_active': active_time()})
    started = active_time()
    for rep in range(1, args.repetitions+1):
        for role in args.sequences:
            for mode in MODES if rep % 2 else tuple(reversed(MODES)):
                directory = args.output/role/mode/f'rep_{rep:02d}'
                if (directory/'measurement.json').exists():
                    print('Retained completed repetition:', directory, flush=True); continue
                command = [sys.executable, '-m', 'benchmarks.profile_cutie', '--worker', '--role', role,
                    '--mode', mode, '--rep', str(rep), '--warmup', str(args.warmup),
                    '--config', str(args.config.resolve()), '--output', str(args.output)]
                if args.video:
                    command += ['--video', str(args.video.resolve())]
                if args.frames:
                    command += ['--frames', str(args.frames)]
                directory.mkdir(parents=True, exist_ok=True)
                print(f'Start {role} / {mode} / repetition {rep}', flush=True)
                with (directory/'runtime.log').open('w') as stream:
                    completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
                if completed.returncode:
                    raise RuntimeError(f'Worker failed; inspect {directory/"runtime.log"}')
                result = json.loads((directory/'measurement.json').read_text())
                print(f"Done: {result['total']['effective_fps']:.3f} FPS; "
                      f"{result['measured_frames']} measured frames", flush=True)
    write_json(args.output/'runtime.json', {'total_active_seconds':active_time()-started, 'clock':clock_description()})
    summarize(args.output, args.per_frame)


def verify(args):
    """Separate processes compare exact binary masks, not just surviving IDs."""
    runs = []
    for name, mode, normal in [('normal', 'model-only', True), ('observed', 'model-only', False),
                               ('full', 'full-pipeline', False)]:
        root = args.output/'verification'/name
        command = [sys.executable, '-m', 'benchmarks.profile_cutie', '--worker', '--verify',
                   '--role', 'primary', '--mode', mode, '--frames', '6', '--warmup', '0',
                   '--config', str(args.config.resolve()), '--output', str(root)]
        if args.video:
            command += ['--video', str(args.video.resolve())]
        if normal:
            command += ['--normal']
        subprocess.run(command, check=True)
        runs.append(json.loads((root/'primary'/mode/'rep_01/measurement.json').read_text()))
    expected = runs[0]['verification_hashes']
    comparisons = {name: all(expected[k] == run['verification_hashes'][k] for k in expected)
                   for name, run in zip(('model-only', 'full-pipeline'), runs[1:])}
    config_equal = all(r['runtime_config'] == runs[0]['runtime_config'] for r in runs[1:])
    result = dict(binary_masks_exactly_equal=comparisons, runtime_configuration_equal=config_equal,
                  compared_frames=list(map(int, expected)), components_per_frame=4,
                  first_frame_policy='Frame zero initializes memory; normal pipeline displays reviewed input masks',
                  cpu_fallbacks=0, adapter_sha256=runs[0]['adapter_sha256'])
    write_json(args.output/'correctness.json', result)
    if not all(comparisons.values()) or not config_equal:
        raise RuntimeError('Exact mask/config equality failed; inspect correctness.json')
    print('PASS: both modes match the normal adapter exactly on all four masks, frames 1–5.')


if __name__ == '__main__':
    main()
