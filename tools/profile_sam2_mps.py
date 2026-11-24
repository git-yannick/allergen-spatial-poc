"""Profile the unchanged SAM2 study pipeline on its existing two short segments."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
import csv
import functools
import json
import logging
import os
from pathlib import Path
import threading
from unittest.mock import patch

from src.benchmarking.common import file_hash, write_json
from src.continuous_tracking import run_continuous_tracking
from src.config import load_config
from src.tracking_performance import active_time, clock_description

ROOT = Path('results/sam2_mps_profile')
SEGMENTS = {'primary': 0, 'difficult': 740}
INITIAL = 'results/real_videos/lunch_IMG_2807/reviewed/initial_tracking_masks'
CACHED = 'results/real_videos/lunch_IMG_2807/sam2_optimized'


class StageProbe:
    """Thread-local nested timers: exclusive main-thread time is additive.

    GPU spans drain MPS before/after the call. These deliberately serialized
    diagnostic timings include completion, rather than just Python submission.
    Worker preprocessing is reported separately from the main critical path.
    """
    def __init__(self, synchronize=lambda: None, clock=active_time):
        self.synchronize, self.clock = synchronize, clock
        self.owner = threading.get_ident()
        self.local = threading.local()
        self.lock = threading.Lock()
        self.rows = {}
        self.attention = Counter()

    def context(self):
        if not hasattr(self.local, 'stack'):
            self.local.stack, self.local.phase, self.local.frame = [], 'setup', None
        return self.local

    @contextmanager
    def frame(self, phase, index):
        state = self.context()
        previous = state.phase, state.frame
        state.phase, state.frame = phase, index
        try:
            yield
        finally:
            state.phase, state.frame = previous

    @contextmanager
    def span(self, stage, gpu=False):
        state = self.context()
        if gpu:
            self.synchronize()
        node = {'started': self.clock(), 'children': 0., 'stage': stage}
        parent = state.stack[-1]['stage'] if state.stack else None
        state.stack.append(node)
        try:
            yield
        finally:
            if gpu:
                self.synchronize()
            elapsed = self.clock()-node['started']
            state.stack.pop()
            if state.stack:
                state.stack[-1]['children'] += elapsed
            role = 'main' if threading.get_ident() == self.owner else 'prefetch_worker'
            key = (role, state.phase, state.frame, stage, parent)
            with self.lock:
                row = self.rows.setdefault(key, {'calls': 0, 'inclusive_seconds': 0., 'exclusive_seconds': 0., 'max_call_seconds': 0.})
                row['calls'] += 1
                row['inclusive_seconds'] += elapsed
                row['exclusive_seconds'] += max(0., elapsed-node['children'])
                row['max_call_seconds'] = max(row['max_call_seconds'], elapsed)

    def wrap(self, stack, obj, name, stage, gpu=False):
        original = getattr(obj, name)
        @functools.wraps(original)
        def measured(*args, **kwargs):
            with self.span(stage, gpu):
                return original(*args, **kwargs)
        stack.enter_context(patch.object(obj, name, measured))

    def export(self):
        names = ('thread', 'phase', 'range_frame_index', 'stage', 'parent')
        return [{**dict(zip(names, key)), **row} for key, row in self.rows.items()]


def operator_probe(torch, probe, output):
    """Complete selected ATen calls, keeping prior-queue drain separate.

    This measures synchronous operation latency, not Metal kernel occupancy.
    Pure views/Python dispatch are counted but not assigned GPU durations.
    """
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    class Operations(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.rows = {}

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            name = str(func)
            values, _ = tree_flatten((args, kwargs))
            tensors = [x for x in values if isinstance(x, torch.Tensor)]
            on_mps = any(x.device.type == 'mps' for x in tensors) or 'mps' in str(kwargs.get('device', ''))
            selected = any(part in name for part in ('attention', 'mm.', 'bmm.', 'addmm.', 'convolution',
                'conv_transpose', '_to_copy', 'copy_', 'layer_norm', 'softmax', 'upsample', 'gelu'))
            timed = on_mps and selected
            stage = probe.context().stack[-1]['stage'] if probe.context().stack else 'outside'
            shapes = tuple(tuple(x.shape) for x in tensors[:3])
            devices = tuple(str(x.device) for x in tensors[:3])
            key = (stage, name, shapes, devices, str(kwargs.get('device', '')), str(kwargs.get('dtype', '')))
            row = self.rows.setdefault(key, {'calls': 0, 'completed_seconds': 0., 'prior_queue_drain_seconds': 0., 'timed': timed})
            if timed:
                before = active_time(); torch.mps.synchronize()
                row['prior_queue_drain_seconds'] += active_time()-before
            started = active_time()
            result = func(*args, **kwargs)
            if timed:
                torch.mps.synchronize()
                row['completed_seconds'] += active_time()-started
            row['calls'] += 1
            return result

        def save(self):
            fields = ('stage', 'operation', 'input_shapes', 'input_devices', 'requested_device', 'requested_dtype')
            write_json(output, {'scope': 'Selected synchronous ATen operation latencies on one instrumented frame; includes host/runtime/completion wait, not pure GPU kernel time',
                'unselected_operations': 'Counted only; completed_seconds=0 is unmeasured, not free',
                'prior_queue_drain': 'Reported separately; never charged to the next operation',
                'operations': [{**dict(zip(fields, key)), **row} for key, row in self.rows.items()]})
    return Operations()


@contextmanager
def pipeline_hooks(probe):
    from src import continuous_tracking, sam2_tracking
    from src.benchmarking.real_video import DiskTrackingFrames
    from src.tracking_source import TrackingSource
    from src.video_source import FileVideoSource
    with ExitStack() as stack:
        for obj, name, stage, gpu in [
            (TrackingSource, 'read', 'source_read_resize', False),
            (FileVideoSource, 'read', 'video_decode', False),
            (sam2_tracking.CPUVideoFrames, '__getitem__', 'frame_tensor_cache_or_prefetch_wait', False),
            (sam2_tracking.TrackingDiagnostics, 'evaluate', 'mask_health_diagnostics_cpu', False),
            (DiskTrackingFrames, 'save', 'mask_persistence', False),
            (sam2_tracking, 'as_numpy', 'output_to_cpu', True),
        ]:
            probe.wrap(stack, obj, name, stage, gpu)
        original_read = sam2_tracking.CPUVideoFrames._read
        def read(loader, index):
            phase = 'prefetch' if threading.get_ident() != probe.owner else probe.context().phase
            with probe.frame(phase, index), probe.span('rgb_resize_normalization_cpu'):
                return original_read(loader, index)
        stack.enter_context(patch.object(sam2_tracking.CPUVideoFrames, '_read', read))
        original_attention = sam2_tracking.query_chunked_attention
        def attention(torch, implementation, q, k, v, chunk_size, **kwargs):
            domain = probe.context().stack[-1]['stage'] if probe.context().stack else 'outside'
            shape = (probe.context().phase, probe.context().frame, domain, tuple(q.shape), tuple(k.shape), str(q.dtype))
            probe.attention[shape] += 1
            def completed(*args, **options):
                with probe.span('scaled_dot_product_attention', gpu=True):
                    return implementation(*args, **options)
            return original_attention(torch, completed, q, k, v, chunk_size, **kwargs)
        stack.enter_context(patch.object(sam2_tracking, 'query_chunked_attention', attention))
        render = continuous_tracking.render_tracking_video
        def render_measured(*args, **kwargs):
            with probe.frame('export', None), probe.span('video_render_export'):
                return render(*args, **kwargs)
        stack.enter_context(patch.object(continuous_tracking, 'render_tracking_video', render_measured))
        yield


def profiled_factory(probe, torch, output, operator_frames):
    from src.sam2_tracking import SAM2VideoTracker
    from src.tracking_backends import ConfiguredTracker

    class ProfiledSAM2(SAM2VideoTracker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.hooks = ExitStack()

        def _move_to_cpu(self, exc):
            raise RuntimeError('MPS profiling aborted instead of timing a CPU fallback') from exc

        def _build(self, device_override=None):
            with probe.span('model_load'):
                super()._build(device_override)
            if self.device != 'mps':
                raise RuntimeError('This profile requires actual MPS execution')
            for obj, name, stage in [
                (self.predictor, '_get_image_feature', 'image_feature_cache_transfer'),
                (self.predictor, 'forward_image', 'image_encoder_and_projection'),
                (self.predictor.image_encoder, 'forward', 'image_encoder'),
                (self.predictor, '_prepare_memory_conditioned_features', 'memory_gather_transfer_position'),
                (self.predictor.memory_attention, 'forward', 'temporal_memory_attention'),
                (self.predictor, '_forward_sam_heads', 'mask_head_other'),
                (self.predictor.sam_prompt_encoder, 'forward', 'prompt_encoder'),
                (self.predictor.sam_mask_decoder, 'forward', 'mask_decoder'),
                (self.predictor, '_encode_new_memory', 'memory_encode_other'),
                (self.predictor.memory_encoder, 'forward', 'memory_encoder'),
                (self.predictor, '_run_single_frame_inference', 'state_offload_frame_bookkeeping'),
                (self.predictor, '_get_orig_video_res_output', 'output_resize'),
            ]:
                probe.wrap(self.hooks, obj, name, stage, True)
            for name, stage in [('convert', 'mask_conversion_cpu'), ('_memory_sample', 'memory_pressure_sampling'),
                                ('_synchronize', 'existing_frame_completion_wait')]:
                probe.wrap(self.hooks, self, name, stage)

        def initialize(self, frame, components):
            with probe.frame('initialize', frame.index), probe.span('tracker_initialize'):
                super().initialize(frame, components)

        def update(self, frame):
            phase = 'operator_sample' if frame.index in operator_frames else 'track'
            with probe.frame(phase, frame.index), probe.span('tracker_update'):
                if frame.index not in operator_frames:
                    return super().update(frame)
                operations = operator_probe(torch, probe, output/f'operators_{frame.index:06d}.json')
                try:
                    with operations:
                        return super().update(frame)
                finally:
                    operations.save()

        def close(self):
            try:
                with probe.frame('cleanup', None), probe.span('tracker_cleanup'):
                    super().close()
            finally:
                self.hooks.close()

    return lambda config, source, device: ConfiguredTracker(config, source, device, sam_factory=ProfiledSAM2)


def run(segment, mode, root=ROOT, operator_frames=(90, 91)):
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0':
        raise ValueError('Set PYTORCH_ENABLE_MPS_FALLBACK=0 before starting Python')
    import torch
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS is unavailable')
    directory = root/segment/mode
    if (directory/'summary.json').exists():
        raise ValueError(f'Refusing to overwrite an existing measurement: {directory}')
    config = load_config('configs/lunch_sam2_study.yaml')
    if mode != 'stages':
        raise ValueError('Use tools.track_food for the uninstrumented reference')
    probe = StageProbe(torch.mps.synchronize)
    with pipeline_hooks(probe):
        report = run_continuous_tracking(config, INITIAL if segment == 'primary' else None, directory,
            max_frames=120, tracker_factory=profiled_factory(probe, torch, directory, set(operator_frames)),
            start_frame=SEGMENTS[segment], initial_state_from=CACHED if segment == 'difficult' else None)
    assert report['tracking']['device'] == 'mps' and report['tracking']['fallback_reason'] is None
    rows = probe.export()
    stable = [r for r in rows if r['thread'] == 'main' and r['phase'] == 'track' and 16 <= r['range_frame_index'] < 120]
    by_stage = defaultdict(lambda: {'calls': 0, 'inclusive_seconds': 0., 'exclusive_seconds': 0.})
    for row in stable:
        for key in by_stage[row['stage']]:
            by_stage[row['stage']][key] += row[key]
    count = len({r['range_frame_index'] for r in stable})
    attention_fields = ('phase', 'range_frame_index', 'domain', 'query_shape', 'key_shape', 'dtype')
    write_json(directory/'stage_profile.json', {'clock': clock_description(), 'torch': torch.__version__,
        'synchronization': 'MPS drained before/after named GPU spans; nested exclusive times avoid double counting',
        'cpu_profiler_supported_activities': [str(x) for x in torch.profiler.supported_activities()],
        'steady_state': {'range': [16, 119], 'excluded_operator_frames': list(operator_frames), 'frames': count,
            'main_thread_stages': dict(by_stage)},
        'background_preprocessing': 'Worker work overlaps the main thread; do not add it to critical-path percentages',
        'stages': rows,
        'attention_shapes': [{**dict(zip(attention_fields, key)), 'logical_calls': n} for key, n in probe.attention.items()],
        'source_sha256': report['context']['source_sha256'], 'initialization': report['context']['initialization'],
        'implementation_sha256': file_hash(Path(__file__)),
        'notice': 'Serialized diagnostic pass, not an optimized FPS result; operation-sample frames excluded from steady stage totals'})
    print(json.dumps({'segment': segment, 'steady_frames': count, 'stages': dict(by_stage)}, indent=2))


def summarize(root=ROOT):
    """Read only the new profiling artifacts; never rerun inference."""
    from src.benchmarking.real_video import DiskTrackingFrames
    import numpy as np
    results = {}
    for segment in SEGMENTS:
        directory = root/segment
        reference = json.loads((directory/'reference/summary.json').read_text())
        measured = json.loads((directory/'stages/summary.json').read_text())
        profile = json.loads((directory/'stages/stage_profile.json').read_text())
        for key in ('tracking', 'initialization', 'source_sha256', 'count', 'start_frame', 'resolution', 'implementation'):
            if reference['context'][key] != measured['context'][key]:
                raise ValueError(f'Profiling changed {key} for {segment}')
        # The shared harness only resolves an implicit checkpoint for its default
        # factory. Resolve the actual tracker metadata for this wrapped factory,
        # rather than comparing its intentionally unset context cache field.
        checkpoint_hashes = [file_hash(Path(r['tracking']['checkpoint'])) for r in (reference, measured)]
        if checkpoint_hashes[0] != checkpoint_hashes[1] or checkpoint_hashes[0] != reference['context']['checkpoint_sha256']:
            raise ValueError('Profiling changed the loaded checkpoint')
        for report in (reference, measured):
            if report['tracking']['device'] != 'mps' or report['tracking']['fallback_reason'] is not None:
                raise ValueError('Profile contains a non-MPS run')
        stable = profile['steady_state']['main_thread_stages']
        frames = profile['steady_state']['frames']
        total = stable['tracker_update']['inclusive_seconds']
        groups = {
            'image_encoder_and_projection': stable['image_encoder_and_projection']['inclusive_seconds'],
            'temporal_memory_attention': stable['temporal_memory_attention']['inclusive_seconds'],
            'memory_gather_transfer_position': stable['memory_gather_transfer_position']['exclusive_seconds'],
            'prompt_mask_decode_and_head_postprocess': stable['mask_head_other']['inclusive_seconds'],
            'new_memory_encoding': stable['memory_encode_other']['inclusive_seconds'],
            'state_offload_and_frame_bookkeeping': stable['state_offload_frame_bookkeeping']['exclusive_seconds'],
            'image_feature_cache_transfer': stable['image_feature_cache_transfer']['exclusive_seconds'],
            'output_resize': stable['output_resize']['inclusive_seconds'],
            'mask_conversion_and_output_to_cpu': stable['mask_conversion_cpu']['inclusive_seconds'],
            'mask_health_diagnostics_cpu': stable['mask_health_diagnostics_cpu']['inclusive_seconds'],
        }
        groups['other_tracker_update_and_wait'] = total-sum(groups.values())
        assert groups['other_tracker_update_and_wait'] >= -1e-6
        stage_table = [{'stage': name, 'milliseconds_per_frame': 1000*seconds/frames,
                        'percent_of_synchronized_tracker_update': 100*seconds/total}
                       for name, seconds in sorted(groups.items(), key=lambda x: -x[1])]
        with (directory/'stage_breakdown.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(stage_table[0])); writer.writeheader(); writer.writerows(stage_table)
        stores = [DiskTrackingFrames(directory/name/'tracking_frames', r['context'])
                  for name, r in [('reference', reference), ('stages', measured)]]
        ious, identical = [], 0
        for index in range(120):
            a, b = [{c.component_id: c for c in store[index]} for store in stores]
            assert a.keys() == b.keys()
            for identifier in a:
                x, y = a[identifier], b[identifier]
                assert x.label == y.label
                union = np.count_nonzero(x.mask | y.mask)
                ious.append(np.count_nonzero(x.mask & y.mask)/union if union else 1.)
                identical += int(np.array_equal(x.mask, y.mask))
        operations = []
        for path in sorted((directory/'stages').glob('operators_*.json')):
            sample = json.loads(path.read_text())
            operations.append({'range_frame_index': int(path.stem.split('_')[-1]),
                'source_frame_index': SEGMENTS[segment]+int(path.stem.split('_')[-1]),
                'timed_completed_seconds': sum(r['completed_seconds'] for r in sample['operations']),
                'prior_queue_drain_seconds': sum(r['prior_queue_drain_seconds'] for r in sample['operations']),
                'top_operations': sorted([r for r in sample['operations'] if r['timed']], key=lambda x: -x['completed_seconds'])[:15]})
        results[segment] = {'source_range': [SEGMENTS[segment], SEGMENTS[segment]+119],
            'actual_checkpoint_sha256': checkpoint_hashes[0],
            'reference': reference['performance'], 'reference_tracking': reference['tracking'],
            'instrumented': measured['performance'], 'instrumented_tracking': measured['tracking'],
            'steady_profile_frames': frames, 'synchronized_milliseconds_per_frame': total*1000/frames,
            'stage_breakdown': stage_table, 'operation_samples': operations,
            'mask_equivalence': {'compared': len(ious), 'identical': identical, 'mean_iou': float(np.mean(ious)), 'min_iou': min(ious)},
            'notice': 'Stage percentages belong to the synchronized pass. Extra synchronization changes scheduling; they are not exact fractions of the uninstrumented reference.'}
    write_json(root/'profile_report.json', {'segments': results,
        'architecture_changed': False, 'production_code_changed': False,
        'method': 'Fresh uninstrumented references plus synchronized nested stage spans; selected synchronous ATen operation probes on two warmed frames per segment',
        'limitations': ['MPS operation timings include host/runtime/completion latency, not pure Metal kernel time',
                        'Only CPU activity is available to installed torch.profiler; its enqueue times are not treated as GPU timings',
                        'Background preprocessing overlaps inference and is excluded from additive main-thread percentages']})
    print(json.dumps({s: {'stages': r['stage_breakdown'], 'masks': r['mask_equivalence']} for s, r in results.items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--segment', choices=SEGMENTS)
    parser.add_argument('--summarize', action='store_true', help='Summarize new profiling caches without inference')
    parser.add_argument('--output', type=Path, default=ROOT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    if args.summarize:
        summarize(args.output)
    elif args.segment:
        run(args.segment, 'stages', args.output)
    else:
        parser.error('Specify --segment or --summarize')


if __name__ == '__main__':
    main()
