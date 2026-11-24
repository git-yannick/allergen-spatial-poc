"""Scoped observation of the existing adapter/pipeline; no CUTIE implementation here.

Line boundaries identify existing operations without moving/repeating tensor work.
Fail closed if those source boundaries change. Only the two target Python frames
receive line tracing; CUTIE internals receive no line tracing. All patches restore.
"""
from collections import defaultdict
from contextlib import contextmanager, ExitStack
import functools
import inspect
import sys
from unittest.mock import patch

from src.tracking_performance import active_time


@functools.lru_cache(maxsize=None)
def line(function, prefix, occurrence=0):
    lines, start = inspect.getsourcelines(function)
    matches = [start+i for i, text in enumerate(lines) if text.strip().startswith(prefix)]
    if len(matches) <= occurrence:
        raise RuntimeError(f'Benchmark boundary changed: {function.__qualname__}: {prefix}')
    return matches[occurrence]


class Probe:
    def __init__(self, torch):
        self.torch = torch
        self.rows = defaultdict(lambda: defaultdict(float))
        self.shared = defaultdict(float)
        self.index = None
        self.phase = 'setup'
        self.forward = False
        self.stage = None
        self.stack = []
        self.peak_live = self.peak_driver = 0
        self.sync_calls = 0
        self.sync_wait_seconds = 0.
        self.forward_totals = {}
        self.track_totals = {}
        self.export_totals = {}
        self.detail = defaultdict(lambda: defaultdict(float))

    def sync(self):
        started = active_time()
        self.torch.mps.synchronize()
        self.sync_wait_seconds += active_time()-started
        self.sync_calls += 1

    def memory(self):
        self.peak_live = max(self.peak_live, self.torch.mps.current_allocated_memory())
        self.peak_driver = max(self.peak_driver, self.torch.mps.driver_allocated_memory())

    def begin(self, name, gpu=False):
        if gpu:
            self.sync()
        node = dict(name=name, gpu=gpu, started=active_time(), children=0., index=self.index)
        self.stack.append(node)
        return node

    def end(self, node):
        if node['gpu']:
            self.sync()
        elapsed = active_time()-node['started']
        assert self.stack.pop() is node
        if self.stack:
            self.stack[-1]['children'] += elapsed
        target = self.shared if node['index'] is None else self.rows[node['index']]
        target[node['name']] += max(0., elapsed-node['children'])
        if node['gpu']:
            self.memory()
        return elapsed

    @contextmanager
    def span(self, name, gpu=False):
        node = self.begin(name, gpu)
        try:
            yield
        finally:
            self.end(node)

    def wrap(self, stack, obj, name, stage, gpu=False):
        original = getattr(obj, name)
        @functools.wraps(original)
        def measured(*args, **kwargs):
            with self.span(stage, gpu):
                return original(*args, **kwargs)
        stack.enter_context(patch.object(obj, name, measured))


@contextmanager
def observe_forward(probe):
    """Observe the REAL _forward function, including its existing correction path."""
    from src.cutie_tracking_experiment import CutieSmallTracker
    function = CutieSmallTracker._forward
    boundaries = sorted([
        (function.__code__.co_firstlineno, 'preprocessing', False),
        (line(function, 'image = torch.from_numpy'), 'tensor_preprocessing', True),
        (line(function, 'options = {}'), 'correction_preparation', True),
        (line(function, 'probabilities = self.processor.step'), 'cutie_inference', True),
        (line(function, "if probabilities.device.type"), 'mask_conversion', True),
        (line(function, 'torch.mps.synchronize()'), 'output_transfer', True),
        (line(function, 'if not np.isfinite'), 'mask_postprocessing', False),
        (line(function, 'self._sample(frame.index)'), 'adapter_diagnostics', False),
    ])
    original_to = probe.torch.Tensor.to
    def transfer(tensor, *args, **kwargs):
        if probe.forward and probe.stage in {'tensor_preprocessing', 'correction_preparation'}:
            with probe.span('cpu_to_mps', gpu=True):
                return original_to(tensor, *args, **kwargs)
        return original_to(tensor, *args, **kwargs)

    node = None
    old_trace = sys.gettrace()
    if old_trace is not None and not getattr(old_trace, '_cutie_benchmark', False):
        raise RuntimeError('Run benchmark outside a debugger/coverage tracer')

    def trace(frame, event, arg):
        nonlocal node
        if frame.f_code is not function.__code__:
            return None
        if event == 'call':
            probe.forward = True
            probe.index = frame.f_locals['frame'].index
        if event == 'line':
            _, name, gpu = next(b for b in reversed(boundaries) if frame.f_lineno >= b[0])
            if name != probe.stage:
                if node is not None:
                    probe.end(node)
                probe.stage = name
                node = probe.begin(name, gpu)
        elif event == 'return':
            if node is not None:
                probe.end(node)
                node = None
            probe.forward = False
            probe.stage = None
        return trace
    try:
        with patch.object(probe.torch.Tensor, 'to', transfer):
            sys.settrace(trace)
            yield
    finally:
        sys.settrace(old_trace)
        if node is not None:
            probe.end(node)
        probe.forward = False
        probe.stage = None


def tracker_factory(probe, masks, detailed=False):
    from src.cutie_tracking_experiment import CutieSmallTracker

    class ObservedCutie(CutieSmallTracker):
        def initialize(self, frame, components):
            # Do not trace thousands of import/model-constructor Python calls.
            # _forward installs its own observer for the actual first frame.
            previous = sys.gettrace()
            try:
                sys.settrace(None)
                return super().initialize(frame, components)
            finally:
                sys.settrace(previous)

        def _forward(self, frame, channels=None):
            # No copy/reimplementation of preprocessing, step, output or correction.
            probe.index = frame.index
            probe.sync()
            started = active_time()
            if detailed and not getattr(self, '_detail_installed', False):
                self._detail_installed = True
                self._detail_hooks = ExitStack()
                for obj, name in [(self.model, 'encode_image'), (self.model, 'transform_key'),
                                  (self.processor.memory, 'read'), (self.model, 'segment'),
                                  (self.model, 'encode_mask'), (self.processor.memory, 'add_memory')]:
                    original = getattr(obj, name)
                    def wrap(original, name):
                        @functools.wraps(original)
                        def measured(*a, **kw):
                            probe.sync(); start = active_time()
                            try:
                                return original(*a, **kw)
                            finally:
                                probe.sync()
                                probe.detail[probe.index][name] += active_time()-start
                        return measured
                    self._detail_hooks.enter_context(patch.object(obj, name, wrap(original, name)))
            with observe_forward(probe):
                result = super()._forward(frame, channels)
            probe.sync()
            probe.forward_totals[frame.index] = active_time()-started
            # Hash/copy verification is outside the model-only processing timer.
            if masks is not None:
                masks(frame.index, result)
            probe.memory()
            return result

        def close(self):
            if getattr(self, '_detail_installed', False):
                self._detail_hooks.close()
            return super().close()

    return ObservedCutie


@contextmanager
def pipeline_hooks(probe):
    """Time the unchanged two-pass run_continuous_tracking, including MP4 validation."""
    from src import continuous_tracking as pipeline
    from src.benchmarking import tracking_rendering as renderer
    from src.benchmarking.real_video import DiskTrackingFrames
    from src.tracking_source import TrackingSource
    from src.video_source import FileVideoSource
    import csv
    import logging

    run = pipeline.run_continuous_tracking
    render = renderer.render_tracking_video
    loop_start = line(run, 'with performance.measure("frame_loading_seconds")', 1)
    loop_end = line(run, 'for index in range(count):')
    export_start = line(render, 'first = annotate_tracking_frame')
    export_next = line(render, 'annotated = annotate_tracking_frame')
    export_end = line(render, 'for index in range(1, count):')
    tracking_started = export_started = None
    original_trace = sys.gettrace()

    def trace(frame, event, arg):
        nonlocal tracking_started, export_started
        if frame.f_code not in {run.__code__, render.__code__}:
            return None
        if event != 'line':
            return trace
        if frame.f_code is run.__code__:
            if frame.f_lineno == loop_end and tracking_started is not None:
                probe.sync()
                probe.track_totals[probe.index] = active_time()-tracking_started
                tracking_started = None
                probe.index = None
            elif frame.f_lineno == loop_start:
                probe.index = frame.f_locals['index']
                probe.sync(); tracking_started = active_time()
        else:
            if frame.f_lineno == export_end and export_started is not None:
                probe.export_totals[probe.index] = active_time()-export_started
                export_started = None
                probe.index = None
            elif frame.f_lineno in {export_start, export_next}:
                probe.index = 0 if frame.f_lineno == export_start else frame.f_locals['index']
                export_started = active_time()
        return trace

    trace._cutie_benchmark = True

    # observe_forward temporarily installs its own narrow tracer; restore this one
    # afterwards, without tracing CUTIE internals or modifying application code.
    with ExitStack() as stack:
        for obj, name, stage in [
            (TrackingSource, 'read', 'frame_decoding_and_resize'),
            (FileVideoSource, 'read', 'video_decode'),
            (DiskTrackingFrames, '__getitem__', 'cached_mask_loading'),
            (DiskTrackingFrames, 'save', 'mask_writing'),
            (DiskTrackingFrames, 'flush', 'result_writing'),
            (renderer, 'annotate_tracking_frame', 'rendering'),
            (pipeline, 'write_json', 'result_writing'),
            (pipeline, 'save_predictions', 'result_writing'),
        ]:
            probe.wrap(stack, obj, name, stage)
        original_writer = csv.DictWriter
        def writer(*args, **kwargs):
            instance = original_writer(*args, **kwargs)
            original_row = instance.writerow
            def row(record):
                with probe.span('logging'):
                    return original_row(record)
            instance.writerow = row
            return instance
        stack.enter_context(patch.object(csv, 'DictWriter', writer))
        original_log = logging.Logger._log
        def log(logger, *args, **kwargs):
            if logger.name == pipeline.__name__:
                with probe.span('logging'):
                    return original_log(logger, *args, **kwargs)
            return original_log(logger, *args, **kwargs)
        stack.enter_context(patch.object(logging.Logger, '_log', log))
        original_video_writer = renderer.cv2.VideoWriter
        class Writer:
            def __init__(self, *args, **kwargs):
                with probe.span('video_writing'):
                    self.inner = original_video_writer(*args, **kwargs)
            def isOpened(self):
                return self.inner.isOpened()
            def write(self, image):
                with probe.span('video_writing'):
                    return self.inner.write(image)
            def release(self):
                with probe.span('video_writing'):
                    return self.inner.release()
        stack.enter_context(patch.object(renderer.cv2, 'VideoWriter', Writer))
        original_render = pipeline.render_tracking_video
        def exporting(*args, **kwargs):
            probe.phase = 'export'; probe.index = None
            start = active_time()
            try:
                return original_render(*args, **kwargs)
            finally:
                probe.shared['export_total'] = active_time()-start
                probe.index = None; probe.phase = 'finalize'
        stack.enter_context(patch.object(pipeline, 'render_tracking_video', exporting))
        try:
            sys.settrace(trace)
            yield
        finally:
            sys.settrace(original_trace)
