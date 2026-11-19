from copy import deepcopy
from contextlib import nullcontext
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.config import DEFAULTS, load_config, validate
from src.continuous_tracking import load_initial_masks, run_continuous_tracking
from src.sam2_tracking import SAM2VideoTracker, TrackingDiagnostics, query_chunked_attention
from src.tracking_source import TrackingSource
from tests.test_sam2_tracking import Predictor, Source, cfg, component


def video(path, count=6, shape=(48, 64)):
    h, w = shape
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (w, h))
    assert writer.isOpened()
    for index in range(count):
        writer.write(np.full((h, w, 3), index*20, np.uint8))
    writer.release()


def initialization(path):
    path.mkdir()
    cv2.imwrite(str(path/'mask.png'), component().mask.astype(np.uint8)*255)
    (path/'index.json').write_text(json.dumps({'instances': [{'component_id': 'reviewed_rice', 'label': 'rice', 'mask': 'mask.png'}]}))


class Wrapper:
    backend = 'sam2_video'
    def __init__(self, config, source, device):
        self.tracker = SAM2VideoTracker(config, source, predictor_factory=Predictor, state_initializer=lambda p: p.init_state())
    def initialize(self, frame, components): self.tracker.initialize(frame, components)
    def update(self, frame): return self.tracker.update(frame)
    def metadata(self): return self.tracker.metadata()
    def close(self): self.tracker.close()


def test_short_range_resize_and_original_pixel_coordinates(tmp_path):
    path = tmp_path/'video.mp4'; video(path, shape=(96, 160))
    source = TrackingSource(path, start_frame=2, max_frames=3, max_dimension=80)
    try:
        first = source.read(0)
        assert first.index == 0 and first.timestamp == .2
        assert first.image.shape == (48, 80, 3) and source.native_shape == (96, 160)
        assert source.read(0) is first
        mask = np.zeros((96, 160), bool); mask[:20, :20] = True
        resized = source.scale_mask(mask)
        assert resized.shape == (48, 80) and resized.sum() == 100
        assert source.scale_points([[80, 48]]).tolist() == [[40., 24.]]
        with pytest.raises(ValueError, match='outside'): source.scale_points([[160, 0]])
        with pytest.raises(ValueError, match='original'): source.scale_mask(np.ones((10, 10), bool))
        with pytest.raises(IndexError): source.read(3)
    finally:
        source.close()


def test_start_masks_are_checked_before_resize(tmp_path):
    path = tmp_path/'video.mp4'; video(path)
    initial = tmp_path/'initial'; initialization(initial)
    source = TrackingSource(path, start_frame=1)
    try:
        frame, native = source.read(0), source.native_frame(0)
        cv2.imwrite(str(tmp_path/'initial_frame.png'), native.image)
        selected, _ = load_initial_masks(initial, frame, cfg(), native, source.scale_mask)
        assert selected[0].label == 'rice'
        cv2.imwrite(str(tmp_path/'initial_frame.png'), np.zeros_like(native.image))
        with pytest.raises(ValueError, match='selected source frame'):
            load_initial_masks(initial, frame, cfg(), native, source.scale_mask)
    finally:
        source.close()


def test_late_range_requires_matching_initialization_and_reports_absolute_frames(tmp_path):
    path = tmp_path/'video.mp4'; video(path)
    initial = tmp_path/'initial'; initialization(initial)
    value = cfg(); value['video'] = str(path)
    with pytest.raises(ValueError, match='frame-zero masks'):
        run_continuous_tracking(value, initial, tmp_path/'invalid', start_frame=2, max_frames=3, tracker_factory=Wrapper)
    baseline = tmp_path/'baseline'
    run_continuous_tracking(value, initial, baseline, tracker_factory=Wrapper)
    output = tmp_path/'range'
    result = run_continuous_tracking(value, None, output, max_frames=3, start_frame=2,
                                    initial_state_from=baseline, tracker_factory=Wrapper,
                                    corrections=[{'frame_index': 3, 'component_id': 'component_01', 'points': [[15, 15]], 'labels': [1]}])
    assert (result['start_frame'], result['end_frame'], result['processed_frames']) == (2, 4, 3)
    assert 'not new manual review' in result['initialization_source']['notice']
    rows = list(csv.DictReader((output/'tracking_diagnostics.csv').open()))
    assert [int(r['frame_index']) for r in rows] == [2, 3, 4]
    assert [float(r['timestamp']) for r in rows] == [.2, .3, .4]
    assert result['rendering']['source_start_frame'] == 2
    assert result['tracking']['corrections'][0]['frame_index'] == 1
    def forbidden(*args): raise AssertionError('Cached rendering must not initialize a tracker')
    cached = run_continuous_tracking(value, None, output, max_frames=3, start_frame=2, initial_state_from=baseline,
                                    tracker_factory=forbidden,
                                    corrections=[{'frame_index': 3, 'component_id': 'component_01', 'points': [[15, 15]], 'labels': [1]}])
    assert cached['performance']['tracking_cache_reused']
    assert not cached['performance']['inference_benchmark_valid']
    assert cached['performance']['effective_tracking_fps'] is None
    assert cached['performance']['tracking_active_seconds'] == 0


def test_correction_outside_requested_range_is_an_error(tmp_path):
    path = tmp_path/'video.mp4'; video(path)
    initial = tmp_path/'initial'; initialization(initial)
    value = cfg(); value['video'] = str(path)
    with pytest.raises(ValueError, match='outside the requested range'):
        run_continuous_tracking(value, initial, tmp_path/'out', max_frames=3, tracker_factory=Wrapper,
                                corrections=[{'frame_index': 5, 'component_id': 'component_01'}])


def test_disconnected_regions_keep_one_semantic_id_and_correct_in_existing_state():
    model = SAM2VideoTracker(cfg(), Source(), predictor_factory=Predictor, state_initializer=lambda p: p.init_state())
    c = component('broccoli', 'broccoli'); c.mask[32:40, 40:48] = True
    model.initialize(Source().read(0), [c])
    result = model.update(Source().read(1))
    assert np.array_equal(result[0].mask, c.mask)
    corrected = c.copy(); corrected.mask[28:32, 30:34] = True
    model.correct(Source().read(1), components=[corrected])
    result = model.update(Source().read(2))
    assert np.array_equal(result[0].mask, corrected.mask)
    assert result[0].component_id == 'broccoli' and result[0].label == 'broccoli'
    assert model.predictor.state_count == 1 and model.predictor.starts == [0, 1]
    assert np.array_equal(model.convert([1], np.where(c.mask, 1e-5, -1e-5)[None, None])[0].mask, c.mask)


def test_fragment_loss_diagnostics_do_not_modify_masks():
    c = component(); c.mask[:] = False; c.mask[2:12, 2:12] = True; c.mask[25:35, 40:50] = True
    diagnostics = TrackingDiagnostics(deepcopy(DEFAULTS['tracking']['diagnostics']), [c])
    lost_piece = c.copy(); lost_piece.mask[25:35, 40:50] = False
    before = lost_piece.mask.copy()
    row = diagnostics.evaluate([lost_piece])[0]
    assert 'Disconnected mask region may be missing' in row['reason']
    assert row['status'] == 'UNCERTAIN' and row['fragment_count'] == 1
    assert row['bbox'] == [2, 2, 12, 12] and row['centroid'] == [6.5, 6.5]
    assert row['initial_area_fraction'] == .5 and row['overlap_fraction'] == 0
    assert np.array_equal(lost_piece.mask, before)


def test_new_config_options_reject_unsupported_values():
    for key, wrong in [('image_size', 641), ('precision', 'int8'), ('compile_vos', 'yes'),
                       ('async_frame_loading', 1), ('mps_attention_query_chunk_size', -1)]:
        value = cfg(); value['tracking']['sam2'][key] = wrong
        with pytest.raises(ValueError): validate(value)
    value = cfg(); value['tracking']['max_dimension'] = 0
    with pytest.raises(ValueError): validate(value)


def test_cli_benchmark_defaults_to_120_and_forwards_start(monkeypatch, tmp_path):
    import tools.track_food as cli
    path = tmp_path/'config.yaml'; path.write_text('video: video.mp4\n')
    calls = []
    def run(config, masks, output, max_frames, force, corrections, **kwargs):
        calls.append((config, max_frames, kwargs))
        return {'tracking': {'backend': 'sam2_video', 'device': 'cpu'}, 'rendering': {'video': 'unit.mp4'},
                'performance': {'tracking_cache_reused': False, 'tracking_active_seconds': 1., 'effective_tracking_fps': 120.,
                                'total_active_seconds': 2., 'clock': 'unit', 'phases_seconds': {}, 'tracker_phases_seconds': {}}}
    monkeypatch.setattr(cli, 'run_continuous_tracking', run)
    assert cli.main(['--config', str(path), '--initial-state-from', str(tmp_path), '--benchmark', '--start-frame', '300',
                     '--tracking-max-dimension', '640', '--encoder-size', '640']) == 0
    config, maximum, kwargs = calls[0]
    assert maximum == 120 and kwargs['start_frame'] == 300
    assert config['tracking']['sam2']['image_size'] == 640 and config['tracking']['max_dimension'] == 640


def test_cuda_build_uses_official_vos_option_and_keeps_cuda(monkeypatch, tmp_path):
    from src import sam2_tracking as module
    calls = []
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True, synchronize=lambda: None),
                                 backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)))
    def build(*args, **kwargs):
        calls.append((args, kwargs)); return Predictor()
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)
    monkeypatch.setitem(sys.modules, 'sam2.build_sam', SimpleNamespace(build_sam2_video_predictor=build))
    monkeypatch.setattr(module, 'resolve_checkpoint', lambda c: tmp_path/'tiny.pt')
    value = cfg(); value['tracking']['sam2'].update(compile_vos=True, precision='auto', image_size=640)
    model = SAM2VideoTracker(value, Source())
    model._build()
    assert calls[0][1]['device'] == 'cuda' and calls[0][1]['vos_optimized'] is True
    assert '++model.image_size=640' in calls[0][1]['hydra_overrides_extra']
    assert model.device == 'cuda' and model.precision == 'bfloat16' and model.fallback_reason is None


def test_query_chunking_retains_all_keys_and_matches_attention():
    torch = pytest.importorskip('torch')
    torch.manual_seed(5)
    q, k, v = torch.randn(1, 2, 25, 8), torch.randn(1, 2, 39, 8), torch.randn(1, 2, 39, 8)
    original = torch.nn.functional.scaled_dot_product_attention
    sizes = []
    def attention(q, k, v, **kwargs):
        sizes.append((q.shape[-2], k.shape[-2])); return original(q, k, v, **kwargs)
    with torch.inference_mode():
        expected = original(q, k, v, dropout_p=0.)
        actual = query_chunked_attention(torch, attention, q, k, v, 7, dropout_p=0.)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-5)
    assert sizes == [(7, 39), (7, 39), (7, 39), (4, 39)]
    sizes.clear()
    query_chunked_attention(torch, attention, q, k, v, 7, is_causal=True)
    assert sizes == [(25, 39)]


def test_cpu_fallback_converts_cached_autocast_features_without_reset(monkeypatch):
    torch = pytest.importorskip('torch')
    class Movable(Predictor):
        def to(self, device): self.device = device; return self
    model = SAM2VideoTracker(cfg(), Source(), predictor_factory=Movable, state_initializer=lambda p: p.init_state())
    model.initialize(Source().read(0), [component()])
    original_state = model.predictor.state_count
    model.torch, model.device, model.precision = torch, 'mps', 'float16'
    model.state['cached_features'] = {0: torch.tensor([.25, .5], dtype=torch.float16)}
    monkeypatch.setattr(model, '_memory_sample', lambda index: None)
    model._move_to_cpu(RuntimeError('test accelerator failure'))
    assert model.state['cached_features'][0].dtype == torch.float32
    assert model.state['cached_features'][0].tolist() == [.25, .5]
    assert model.device == 'cpu' and model.precision == 'float32'
    assert model.predictor.state_count == original_state and model.id_map == {'component_01': 1}


def test_comparison_cli_can_label_a_sam_baseline_correctly(monkeypatch, capsys):
    from tools import compare_tracking
    calls = []
    monkeypatch.setattr(compare_tracking, 'compare_videos', lambda *args: calls.append(args) or 'out.mp4')
    compare_tracking.main(['--old', 'old.mp4', '--new', 'new.mp4', '--output', 'out.mp4',
                           '--old-title', 'ORIGINAL SAM 2', '--new-title', 'OPTIMIZED SAM 2 + CORRECTION'])
    assert calls == [('old.mp4', 'new.mp4', 'out.mp4', 'ORIGINAL SAM 2', 'OPTIMIZED SAM 2 + CORRECTION')]
    assert 'out.mp4' in capsys.readouterr().out
