from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from src.models import FoodComponent
from src.cutie_tracking_experiment import CutieSmallTracker, full_mask_channels


def test_full_mask_initialization_keeps_disconnected_regions_and_semantic_order():
    components = []
    for i, label in enumerate(['rice', 'broccoli', 'tofu', 'fried chicken'], 1):
        mask = np.zeros((20, 30), bool); mask[i:i+2, i:i+2] = True; mask[15:17, i:i+2] = True
        components.append(FoodComponent(f'component_{i:02d}', label, mask))
    original = [c.mask.copy() for c in components]
    ordered, channels = full_mask_channels(list(reversed(components)))
    assert [c.component_id for c in ordered] == [c.component_id for c in components]
    assert channels.shape == (4, 20, 30)
    assert np.array_equal(channels, np.stack(original))
    assert all(np.array_equal(c.mask, m) for c, m in zip(components, original))
    with pytest.raises(ValueError):
        full_mask_channels(components[:3])


def test_mps_amp_port_preserves_float32_scopes_and_restores_cuda_api_on_failure():
    events = []
    def legacy(*args, **kwargs):
        raise AssertionError('CUDA-specific context must be translated for Cutie inference')
    @contextmanager
    def autocast(device, dtype, enabled=True, cache_enabled=True):
        events.append((device, enabled))
        yield
    torch = SimpleNamespace(inference_mode=nullcontext, autocast=autocast, float16='float16',
                            cuda=SimpleNamespace(amp=SimpleNamespace(autocast=legacy)))
    tracker = CutieSmallTracker({'tracking': {'cutie_experiment': {'amp': True}}}, object(), 'mps')
    tracker.torch = torch
    with pytest.raises(RuntimeError):
        with tracker._context():
            with torch.cuda.amp.autocast(enabled=False):
                raise RuntimeError('prediction failed')
    assert events == [('mps', True), ('mps', False)]
    assert torch.cuda.amp.autocast is legacy
