import pytest
from copy import deepcopy

from src.sam2_memory_experiments import OVERRIDES, temporal_rows, validate_memory, select_single_conditioning


def test_reduced_banks_keep_conditioning_encoding_and_recent_rank_encodings():
    assert temporal_rows(7, 4) == [0, 1, 2, 6]
    assert temporal_rows(7, 3) == [0, 1, 6]
    assert temporal_rows(7, 2) == [0, 6]
    assert temporal_rows(7, 7) == list(range(7))
    with pytest.raises(ValueError):
        temporal_rows(7, 8)


def test_one_conditioning_cap_accepts_corrections_and_preserves_unselected_history():
    def upstream(frame, outputs, maximum):
        if len(outputs) > maximum:
            assert maximum >= 2
        return outputs, {}
    outputs = {0: object(), 20: object()}
    chosen, history = select_single_conditioning(21, outputs, 1, upstream)
    assert chosen == {20: outputs[20]} and history == {0: outputs[0]}
    assert set(outputs) == {0, 20}
    chosen, history = select_single_conditioning(10, outputs, 1, upstream)
    assert list(chosen) == [20]  # deterministic newer-frame tie break
    assert select_single_conditioning(21, outputs, 2, upstream) == (outputs, {})


def test_experiment_grid_is_small_and_invalid_override_never_silently_applies():
    for memory in OVERRIDES.values():
        validate_memory(memory)
    for memory in [{'num_maskmem': 0}, {'num_maskmem': True}, {'memory_temporal_stride_for_eval': 0},
                   {'max_obj_ptrs_in_encoder': 1}, {'unknown': 1}]:
        with pytest.raises(ValueError):
            validate_memory(memory)


def test_opt_in_config_leaves_default_dictionary_and_factory_unchanged(tmp_path):
    from src.config import DEFAULTS, load_config, merge
    from src.tracking_backends import ConfiguredTracker
    from src.sam2_tracking import SAM2VideoTracker
    from src.sam2_memory_experiments import MemoryExperimentTracker
    original = deepcopy(DEFAULTS)
    assert merge(DEFAULTS, {}) == original
    assert 'memory_overrides' not in DEFAULTS['tracking']['sam2']
    path = tmp_path/'candidate.yaml'
    path.write_text('tracking:\n  backend: sam2_video\n  sam2:\n    memory_overrides:\n      num_maskmem: 2\n      memory_temporal_stride_for_eval: 2\n      max_cond_frames_in_attn: 1\n      max_obj_ptrs_in_encoder: 4\n')
    candidate = load_config(path)
    baseline = deepcopy(DEFAULTS); baseline['tracking']['backend'] = 'sam2_video'
    assert type(ConfiguredTracker(baseline, object()).tracker) is SAM2VideoTracker
    assert type(ConfiguredTracker(candidate, object()).tracker) is MemoryExperimentTracker
    assert DEFAULTS == original
    with pytest.raises(ValueError):
        merge(DEFAULTS, {'memory_overrides': {'num_maskmem': 2}})
