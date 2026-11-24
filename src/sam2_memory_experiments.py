"""Opt-in temporal-memory experiments around the installed official predictor.

The production SAM2 adapter and upstream sources are unchanged. Load the full
checkpoint first, then retain trained temporal-position rows for the reduced
bank (recent ranks followed by the original conditioning-frame row).
"""
from contextlib import contextmanager
from functools import wraps
from unittest.mock import patch

from .sam2_tracking import SAM2VideoTracker, _ATTENTION_LOCK
from .tracking_performance import active_time

FIELDS = ('num_maskmem', 'memory_temporal_stride_for_eval', 'max_cond_frames_in_attn',
          'use_obj_ptrs_in_encoder', 'max_obj_ptrs_in_encoder', 'add_tpos_enc_to_obj_ptrs',
          'proj_tpos_enc_in_obj_ptrs', 'use_signed_tpos_enc_to_obj_ptrs',
          'only_obj_ptrs_in_the_past_for_eval', 'add_all_frames_to_correct_as_cond',
          'clear_non_cond_mem_around_input', 'non_overlap_masks_for_mem_enc')
OVERRIDES = {'baseline': {},
             'a': {'num_maskmem': 4, 'memory_temporal_stride_for_eval': 1, 'max_cond_frames_in_attn': 1},
             'b': {'num_maskmem': 3, 'memory_temporal_stride_for_eval': 2, 'max_cond_frames_in_attn': 1},
             'c': {'num_maskmem': 2, 'memory_temporal_stride_for_eval': 2, 'max_cond_frames_in_attn': 1},
             'pointers4': {'max_obj_ptrs_in_encoder': 4}}


def validate_memory(values):
    allowed = {'num_maskmem', 'memory_temporal_stride_for_eval', 'max_cond_frames_in_attn', 'max_obj_ptrs_in_encoder'}
    if not isinstance(values, dict) or set(values)-allowed:
        raise ValueError('Unsupported experimental memory setting')
    for name, value in values.items():
        if type(value) is not int:
            raise ValueError(f'{name} must be an integer')
        if name == 'num_maskmem' and not 2 <= value <= 7:
            raise ValueError('num_maskmem must be between 2 and 7')
        if name == 'memory_temporal_stride_for_eval' and not 1 <= value <= 3:
            raise ValueError('memory stride must be between 1 and 3')
        if name == 'max_cond_frames_in_attn' and value not in {-1, 1, 2}:
            raise ValueError('max_cond_frames_in_attn must be -1, 1, or 2')
        if name == 'max_obj_ptrs_in_encoder' and not 2 <= value <= 16:
            raise ValueError('pointer count must be between 2 and 16')


def temporal_rows(original_count, reduced_count):
    if not 2 <= reduced_count <= original_count:
        raise ValueError('Only a smaller nonzero memory bank is supported')
    return list(range(reduced_count-1)) + [original_count-1]


def select_single_conditioning(frame_index, outputs, maximum, original):
    if maximum != 1 or len(outputs) <= 1:
        return original(frame_index, outputs, maximum)
    # Upstream asserts max>=2 when there is more than one conditioning frame.
    # A cap of one means the closest frame; prefer the newer frame on a tie.
    chosen = min(outputs, key=lambda i: (abs(frame_index-i), -i))
    return {chosen: outputs[chosen]}, {i: value for i, value in outputs.items() if i != chosen}


class MemoryExperimentTracker(SAM2VideoTracker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.experiment = self.config['tracking'].get('memory_experiment', {
            'memory': self.config['tracking']['sam2'].get('memory_overrides', {}),
            'objects': len(self.config['food_labels']), 'profile_memory': False})
        self.attention_samples = []
        self.state_samples = []
        self.attention_seconds = 0.
        self.attention_timed_calls = 0

    def _move_to_cpu(self, exc):
        raise RuntimeError('Memory experiment requires MPS; CPU fallback is not timed') from exc

    def _build(self, device_override=None):
        super()._build(device_override)
        if self.device != 'mps':
            raise RuntimeError('Memory experiment requires actual MPS')
        started = active_time()
        predictor = self.predictor
        values = self.experiment.get('memory', {})
        validate_memory(values)
        self.original_memory = {k: getattr(predictor, k) for k in FIELDS}
        self.position_rows = list(range(predictor.num_maskmem))
        if 'num_maskmem' in values and values['num_maskmem'] != predictor.num_maskmem:
            self.position_rows = temporal_rows(predictor.num_maskmem, values['num_maskmem'])
            trained = predictor.maskmem_tpos_enc.detach()[self.position_rows].clone()
            predictor.maskmem_tpos_enc = self.torch.nn.Parameter(trained, requires_grad=False)
        for name, value in values.items():
            setattr(predictor, name, value)
        self.effective_memory = {k: getattr(predictor, k) for k in FIELDS}
        self._synchronize()
        self.timings['model_initialization_seconds'] += active_time()-started
        original = predictor.memory_attention.forward
        @wraps(original)
        def attention(*args, **kwargs):
            frame = self.index+1
            if frame in {1, 8, 16, 30, self.source.frame_count-1}:
                pointers = int(kwargs['num_obj_ptr_tokens'])
                total = int(kwargs['memory'].shape[0])
                self.attention_samples.append({'range_frame_index': frame, 'memory_tokens': total,
                    'pointer_tokens': pointers, 'spatial_memory_frames': (total-pointers)//1600})
            if not self.experiment.get('profile_memory') or frame < 16:
                return original(*args, **kwargs)
            self.torch.mps.synchronize()
            before = active_time()
            result = original(*args, **kwargs)
            self.torch.mps.synchronize()
            self.attention_seconds += active_time()-before
            self.attention_timed_calls += 1
            return result
        predictor.memory_attention.forward = attention

    @contextmanager
    def _context(self):
        if self.experiment.get('memory', {}).get('max_cond_frames_in_attn') != 1:
            with super()._context():
                yield
            return
        from sam2.modeling import sam2_base
        original = sam2_base.select_closest_cond_frames
        def select(frame, outputs, maximum):
            return select_single_conditioning(frame, outputs, maximum, original)
        with _ATTENTION_LOCK, super()._context(), patch.object(sam2_base, 'select_closest_cond_frames', select):
            yield

    def update(self, frame):
        result = super().update(frame)
        if frame.index in {0, 16, self.source.frame_count-1}:
            self.state_samples.append({'range_frame_index': frame.index,
                'objects': {str(i): {'conditioning_stored': list(out['cond_frame_outputs']),
                    'non_conditioning_stored_count': len(out['non_cond_frame_outputs'])}
                    for i, out in self.state['output_dict_per_obj'].items()}})
        return result

    def metadata(self):
        return {**super().metadata(), 'memory_experiment': {
            'requested': self.experiment, 'original': self.original_memory, 'effective': self.effective_memory,
            'trained_temporal_rows_retained': self.position_rows,
            'temporal_parameter_shape': list(self.predictor.maskmem_tpos_enc.shape),
            'attention_samples': self.attention_samples, 'state_samples': self.state_samples,
            'attention_profile': {'active_seconds': self.attention_seconds, 'calls': self.attention_timed_calls,
                'notice': 'Only opt-in diagnostic runs synchronize this module; normal grid runs do not'},
            'conditioning_cap_one_policy': 'Closest conditioning frame; newer on a tie. Stored corrections/history are retained.',
            'objectwise_propagation': 'Unchanged official per-object batch_size=1 loop; shared image encoder cache'}}
