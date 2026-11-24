"""Bounded, native Core ML evaluation adapter; never selected by the study app."""
from collections import Counter
from pathlib import Path
import resource
import sys

import cv2
import numpy as np
from PIL import Image

from .apple_tracking_backends import mask_prompts
from .benchmarking.common import write_json
from .tracking_performance import active_time


class EdgeTAMCoreML:
    backend = 'edgetam_coreml'

    def __init__(self, config, source, device):
        self.settings = config['tracking']['experimental']
        self.source = source
        self.models = {}
        self.calls = Counter()
        self.timings = dict(model_initialization_seconds=0., state_initialization_seconds=0., propagation_seconds=0.)
        self.load_details = {}

    def _predict(self, name, inputs):
        result = self.models[name].predict(inputs)
        self.calls[name] += 1
        for key, value in result.items():
            if not np.isfinite(value).all():
                raise RuntimeError(f'Core ML {name} returned nonfinite {key}')
        return result

    def _encode(self, frame):
        rgb = Image.fromarray(cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB))
        return self._predict('ImageEncoder', {'image': rgb.resize((1024, 1024), Image.Resampling.BILINEAR)})

    @staticmethod
    def _mask(output, shape):
        # The package author's documented low-resolution logit threshold.
        small = np.asarray(output['low_res_mask']).reshape(256, 256) > 0
        return cv2.resize(small.astype('uint8'), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)

    def initialize(self, frame, components):
        started = active_time()
        import coremltools as ct
        self.ct_version = ct.__version__
        for name in ('ImageEncoder', 'Initializer', 'MemoryEncoder', 'Propagator'):
            before = active_time()
            model = ct.models.MLModel(str(Path(self.settings['model_directory']) / f'EdgeTAMVideo{name}.mlpackage'),
                                      compute_units=ct.ComputeUnit.CPU_AND_GPU)
            if model.__proxy__ is None:
                raise RuntimeError(f'Core ML failed to load {name}: {model._framework_error}')
            self.models[name] = model
            self.load_details[name] = {'seconds': active_time()-before,
                'native_proxy': type(model.__proxy__).__name__, 'compiled_model': model.get_compiled_model_path()}
        self.timings['model_initialization_seconds'] = active_time()-started
        started = active_time()
        self.templates = {c.component_id: c.copy() for c in components}
        self.states = {}
        encoded = self._encode(frame)
        prompts = mask_prompts(components)
        self.initialization_review = []
        for prompt in prompts:
            identifier = prompt['component_id']
            x, y = prompt['point']
            inputs = {k: encoded[k] for k in ('initial_vision_features', 'high_res_feature_0', 'high_res_feature_1')}
            inputs.update(point_coords=np.array([[[x*1024/frame.image.shape[1], y*1024/frame.image.shape[0]]]], np.float16),
                          point_labels=np.array([[1]], np.int32))
            initial = self._predict('Initializer', inputs)
            memory = self._predict('MemoryEncoder', {'raw_vision_features': encoded['raw_vision_features'],
                'high_res_mask': initial['high_res_mask'], 'object_score': initial['object_score']})
            self.temporal_positions = memory['temporal_positions']
            entry = {**memory, 'object_pointer': initial['object_pointer']}
            self.states[identifier] = {'conditioning': entry, 'recent': {}}
            predicted = self._mask(initial, frame.image.shape[:2])
            reviewed = self.templates[identifier].mask
            self.initialization_review.append({**prompt, 'method': 'single positive interior point from unchanged reviewed mask',
                'reviewed_mask_pixels': int(reviewed.sum()), 'initializer_mask_pixels': int(predicted.sum()),
                'initializer_vs_seed_iou': float((predicted & reviewed).sum()/max((predicted | reviewed).sum(), 1))})
        self.timings['state_initialization_seconds'] = active_time()-started

    def _bank(self, state, frame_index):
        spatial = np.zeros((1, 7, 512, 64), np.float16)
        positions = np.zeros_like(spatial)
        pointers = np.zeros((1, 16, 256), np.float16)
        bias = np.full((1, 1, 1, 3648), -10000, np.float16)
        rotary = np.zeros((1, 1792), np.float16)
        # Conditioning followed by the six age-indexed slots. Global tokens do
        # not receive RoPE; the graph applies rotary_weight to 256 local tokens.
        entries = [(state['conditioning'], 6)]
        entries.extend((state['recent'].get(frame_index-age), age-1) for age in range(6, 0, -1))
        for slot, (entry, temporal_index) in enumerate(entries):
            if entry is None:
                continue
            spatial[:, slot] = entry['memory_features']
            positions[:, slot] = entry['memory_positions'] + self.temporal_positions[temporal_index]
            bias[..., slot*512:(slot+1)*512] = 0
            rotary[:, slot*256:(slot+1)*256] = 1
        pointer_entries = [state['conditioning']]
        pointer_entries.extend(state['recent'][i] for i in sorted(state['recent'], reverse=True)[:15])
        for slot, entry in enumerate(pointer_entries):
            pointers[:, slot] = entry['object_pointer']
            bias[..., 3584+slot*4:3584+(slot+1)*4] = 0
        return dict(spatial_bank=spatial, spatial_positions=positions, pointer_bank=pointers,
                    attention_bias=bias, rotary_weight=rotary)

    def update(self, frame):
        started = active_time()
        encoded = self._encode(frame)
        components = []
        for identifier, state in self.states.items():
            inputs = {k: encoded[k] for k in ('raw_vision_features', 'high_res_feature_0', 'high_res_feature_1')}
            inputs.update(self._bank(state, frame.index))
            output = self._predict('Propagator', inputs)
            state['recent'][frame.index] = {k: output[k] for k in ('memory_features', 'memory_positions', 'object_pointer')}
            for old in list(state['recent']):
                if old < frame.index-14:
                    del state['recent'][old]
            component = self.templates[identifier].copy()
            component.mask = self._mask(output, frame.image.shape[:2])
            component.confidence = float(output['best_iou'].reshape(-1)[0])
            component.uncertain = component.confidence < .5 or float(output['object_score'].reshape(-1)[0]) <= 0
            component.tracking_status = 'LOST' if not component.area else 'UNCERTAIN' if component.uncertain else 'TRACKING'
            component.reason = 'Core ML predicted IoU/object score warning; not measured accuracy' if component.uncertain else ''
            component.provenance = 'native_edgetam_coreml_video'
            components.append(component)
        self.timings['propagation_seconds'] += active_time()-started
        return components

    def metadata(self):
        return {'backend': self.backend, 'framework': 'Apple Core ML / coremltools', 'coremltools': self.ct_version,
            'model': 'AhmadYarAI/EdgeTAM-CoreML-Video', 'revision': self.settings['revision'],
            'device': 'Core ML CPU_AND_GPU', 'compute_units': 'CPU_AND_GPU', 'neural_engine_allowed': False,
            'physical_execution': 'Per-operation CPU/GPU scheduling is not exposed by MLModel.predict; not claimed',
            'precision': 'Published float16 ML Program tensors', 'encoder_image_size': 1024,
            'native_runtime': self.load_details, 'native_prediction_calls': dict(self.calls),
            'other_ml_runtimes_imported': [name for name in ('torch', 'onnxruntime', 'mlx') if name in sys.modules],
            'object_id_mapping': {k: c.label for k, c in self.templates.items()},
            'initialization': self.initialization_review, 'timings': self.timings,
            'fallback_reason': None, 'whole_backend_fallback': False,
            'memory': {'peak_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                       'notice': 'Process RSS excludes some Core ML service/GPU allocations'},
            'orchestration': 'One shared encoder; four independent conditioning + six recent spatial banks and sixteen pointer slots; no correction or recovery'}

    def close(self):
        if self.models and self.settings.get('runtime_audit'):
            write_json(self.settings['runtime_audit'], {'load_details': self.load_details, 'prediction_calls': dict(self.calls),
                'timings': self.timings, 'other_ml_runtimes_imported': [n for n in ('torch', 'onnxruntime', 'mlx') if n in sys.modules]})
        self.models.clear()
