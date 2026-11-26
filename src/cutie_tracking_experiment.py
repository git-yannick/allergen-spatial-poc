"""Official Cutie-small inference shared by evaluation and the opt-in live adapter."""
from collections import Counter
from contextlib import contextmanager
import gc
import json
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np

from .tracking_performance import active_time
from .tracking_roi import FixedTrackingROI


def full_mask_channels(components):
    ordered = sorted(components, key=lambda c: c.component_id)
    if len(ordered) != 4 or any(not c.mask.any() for c in ordered):
        raise ValueError('The Cutie benchmark requires all four nonempty reviewed masks')
    if len({c.component_id for c in ordered}) != 4 or len({c.mask.shape for c in ordered}) != 1:
        raise ValueError('Reviewed IDs/geometry are invalid')
    return ordered, np.stack([c.mask for c in ordered]).astype(np.float32)


class CutieSmallTracker:
    backend = 'cutie_small'

    def _mask_channels(self, components):
        # Adapter hook only. Existing four-object benchmarks retain this helper.
        return full_mask_channels(components)

    def __init__(self, config, source, device):
        self.settings = config['tracking']['cutie_experiment']
        self.source = source
        self.model = self.processor = self.torch = None
        self.timings = dict(model_initialization_seconds=0., state_initialization_seconds=0., propagation_seconds=0.)
        self.step_count = 0
        self.peak_live = self.peak_driver = 0
        self.output_devices = Counter()
        self.memory_samples = []
        self.corrections = []
        self.roi = None
        self.input_shape_wh = None

    @contextmanager
    def _context(self):
        torch = self.torch
        # Cutie's explicit float32 sections use the legacy CUDA autocast API.
        # Port that context API only, retaining the same enabled/disabled scopes.
        def portable_autocast(enabled=True, dtype=None, cache_enabled=True):
            return torch.autocast('mps', dtype=dtype or torch.float16,
                                  enabled=enabled, cache_enabled=cache_enabled)
        with torch.inference_mode(), patch.object(torch.cuda.amp, 'autocast', portable_autocast):
            with torch.autocast('mps', dtype=torch.float16, enabled=self.settings['amp']):
                yield

    def _sample(self, index):
        torch = self.torch
        self.peak_live = max(self.peak_live, torch.mps.current_allocated_memory())
        self.peak_driver = max(self.peak_driver, torch.mps.driver_allocated_memory())
        if index not in {0, 30, 80, 119}:
            return
        memory = self.processor.memory
        store = memory.work_mem
        self.memory_samples.append({'range_frame_index': index,
            'object_ids': list(self.processor.object_manager.all_obj_ids),
            'buckets': {str(k): list(v) for k, v in store.buckets.items()},
            'key_shapes': {str(k): list(v.shape) for k, v in store.k.items()},
            'key_devices': {str(k): str(v.device) for k, v in store.k.items()},
            'value_shapes': {str(k): list(v.shape) for k, v in store.v.items()},
            'sensory_shapes': {str(k): list(v.shape) for k, v in memory.sensory.items()},
            'permanent_token_endpoints': {str(k): int(v) for k, v in store.perm_end_pt.items()}})

    def initialize(self, frame, components):
        started = active_time()
        self.roi = FixedTrackingROI.from_config(self.settings.get('roi'),frame.image.shape[:2])
        if self.roi is not None:
            for component in components:
                if np.count_nonzero(self.roi.mask_to_local(component.mask))!=component.area:
                    raise ValueError('Fixed ROI clips a reviewed initialization mask; enlarge the setup ROI')
        sys.path.insert(0, self.settings['dependencies'])
        sys.path.insert(0, self.settings['source'])
        import torch
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf
        from cutie.model.cutie import CUTIE
        from cutie.model.utils import resnet
        from cutie.inference.inference_core import InferenceCore
        from cutie.inference.utils.args_utils import get_dataset_cfg
        if not torch.backends.mps.is_available():
            raise RuntimeError('Cutie benchmark requires MPS; no whole-model CPU substitute')
        self.torch = torch
        with initialize_config_dir(version_base='1.3.2', config_dir=str(Path(self.settings['source'])/'cutie/config')):
            cfg = compose(config_name='eval_config', overrides=['model=small', 'dataset=generic'])
            get_dataset_cfg(cfg)
        cfg.amp = self.settings['amp']
        cfg.weights = self.settings['checkpoint']
        assert cfg.model.pixel_encoder.type == 'resnet18'
        assert cfg.max_internal_size == -1 and cfg.chunk_size == -1 and not cfg.flip_aug
        self.runtime_config = OmegaConf.to_container(cfg, resolve=True)
        # Both encoders request redundant ImageNet initialization. Every tensor
        # is replaced by the complete official checkpoint and checked strictly.
        constructor = resnet.resnet18
        def no_redundant_download(*args, **kwargs):
            kwargs['pretrained'] = False
            return constructor(*args, **kwargs)
        with patch.object(resnet, 'resnet18', no_redundant_download):
            self.model = CUTIE(cfg, single_object=False)
        weights = torch.load(self.settings['checkpoint'], map_location='cpu', weights_only=True)
        self.load_result = str(self.model.load_state_dict(weights, strict=True))
        del weights
        self.model = self.model.eval().to('mps')
        self.processor = InferenceCore(self.model, cfg=cfg)
        torch.mps.synchronize()
        self.timings['model_initialization_seconds'] = active_time()-started
        self.templates, channels = self._mask_channels(components)
        self.id_map = {c.component_id: i+1 for i, c in enumerate(self.templates)}
        self.initial_overlap_pixels = int((channels.sum(axis=0) > 1).sum())
        started = active_time()
        self._forward(frame, channels)
        self.timings['state_initialization_seconds'] = active_time()-started

    def _forward(self, frame, channels=None, *, force_permanent=False):
        torch = self.torch
        if frame.index != self.step_count:
            raise ValueError('Cutie frames must be consecutive; no frame skipping')
        input_image = self.roi.crop_image(frame.image) if self.roi is not None else frame.image
        self.input_shape_wh = list(input_image.shape[1::-1])
        rgb = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).to('mps', dtype=torch.float32)/255
        options = {}
        if channels is not None:
            if self.roi is not None: channels = self.roi.mask_to_local(channels)
            mask = torch.from_numpy(channels).to('mps')
            options = dict(mask=mask, objects=list(self.id_map.values()), idx_mask=False)
            if force_permanent:
                options['force_permanent'] = True
        correction = self.settings.get('correction')
        if correction and frame.index+self.source.frame_offset == correction['frame_index']:
            from .benchmarking.real_video import DiskTrackingFrames
            native = cv2.imread(correction['mask'], cv2.IMREAD_GRAYSCALE)
            if native is None:
                raise ValueError('Missing existing broccoli correction proposal')
            reviewed = self.source.scale_mask(native > 0)
            # The official GUI commits all object channels. A known-ID subset
            # is not a complete state in this pinned InferenceCore API.
            directory = Path(correction['cached_predictions'])
            record = json.loads((directory/'summary.json').read_text())
            cached = DiskTrackingFrames(directory/'tracking_frames', record['context'])[frame.index]
            ordered, complete = full_mask_channels(cached)
            complete[:, reviewed] = 0
            slot = next(i for i, c in enumerate(ordered) if c.component_id == 'component_02')
            complete[slot] = reviewed
            if self.roi is not None: complete = self.roi.mask_to_local(complete)
            before = dict(self.processor.memory.work_mem.perm_end_pt)
            options = dict(mask=torch.from_numpy(complete).to('mps'), objects=list(self.id_map.values()),
                           idx_mask=False, force_permanent=True)
            self.corrections.append({'source_frame': correction['frame_index'], 'component_id': 'component_02',
                'source': correction['mask'], 'permanent_before': before,
                'notice': 'Full-stack official commit: broccoli correction proposal plus cached same-frame Cutie predictions for the other foods; not fresh researcher annotation'})
        with self._context():
            probabilities = self.processor.step(image, **options)
            if probabilities.device.type != 'mps':
                raise RuntimeError('Cutie returned non-MPS inference output')
            indexed = self.processor.output_prob_to_mask(probabilities)
        torch.mps.synchronize()
        self.output_devices[str(probabilities.device)] += 1
        arrays = probabilities.float().cpu().numpy()
        labels = indexed.cpu().numpy()
        if not np.isfinite(arrays).all():
            raise RuntimeError('Cutie returned nonfinite probabilities')
        if self.corrections and self.corrections[-1]['source_frame'] == frame.index+self.source.frame_offset:
            self.corrections[-1]['permanent_after'] = dict(self.processor.memory.work_mem.perm_end_pt)
        if set(self.processor.object_manager.all_obj_ids) != set(self.id_map.values()):
            raise RuntimeError('Cutie object manager changed the semantic-ID set')
        components = []
        for template in self.templates:
            identifier = self.id_map[template.component_id]
            c = template.copy(); local_mask = labels == identifier
            c.mask = self.roi.mask_to_full(local_mask) if self.roi is not None else local_mask
            temporary_id = self.processor.object_manager.find_tmp_by_id(identifier)
            c.confidence = float(arrays[temporary_id][local_mask].mean()) if c.area else 0.
            c.uncertain = c.confidence < .5
            c.tracking_status = 'LOST' if not c.area else 'UNCERTAIN' if c.uncertain else 'TRACKING'
            c.reason = 'Low Cutie foreground probability; not measured accuracy' if c.uncertain else ''
            c.provenance = 'official_cutie_small_full_mask_video'
            components.append(c)
        self.step_count += 1
        self._sample(frame.index)
        return components

    def update(self, frame):
        started = active_time(); result = self._forward(frame)
        self.timings['propagation_seconds'] += active_time()-started
        return result

    def metadata(self):
        parameters = Counter(str(p.device) for p in self.model.parameters())
        buffers = Counter(str(b.device) for b in self.model.buffers())
        return {'backend': 'cutie_small_corrected_diagnostic' if self.settings.get('correction') else self.backend,
            'model': 'Cutie-small-mega', 'framework': 'PyTorch',
            'torch_version': self.torch.__version__, 'device': 'mps',
            'precision': 'MPS float16 autocast with original explicit float32 scopes' if self.settings['amp'] else 'float32',
            'cpu_fallback_count': 0, 'fallback_reason': None,
            'fallback_verification': 'PYTORCH_ENABLE_MPS_FALLBACK=0; all prediction outputs and learned parameters on MPS',
            'source_commit': self.settings['source_commit'], 'checkpoint': self.settings['checkpoint'],
            'checkpoint_sha256': self.settings['checkpoint_sha256'], 'strict_load': self.load_result,
            'parameter_count': sum(p.numel() for p in self.model.parameters()),
            'parameter_devices': dict(parameters), 'buffer_devices': dict(buffers),
            'prediction_output_devices': dict(self.output_devices), 'sequence_steps': self.step_count,
            'object_id_map': self.id_map, 'tracker_instances': 1, 'initial_mask_api': 'Four full mask channels, idx_mask=False',
            'initial_overlap_pixels': self.initial_overlap_pixels,
            'input_shape_wh': self.input_shape_wh,
            'internal_shape_wh': [((size+15)//16)*16 for size in self.input_shape_wh],
            'padding': list(self.processor.pad),
            'roi': self.roi.metadata() if self.roi is not None else {'enabled': False},
            'runtime_config': self.runtime_config, 'memory_samples': self.memory_samples,
            'permanent_memory_support': 'First mask permanent by default; step(..., force_permanent=True) pins a correction',
            'corrections': self.corrections, 'timings': self.timings,
            'memory': {'peak_accelerator_allocated_bytes': self.peak_live,
                'peak_accelerator_reserved_or_driver_bytes': self.peak_driver,
                'scope': 'MPS completed-frame samples; RSS is recorded separately by the shared harness'}}

    def close(self):
        self.processor = self.model = None
        gc.collect()
        if self.torch is not None:
            self.torch.mps.empty_cache()
