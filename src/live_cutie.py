"""Live input adapter for the frozen, already validated CUTIE candidate.

Camera IDs are independent of consecutive model step ordinals. All inference,
ROI restoration, precision scopes and memory updates remain in the existing adapter.
"""
import os
from pathlib import Path
import subprocess

import numpy as np
import yaml

from .benchmarking.common import file_hash
from .cutie_tracking_experiment import CutieSmallTracker, full_mask_channels
from .models import Frame

SOURCE_COMMIT = 'ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a'
CHECKPOINT_SHA256 = 'f8b52a9c68e7d84f26d52eb771613ad36f7c6ac46a193e093e12ca39f27dd48f'


def live_channels(components, *, allow_empty=False):
    if len(components) == 4 and not allow_empty:
        return full_mask_channels(components)
    ordered = sorted(components, key=lambda c: c.component_id)
    if not ordered or not any(c.mask.any() for c in ordered) or any((not allow_empty and not c.mask.any()) or c.mask.dtype != bool for c in ordered):
        raise ValueError('Every semantic component needs a nonempty reviewed boolean mask')
    if len({c.component_id for c in ordered}) != len(ordered) or len({c.mask.shape for c in ordered}) != 1:
        raise ValueError('Reviewed IDs/geometry are invalid')
    return ordered, np.stack([c.mask for c in ordered]).astype(np.float32)


def load_live_config(path):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict): raise ValueError('Live camera config must be a mapping')
    config['config_path'] = str(path)
    cutie = config['cutie']
    for key in ('source', 'dependencies', 'checkpoint'):
        cutie[key] = str((path.parent/cutie[key]).resolve())
    if cutie.get('source_commit') != SOURCE_COMMIT or cutie.get('checkpoint_sha256') != CHECKPOINT_SHA256:
        raise ValueError('Live mode requires the frozen validated Cutie source and checkpoint')
    if config.get('max_internal_size', 288) != 288:
        raise ValueError('The validated live candidate uses max_internal_size=288')
    if isinstance(config.get('stale_seconds', 1.), bool) or not isinstance(config.get('stale_seconds', 1.), (float, int)) or not np.isfinite(config.get('stale_seconds', 1.)) or config.get('stale_seconds', 1.) <= 0:
        raise ValueError('stale_seconds must be positive')
    if type(config.get('record_camera', False)) is not bool:
        raise ValueError('record_camera must be true or false')
    config.setdefault('camera', {})
    if config['camera'].get('source', 'webcam') != 'webcam':
        raise ValueError('camera.source must be webcam')
    config['camera'].setdefault('max_dimension', 640)
    return config


class LiveCutieTracker(CutieSmallTracker):
    def __init__(self, live_config, roi):
        from types import SimpleNamespace
        self.live_config = live_config
        settings = {**live_config['cutie'], 'amp': True, 'roi': roi}
        super().__init__({'tracking': {'cutie_experiment': settings}}, SimpleNamespace(frame_offset=0), 'mps')

    def _mask_channels(self, components):
        return live_channels(components)

    def initialize(self, frame, components):
        if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0':
            raise RuntimeError('Launch with PYTORCH_ENABLE_MPS_FALLBACK=0; live mode never enables CPU fallback')
        actual = subprocess.check_output(['git', '-C', self.settings['source'], 'rev-parse', 'HEAD'], text=True).strip()
        if actual != SOURCE_COMMIT or file_hash(self.settings['checkpoint']) != CHECKPOINT_SHA256:
            raise ValueError('Cutie source/checkpoint differs from the frozen validated candidate')
        # Do not run modified upstream code under the pinned commit identity.
        if subprocess.check_output(['git', '-C', self.settings['source'], 'diff', '--name-only', 'HEAD'], text=True).strip():
            raise ValueError('Frozen Cutie upstream source has local modifications')
        return super().initialize(Frame(frame.image, 0, frame.timestamp), components)

    def _forward(self, frame, channels=None, *, force_permanent=False):
        if not hasattr(self, '_live_configured'):
            # Exactly the accepted sweep adapter's setting, before step zero.
            self.processor.max_internal_size = 288
            self.processor.cfg.max_internal_size = 288
            self.runtime_config['max_internal_size'] = 288
            self._live_configured = True
        ordinal = Frame(frame.image, self.step_count, frame.timestamp)
        return super()._forward(ordinal, channels, force_permanent=force_permanent)

    def correct(self, frame, components):
        ordered, channels = live_channels(components, allow_empty=True)
        if [(c.component_id, c.label) for c in ordered] != [(c.component_id, c.label) for c in self.templates]:
            raise ValueError('Permanent correction must preserve the reviewed semantic ID set')
        if self.roi is not None and any(np.count_nonzero(self.roi.mask_to_local(c.mask)) != c.area for c in ordered):
            raise ValueError('Correction leaves the fixed ROI; enlarge the workspace in a new trial')
        before = dict(self.processor.memory.work_mem.perm_end_pt)
        result = self._forward(frame, channels, force_permanent=True)
        self.corrections.append(dict(source_frame=frame.index, permanent_before=before,
                                     permanent_after=dict(self.processor.memory.work_mem.perm_end_pt),
                                     source='researcher-reviewed live full-mask correction'))
        return result

    def metadata(self):
        data = super().metadata()
        # last_mask is the upstream padded internal tensor, without another ML call.
        data['internal_shape_wh'] = list(self.processor.last_mask.shape[-2:][::-1])
        data['max_internal_size'] = 288
        data['initial_mask_api'] = f'{len(self.templates)} full mask channels, idx_mask=False'
        data['final_object_ids'] = list(self.processor.object_manager.all_obj_ids)
        data['final_permanent_token_endpoints'] = dict(self.processor.memory.work_mem.perm_end_pt)
        data['frame_policy'] = 'Consecutive InferenceCore step ordinals; source camera IDs and capture times are separate'
        return data
