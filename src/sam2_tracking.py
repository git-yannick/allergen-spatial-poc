"""Thin adapter to Meta's official SAM 2 video predictor; no custom mask propagation."""
from collections import OrderedDict
from contextlib import nullcontext
import logging
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import cv2
import numpy as np

from .models import FoodComponent
from .video_source import FileVideoSource

LOG = logging.getLogger(__name__)
OFFICIAL_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
MODEL_FILES = {"tiny": ("sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"),
               "small": ("sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
               "base_plus": ("sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
               "large": ("sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt")}
_INIT_LOCK = Lock()


def resolve_checkpoint(config):
    settings = config["tracking"]["sam2"]
    filename = MODEL_FILES[settings["size"]][1]
    if settings["checkpoint"]:
        path = Path(settings["checkpoint"])
        if not path.is_file():
            raise ValueError(f"Missing SAM 2 checkpoint: {path}")
        return path.resolve()
    from huggingface_hub import hf_hub_download
    name = "base-plus" if settings["size"] == "base_plus" else settings["size"]
    try:
        path = hf_hub_download(f"facebook/sam2.1-hiera-{name}", filename,
                              revision=config["model"]["segmenter_revision"] if name == "tiny" else None,
                              cache_dir=config["model"]["cache_dir"], local_files_only=True)
    except Exception as exc:
        raise ValueError(f"Official {filename} is not cached. Supply tracking.sam2.checkpoint; only Tiny is needed. See requirements-sam2.txt/README for setup.") from exc
    return Path(path)


class CPUVideoFrames:
    """Bounded RGB I/O with the official PIL resize/normalization, not tracking logic.

    The official eager float32 loader needs >10 GB for 863 1024px frames. This
    2-frame CPU cache keeps the same predictor input on this 16 GB Mac.
    """
    def __init__(self, path, image_size, torch):
        self.source = FileVideoSource(path, validate_first_frame=False)
        self.image_size, self.torch = image_size, torch
        self.cache = OrderedDict()

    def __len__(self):
        return self.source.frame_count

    def __getitem__(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        from PIL import Image
        image = self.source.read(index).image
        rgb = np.asarray(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).resize((self.image_size, self.image_size))).copy()
        tensor = self.torch.from_numpy(rgb).permute(2, 0, 1).float()/255
        tensor = (tensor-self.torch.tensor([.485, .456, .406])[:, None, None])/self.torch.tensor([.229, .224, .225])[:, None, None]
        self.cache[index] = tensor
        while len(self.cache) > 2:
            self.cache.popitem(last=False)
        return tensor

    def close(self):
        self.cache.clear()
        self.source.close()


def initialize_official_state(predictor, loader, settings):
    # Substitute only I/O during official init_state; all memory, prompts and
    # propagation remain in SAM2VideoPredictor. The pinned API uses a list-like
    # images object, so no eager full-video tensor is necessary.
    first = loader.source.read(0).image
    load = lambda **kwargs: (loader, first.shape[0], first.shape[1])
    with _INIT_LOCK, patch("sam2.sam2_video_predictor.load_video_frames", load):
        return predictor.init_state(str(loader.source.path), offload_video_to_cpu=True,
                                    offload_state_to_cpu=settings["offload_state_to_cpu"])


def as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().float().numpy()
    return np.asarray(value)


class TrackingDiagnostics:
    def __init__(self, settings, components):
        self.settings = settings
        self.initial_areas = {c.component_id: c.area for c in components}
        self.previous = {c.component_id: c.copy() for c in components}
        self.clean = {c.component_id: settings["recovery_frames"] for c in components}

    def evaluate(self, components):
        s, records = self.settings, []
        for c in components:
            old = self.previous.get(c.component_id)
            reasons = []
            if not c.area:
                status, reasons = "LOST", ["Empty SAM 2 output"]
            else:
                if c.area < s["min_area"]: reasons.append("Very small mask")
                if c.confidence < s["min_confidence"]: reasons.append("Weak foreground logits")
                if c.area/c.mask.size > s["max_frame_fraction"]: reasons.append("Large background-coverage risk")
                if c.area/max(self.initial_areas[c.component_id], 1) > s["max_initial_area_ratio"]: reasons.append("Area greatly exceeds initialization")
                if old and old.area:
                    ratio = c.area/old.area
                    if ratio > s["max_area_ratio"] or ratio < 1/s["max_area_ratio"]: reasons.append("Abrupt area change")
                    jump = np.linalg.norm(np.array(c.centroid)-old.centroid)/np.hypot(*c.mask.shape)
                    if jump > s["max_centroid_jump"]: reasons.append("Abrupt centroid jump")
                for other in components:
                    if other.component_id != c.component_id and other.area:
                        if np.count_nonzero(c.mask & other.mask)/min(c.area, other.area) > s["max_overlap"]:
                            reasons.append(f"Strong overlap with {other.component_id}")
                status = "UNCERTAIN" if reasons else "TRACKING"
            if reasons:
                self.clean[c.component_id] = 0
            else:
                self.clean[c.component_id] += 1
                if old and old.tracking_status in {"LOST", "UNCERTAIN"} and self.clean[c.component_id] < s["recovery_frames"]:
                    status = "UNCERTAIN"
                    reasons.append(f"Recovering {self.clean[c.component_id]}/{s['recovery_frames']} plausible frames")
            c.tracking_status, c.uncertain, c.reason = status, status != "TRACKING", "; ".join(reasons)
            records.append({"component_id": c.component_id, "label": c.label, "status": status,
                            "mask_pixels": c.area, "confidence": c.confidence, "reason": c.reason})
        self.previous = {c.component_id: c.copy() for c in components}
        return records


class SAM2VideoTracker:
    backend = "sam2_video"

    def __init__(self, config, source, device="auto", predictor_factory=None, state_initializer=None):
        self.config, self.source, self.requested_device = config, source, device
        self.factory, self.state_initializer = predictor_factory, state_initializer
        self.predictor = self.state = self.loader = self.generator = None
        self.torch = None
        self.device = "test" if predictor_factory else None
        self.fallback_reason = None
        self.checkpoint = None
        self.components, self.id_map = [], {}
        self.index = -1
        self.corrections = []

    def _context(self):
        return self.torch.inference_mode() if self.torch else nullcontext()

    def _build(self):
        if self.factory:
            self.predictor = self.factory()
            return
        import torch
        from .segmentation import choose_device
        try:
            from sam2.build_sam import build_sam2_video_predictor
        except ImportError as exc:
            raise ValueError("Install the official SAM 2 video backend with requirements-sam2.txt") from exc
        self.torch = torch
        self.device = choose_device(torch, self.requested_device)
        self.checkpoint = resolve_checkpoint(self.config)
        settings = self.config["tracking"]["sam2"]
        model_config = settings["model_config"] or "configs/sam2.1/"+MODEL_FILES[settings["size"]][0]
        LOG.info("Tracking backend sam2_video; checkpoint %s; selected device %s (float32)", self.checkpoint, self.device)
        self.predictor = build_sam2_video_predictor(model_config, str(self.checkpoint), device=self.device,
            hydra_overrides_extra=["++model.fill_hole_area=0", "++model.add_all_frames_to_correct_as_cond=true",
                                   "++model.clear_non_cond_mem_around_input=false"])
        # This optional postprocess requires a CUDA extension; propagation and
        # the official dynamic-mask stability settings remain enabled.
        self.predictor.fill_hole_area = 0

    def _move_to_cpu(self, exc):
        if self.device in {"cpu", "test"}:
            raise exc
        self.fallback_reason = f"{type(exc).__name__}: {exc}"
        LOG.warning("SAM 2 %s operation failed; switching predictor/state to CPU: %s", self.device, exc)
        self.predictor.to("cpu")
        def move(value):
            if isinstance(value, self.torch.Tensor): return value.to("cpu")
            if isinstance(value, dict): return {k: move(v) for k, v in value.items()}
            if isinstance(value, list): return [move(v) for v in value]
            if isinstance(value, tuple): return tuple(move(v) for v in value)
            return value
        if self.state is not None:
            self.state = move(self.state)
            self.state["device"] = self.torch.device("cpu")
            self.state["storage_device"] = self.torch.device("cpu")
        self.device = "cpu"
        if self.torch.backends.mps.is_available(): self.torch.mps.empty_cache()

    def initialize(self, frame, components):
        if not components or any(not c.mask.any() for c in components):
            raise ValueError("Accept at least one nonempty initialization mask")
        if len({c.component_id for c in components}) != len(components):
            raise ValueError("Accepted component IDs must be unique")
        if self.predictor is None: self._build()
        if self.loader is not None: self.loader.close()
        if self.torch:
            self.loader = CPUVideoFrames(self.source.path, self.predictor.image_size, self.torch)
        def setup():
            self.state = (self.state_initializer(self.predictor) if self.state_initializer else
                          initialize_official_state(self.predictor, self.loader, self.config["tracking"]["sam2"]))
            self.id_map = {c.component_id: i+1 for i, c in enumerate(components)}
            for c in components:
                self.predictor.add_new_mask(self.state, frame_idx=frame.index, obj_id=self.id_map[c.component_id], mask=c.mask)
        with self._context():
            try: setup()
            except (RuntimeError, NotImplementedError) as exc:
                self._move_to_cpu(exc); setup()
        self.templates = [c.copy() for c in components]
        self.components = [c.copy() for c in components]
        self.diagnostics = TrackingDiagnostics(self.config["tracking"]["diagnostics"], components)
        self.index = frame.index-1
        self._restart(frame.index)

    def _restart(self, index):
        if self.generator is not None: self.generator.close()
        self.generator = self.predictor.propagate_in_video(self.state, start_frame_idx=index, reverse=False)

    def convert(self, object_ids, logits):
        arrays = as_numpy(logits)
        if arrays.ndim == 4 and arrays.shape[1] == 1: arrays = arrays[:, 0]
        if arrays.ndim != 3 or len(arrays) != len(object_ids):
            raise ValueError("Unexpected SAM 2 output shape/object-ID count")
        by_id = {int(key): arrays[i] for i, key in enumerate(object_ids)}
        if set(by_id)-set(self.id_map.values()): raise ValueError("SAM 2 returned an unknown object ID")
        result = []
        for template in self.templates:
            output = by_id.get(self.id_map[template.component_id])
            if output is None: output = np.full(template.mask.shape, -32., np.float32)
            if output.shape != template.mask.shape or not np.isfinite(output).all():
                raise ValueError("SAM 2 output has invalid mask geometry/logits")
            mask = output > 0
            confidence = float((1/(1+np.exp(-np.clip(output[mask], -30, 30)))).mean()) if mask.any() else 0.
            result.append(FoodComponent(template.component_id, template.label, mask, confidence,
                                        provenance="official_sam2_video"))
        return result

    def update(self, frame):
        target = frame.index
        if target <= self.index:
            if target == self.index: return [c.copy() for c in self.components]
            raise ValueError("Use cached timeline snapshots for backward seeks")
        while self.index < target:
            expected = self.index+1
            with self._context():
                try:
                    index, ids, logits = next(self.generator)
                except (RuntimeError, NotImplementedError) as exc:
                    self._move_to_cpu(exc); self._restart(expected)
                    index, ids, logits = next(self.generator)
                except StopIteration as exc:
                    raise ValueError(f"SAM 2 propagation ended before frame {target}") from exc
            if index != expected: raise ValueError(f"SAM 2 skipped/reordered frame {expected}: got {index}")
            self.components = self.convert(ids, logits)
            self.last_diagnostics = self.diagnostics.evaluate(self.components)
            self.index = index
        return [c.copy() for c in self.components]

    def correct(self, frame, components=None, component_id=None, points=None, labels=None):
        if self.generator is not None: self.generator.close(); self.generator = None
        with self._context():
            if points is not None:
                if component_id not in self.id_map: raise ValueError("Select an existing component for correction")
                self.predictor.add_new_points_or_box(self.state, frame_idx=frame.index, obj_id=self.id_map[component_id],
                                                     points=np.asarray(points, np.float32), labels=np.asarray(labels, np.int32))
            else:
                for c in components or []:
                    if c.component_id not in self.id_map: raise ValueError("Corrections preserve existing IDs; initialize new objects separately")
                    self.predictor.add_new_mask(self.state, frame_idx=frame.index, obj_id=self.id_map[c.component_id], mask=c.mask)
            self.index = frame.index-1
            self._restart(frame.index)
        self.corrections.append({"frame_index": frame.index, "component_id": component_id,
                                 "kind": "points" if points is not None else "mask"})
        return self.update(frame)

    def metadata(self):
        return {"backend": self.backend, "official_source": "https://github.com/facebookresearch/sam2",
                "official_commit": OFFICIAL_COMMIT, "checkpoint": str(self.checkpoint) if self.checkpoint else None,
                "model_size": self.config["tracking"]["sam2"]["size"], "device": self.device,
                "requested_device": self.requested_device, "fallback_reason": self.fallback_reason,
                "object_id_map": self.id_map, "frame_loader": "2-frame CPU RGB cache; official resize/normalization",
                "corrections": self.corrections, "trained_or_finetuned": False}

    def close(self):
        if self.generator is not None: self.generator.close()
        if self.loader is not None: self.loader.close()
