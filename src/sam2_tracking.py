"""Thin adapter to Meta's official SAM 2 video predictor; no custom mask propagation."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import gc
import logging
from pathlib import Path
from threading import Lock, RLock
from unittest.mock import patch

import cv2
import numpy as np

from .models import FoodComponent
from .video_source import FileVideoSource
from .tracking_performance import active_time

LOG = logging.getLogger(__name__)
OFFICIAL_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
MODEL_FILES = {"tiny": ("sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"),
               "small": ("sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
               "base_plus": ("sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
               "large": ("sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt")}
_INIT_LOCK = Lock()
_ATTENTION_LOCK = RLock()


def query_chunked_attention(torch, attention, query, key, value, chunk_size, **kwargs):
    """Exact noncausal inference attention, batched over queries, never keys/memory.

    SAM uses dropout=0, no attention mask and no causal attention. Other calls
    retain PyTorch's implementation. This bounds MPS intermediate/graph buffers;
    it does not truncate video memories or alter prompts/identity handling.
    """
    if (not chunk_size or query.shape[-2] <= chunk_size or kwargs.get("is_causal", False)
            or kwargs.get("attn_mask") is not None or kwargs.get("dropout_p", 0.) != 0.):
        return attention(query, key, value, **kwargs)
    return torch.cat([attention(part, key, value, **kwargs)
                      for part in query.split(chunk_size, dim=-2)], dim=-2)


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
    def __init__(self, path, image_size, torch, async_loading=False, device="cpu"):
        self.owns_source = not hasattr(path, "read")
        self.source = FileVideoSource(path, validate_first_frame=False) if self.owns_source else path
        self.image_size, self.torch = image_size, torch
        self.cache = OrderedDict()
        self.loading_seconds = 0.
        self.device = device
        self.executor = ThreadPoolExecutor(max_workers=1) if async_loading else None
        self.future = None

    def _read(self, index):
        started = active_time()
        from PIL import Image
        image = self.source.read(index).image
        rgb = np.asarray(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).resize((self.image_size, self.image_size))).copy()
        tensor = self.torch.from_numpy(rgb).permute(2, 0, 1).float()/255
        tensor = (tensor-self.torch.tensor([.485, .456, .406])[:, None, None])/self.torch.tensor([.229, .224, .225])[:, None, None]
        self.loading_seconds += active_time()-started
        return tensor

    def __len__(self):
        return self.source.frame_count

    def __getitem__(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        if self.future is not None:
            pending_index, future = self.future
            if pending_index == index:
                tensor = future.result()
            else:
                future.result()  # finish the one pending decoder read before a seek
                tensor = self._read(index)
            self.future = None
        else:
            tensor = self._read(index)
        tensor = tensor.to(self.device)
        self.cache[index] = tensor
        while len(self.cache) > 2:
            self.cache.popitem(last=False)
        if self.executor and index+1 < len(self):
            self.future = (index+1, self.executor.submit(self._read, index+1))
        return tensor

    def close(self):
        if self.executor:
            self.executor.shutdown(wait=True, cancel_futures=True)
        self.future = None
        self.cache.clear()
        if self.owns_source:
            self.source.close()


def initialize_official_state(predictor, loader, settings):
    # Substitute only I/O during official init_state; all memory, prompts and
    # propagation remain in SAM2VideoPredictor. The pinned API uses a list-like
    # images object, so no eager full-video tensor is necessary.
    first = loader.source.read(0).image
    load = lambda **kwargs: (loader, first.shape[0], first.shape[1])
    with _INIT_LOCK, patch("sam2.sam2_video_predictor.load_video_frames", load):
        return predictor.init_state(str(loader.source.path), offload_video_to_cpu=settings["offload_video_to_cpu"],
                                    offload_state_to_cpu=settings["offload_state_to_cpu"],
                                    async_loading_frames=settings["async_frame_loading"])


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
        self.previous_fragments = {c.component_id: self.fragments(c.mask) for c in components}

    def fragments(self, mask):
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        return sorted((int(a) for a in stats[1:, cv2.CC_STAT_AREA]
                       if a >= self.settings["min_fragment_area"]), reverse=True)

    def evaluate(self, components):
        s, records = self.settings, []
        for c in components:
            old = self.previous.get(c.component_id)
            fragments = self.fragments(c.mask)
            old_fragments = self.previous_fragments.get(c.component_id, [])
            overlap_fraction = max((np.count_nonzero(c.mask & other.mask)/max(min(c.area, other.area), 1)
                                    for other in components if other.component_id != c.component_id), default=0.)
            reasons = []
            if not c.area:
                status, reasons = "LOST", ["Empty SAM 2 output"]
            else:
                if c.area < s["min_area"]: reasons.append("Very small mask")
                if c.confidence < s["min_confidence"]: reasons.append("Weak foreground logits")
                if c.area/c.mask.size > s["max_frame_fraction"]: reasons.append("Large background-coverage risk")
                if c.area/max(self.initial_areas[c.component_id], 1) > s["max_initial_area_ratio"]: reasons.append("Area greatly exceeds initialization")
                if c.area/max(self.initial_areas[c.component_id], 1) < s["min_initial_area_fraction"]:
                    reasons.append("Substantial coverage loss since initialization")
                if len(fragments) > s["max_fragments"]: reasons.append("Highly fragmented mask")
                if old and old.area:
                    ratio = c.area/old.area
                    if ratio > s["max_area_ratio"] or ratio < 1/s["max_area_ratio"]: reasons.append("Abrupt area change")
                    if 1-ratio > s["max_area_loss_fraction"]: reasons.append("Abrupt coverage loss")
                    if len(old_fragments) > len(fragments) and old.area-c.area > s["max_fragment_loss_fraction"]*old.area:
                        reasons.append("Disconnected mask region may be missing")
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
                            "mask_pixels": c.area, "confidence": c.confidence, "reason": c.reason,
                            "centroid": c.centroid, "bbox": c.bbox, "overlap_fraction": float(overlap_fraction),
                            "frame_fraction": c.area/c.mask.size, "fragment_count": len(fragments),
                            "fragment_areas": fragments,
                            "initial_area_fraction": c.area/max(self.initial_areas[c.component_id], 1)})
            self.previous_fragments[c.component_id] = fragments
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
        self.state_initializations = 0
        self.device_transitions = []
        self.precision = "float32"
        self.vos_optimized = False
        self.timings = {"model_initialization_seconds": 0., "state_initialization_seconds": 0.,
                        "propagation_seconds": 0., "postprocessing_seconds": 0., "correction_seconds": 0.}
        self.memory = {"peak_accelerator_allocated_bytes": 0, "peak_accelerator_reserved_or_driver_bytes": 0,
                       "mps_cache_collections": []}

    @contextmanager
    def _context(self):
        with self.torch.inference_mode() if self.torch else nullcontext():
            autocast = (self.torch.autocast(device_type=self.device, dtype=getattr(self.torch, self.precision))
                        if self.torch and self.device in {"cuda", "mps"} and self.precision != "float32" else nullcontext())
            chunks = self.config["tracking"]["sam2"]["mps_attention_query_chunk_size"]
            attention_context = nullcontext()
            if self.torch and self.device == "mps" and chunks:
                attention_context = self._attention_context(chunks)
            with autocast, attention_context:
                yield

    @contextmanager
    def _attention_context(self, chunks):
        functional = self.torch.nn.functional
        with _ATTENTION_LOCK:
            original = functional.scaled_dot_product_attention
            def attention(q, k, v, *args, **kwargs):
                if args or q.device.type != "mps":
                    return original(q, k, v, *args, **kwargs)
                return query_chunked_attention(self.torch, original, q, k, v, chunks, **kwargs)
            with patch.object(functional, "scaled_dot_product_attention", attention):
                yield

    def _synchronize(self):
        accelerator = getattr(self.torch, self.device, None) if self.torch else None
        if accelerator is not None and hasattr(accelerator, "synchronize"):
            accelerator.synchronize()

    def _memory_sample(self, frame_index):
        if not self.torch or self.device not in {"cuda", "mps"} or not hasattr(self.torch, self.device):
            return
        if self.device == "cuda":
            allocated = self.torch.cuda.max_memory_allocated()
            reserved = self.torch.cuda.max_memory_reserved()
        else:
            allocated = self.torch.mps.current_allocated_memory()
            reserved = self.torch.mps.driver_allocated_memory()
        self.memory["peak_accelerator_allocated_bytes"] = max(self.memory["peak_accelerator_allocated_bytes"], allocated)
        self.memory["peak_accelerator_reserved_or_driver_bytes"] = max(self.memory["peak_accelerator_reserved_or_driver_bytes"], reserved)
        settings = self.config["tracking"]["sam2"]
        interval = settings["mps_cache_gc_interval"]
        if self.device == "mps" and interval and frame_index % interval == 0:
            limit = self.torch.mps.recommended_max_memory()*settings["mps_cache_high_watermark"]
            if reserved > limit and reserved-allocated > 256*1024*1024:
                self.torch.mps.empty_cache()
                after = self.torch.mps.driver_allocated_memory()
                self.memory["mps_cache_collections"].append({"frame_index": frame_index,
                                                          "before_driver_bytes": reserved, "after_driver_bytes": after})
                LOG.info("MPS cache pressure at frame %d: driver %.2f -> %.2f GB, live tensors %.2f GB",
                         frame_index, reserved/1e9, after/1e9, allocated/1e9)

    def _build(self, device_override=None):
        started = active_time()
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
        self.device = device_override or choose_device(torch, self.requested_device)
        self.checkpoint = resolve_checkpoint(self.config)
        settings = self.config["tracking"]["sam2"]
        if settings["compile_vos"] and self.device != "cuda" and device_override is None:
            raise ValueError("Official compile_vos is CUDA-only; disable it for MPS/CPU")
        self.vos_optimized = bool(settings["compile_vos"] and self.device == "cuda")
        self.precision = settings["precision"]
        if self.precision == "auto":
            self.precision = ("bfloat16" if self.device == "cuda" and torch.cuda.is_bf16_supported() else
                              "float16" if self.device in {"cuda", "mps"} else "float32")
        if self.device == "cpu":
            self.precision = "float32"
        model_config = settings["model_config"] or "configs/sam2.1/"+MODEL_FILES[settings["size"]][0]
        LOG.info("Tracking backend sam2_video; checkpoint %s; device %s; precision %s; encoder %d; VOS compile %s",
                 self.checkpoint, self.device, self.precision, settings["image_size"], self.vos_optimized)
        self.predictor = build_sam2_video_predictor(model_config, str(self.checkpoint), device=self.device,
            vos_optimized=self.vos_optimized,
            hydra_overrides_extra=["++model.fill_hole_area=0", "++model.add_all_frames_to_correct_as_cond=true",
                                   "++model.clear_non_cond_mem_around_input=false", f"++model.image_size={settings['image_size']}"])
        # This optional postprocess requires a CUDA extension; propagation and
        # the official dynamic-mask stability settings remain enabled.
        self.predictor.fill_hole_area = 0
        self._synchronize()
        self.timings["model_initialization_seconds"] += active_time()-started
        self.device_transitions.append({"frame_index": None, "from": None, "to": self.device, "reason": "selected device"})

    def _move_to_cpu(self, exc):
        if self.device in {"cpu", "test"}:
            raise exc
        self.fallback_reason = f"{type(exc).__name__}: {exc}"
        LOG.warning("SAM 2 %s operation failed; switching predictor/state to CPU: %s", self.device, exc)
        self.device_transitions.append({"frame_index": self.index+1+getattr(self.source, "frame_offset", 0),
                                        "range_frame_index": self.index+1, "from": self.device, "to": "cpu", "reason": self.fallback_reason})
        self._memory_sample(self.index+1)
        if self.generator is not None:
            self.generator.close()
            self.generator = None
        self.predictor.to("cpu")
        def move(value):
            if isinstance(value, self.torch.Tensor):
                value = value.to("cpu")
                # Cached accelerator features may be fp16/bf16 under autocast.
                # CPU inference runs fp32; keep values, not a mismatched dtype.
                return value.float() if value.is_floating_point() else value
            if isinstance(value, dict): return {k: move(v) for k, v in value.items()}
            if isinstance(value, list): return [move(v) for v in value]
            if isinstance(value, tuple): return tuple(move(v) for v in value)
            return value
        if self.state is not None:
            self.state = move(self.state)
            self.state["device"] = self.torch.device("cpu")
            self.state["storage_device"] = self.torch.device("cpu")
        self.device = "cpu"
        self.precision = "float32"
        if self.loader:
            self.loader.device = "cpu"
            self.loader.cache.clear()
        gc.collect()
        if self.torch.backends.mps.is_available(): self.torch.mps.empty_cache()

    def initialize(self, frame, components):
        if not components or any(not c.mask.any() for c in components):
            raise ValueError("Accept at least one nonempty initialization mask")
        if len({c.component_id for c in components}) != len(components):
            raise ValueError("Accepted component IDs must be unique")
        if any(c.mask.ndim != 2 or c.mask.shape != frame.image.shape[:2] for c in components):
            raise ValueError("Initialization masks must match the source frame geometry")
        if self.predictor is None:
            try:
                self._build()
            except (RuntimeError, NotImplementedError) as exc:
                if self.device not in {"cuda", "mps"}:
                    raise
                self.fallback_reason = f"{type(exc).__name__}: {exc}"
                self.device_transitions.append({"frame_index": frame.index+getattr(self.source, "frame_offset", 0),
                                                "from": self.device, "to": "cpu", "reason": self.fallback_reason})
                LOG.warning("SAM 2 model initialization failed on %s; retrying build on CPU: %s", self.device, exc)
                self._build(device_override="cpu")
        if self.loader is not None: self.loader.close()
        if self.torch:
            # The headless range view caches two RGB frames, shared by the
            # renderer-facing source and this loader; do not decode twice.
            video = self.source if hasattr(self.source, "frame_offset") else self.source.path
            settings = self.config["tracking"]["sam2"]
            self.loader = CPUVideoFrames(video, self.predictor.image_size, self.torch,
                async_loading=settings["async_frame_loading"],
                device="cpu" if settings["offload_video_to_cpu"] else self.device)
        def setup():
            self.state = (self.state_initializer(self.predictor) if self.state_initializer else
                          initialize_official_state(self.predictor, self.loader, self.config["tracking"]["sam2"]))
            self.state_initializations += 1
            self.id_map = {c.component_id: i+1 for i, c in enumerate(components)}
            for c in components:
                self.predictor.add_new_mask(self.state, frame_idx=frame.index, obj_id=self.id_map[c.component_id], mask=c.mask)
        started = active_time()
        with self._context():
            try: setup()
            except (RuntimeError, NotImplementedError) as exc:
                self._move_to_cpu(exc); setup()
        self._synchronize()
        self.timings["state_initialization_seconds"] += active_time()-started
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
            started = active_time()
            with self._context():
                try:
                    index, ids, logits = next(self.generator)
                except (RuntimeError, NotImplementedError) as exc:
                    self._move_to_cpu(exc); self._restart(expected)
                    index, ids, logits = next(self.generator)
                except StopIteration as exc:
                    raise ValueError(f"SAM 2 propagation ended before frame {target}") from exc
            self._synchronize()
            self.timings["propagation_seconds"] += active_time()-started
            if index != expected: raise ValueError(f"SAM 2 skipped/reordered frame {expected}: got {index}")
            started = active_time()
            self.components = self.convert(ids, logits)
            del logits
            self.last_diagnostics = self.diagnostics.evaluate(self.components)
            self.timings["postprocessing_seconds"] += active_time()-started
            self.index = index
            self._memory_sample(index)
        return [c.copy() for c in self.components]

    def correct(self, frame, components=None, component_id=None, points=None, labels=None):
        previous_state = self.state
        if self.generator is not None: self.generator.close(); self.generator = None
        started = active_time()
        def apply():
            if points is not None:
                if component_id not in self.id_map: raise ValueError("Select an existing component for correction")
                p = np.asarray(points, np.float32)
                lab = np.asarray(labels, np.int32)
                h, w = frame.image.shape[:2]
                if p.ndim != 2 or p.shape[1] != 2 or not len(p) or not np.isfinite(p).all() or lab.shape != (len(p),) or not np.isin(lab, [0, 1]).all():
                    raise ValueError("Correction points require finite Nx2 pixels and matching 0/1 labels")
                if (p < 0).any() or (p[:, 0] >= w).any() or (p[:, 1] >= h).any():
                    raise ValueError("Correction point lies outside the frame")
                self.predictor.add_new_points_or_box(self.state, frame_idx=frame.index, obj_id=self.id_map[component_id],
                                                     points=p, labels=lab, clear_old_points=True)
            else:
                for c in components or []:
                    if c.component_id not in self.id_map: raise ValueError("Corrections preserve existing IDs; initialize new objects separately")
                    if c.mask.shape != frame.image.shape[:2] or not c.mask.any():
                        raise ValueError("Replacement mask must be nonempty and match the frame geometry")
                    self.predictor.add_new_mask(self.state, frame_idx=frame.index, obj_id=self.id_map[c.component_id], mask=c.mask)
        with self._context():
            try:
                apply()
            except (RuntimeError, NotImplementedError) as exc:
                self._move_to_cpu(exc)
                apply()
            self.index = frame.index-1
            self._restart(frame.index)
        self._synchronize()
        self.timings["correction_seconds"] += active_time()-started
        self.corrections.append({"frame_index": frame.index, "component_id": component_id,
                                 "component_ids": [component_id] if points is not None else [c.component_id for c in components or []],
                                 "source_frame_index": frame.index+getattr(self.source, "frame_offset", 0),
                                 "inference_state_reused": self.state is previous_state,
                                 "kind": "points" if points is not None else "mask"})
        return self.update(frame)

    def metadata(self):
        return {"backend": self.backend, "official_source": "https://github.com/facebookresearch/sam2",
                "official_commit": OFFICIAL_COMMIT, "checkpoint": str(self.checkpoint) if self.checkpoint else None,
                "model_size": self.config["tracking"]["sam2"]["size"], "device": self.device,
                "requested_device": self.requested_device, "fallback_reason": self.fallback_reason,
                "object_id_map": self.id_map, "frame_loader": "2-frame bounded cache; official RGB resize/normalization; optional one-frame prefetch",
                "state_initializations": self.state_initializations,
                "precision": self.precision, "encoder_image_size": self.config["tracking"]["sam2"]["image_size"],
                "compile_vos": self.vos_optimized,
                "requested_compile_vos": self.config["tracking"]["sam2"]["compile_vos"],
                "offload_video_to_cpu": self.config["tracking"]["sam2"]["offload_video_to_cpu"],
                "offload_state_to_cpu": self.config["tracking"]["sam2"]["offload_state_to_cpu"],
                "async_frame_loading": self.config["tracking"]["sam2"]["async_frame_loading"],
                "mps_attention_query_chunk_size": self.config["tracking"]["sam2"]["mps_attention_query_chunk_size"],
                "device_transitions": self.device_transitions,
                "timings": {**self.timings, "frame_preprocessing_work_seconds": self.loader.loading_seconds if self.loader else 0.},
                "memory": {**self.memory, "scope": "CUDA allocator peak; MPS live/driver samples at completed frames, not an exact intra-kernel peak"},
                "corrections": self.corrections, "trained_or_finetuned": False}

    def close(self):
        if self.generator is not None:
            self.generator.close()
            self.generator = None
        if self.loader is not None: self.loader.close()
        self.state = self.predictor = None
        gc.collect()
        if self.torch and self.device == "mps" and hasattr(self.torch, "mps"):
            self.torch.mps.empty_cache()
