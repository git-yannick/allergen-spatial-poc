"""No annotations enter this module. Reuses the app's real segmenter/tracker."""
from dataclasses import asdict
import logging
from pathlib import Path
import re
import time
from zipfile import BadZipFile
import numpy as np
from ..models import FoodComponent
from ..segmentation import GroundedSAM2Segmenter, choose_device
from .common import BenchmarkError, digest, file_hash, package_versions

LOG = logging.getLogger(__name__)


def cache_key(input_hash, labels, model, relevant_config, versions=None):
    fingerprint = {"schema": 1, "input_hash": input_hash, "labels": list(labels), "model": model,
                   "config_hash": digest(relevant_config), "versions": versions or package_versions()}
    return digest(fingerprint), fingerprint


def image_hash(image):
    import hashlib
    return hashlib.sha256(str((image.shape, image.dtype.str)).encode()+image.tobytes()).hexdigest()


class PredictionCache:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def load(self, key, fingerprint):
        path = self.root / f"{key}.npz"
        if not path.exists():
            return None
        try:
            import json
            with np.load(path, allow_pickle=False) as data:
                metadata = json.loads(str(data["metadata"]))
                if metadata["fingerprint"] != fingerprint or digest(fingerprint) != key:
                    raise ValueError("Cache metadata does not match requested inference")
                frames = {}
                for frame_index, items in metadata["components"].items():
                    frames[int(frame_index)] = []
                    for i, item in enumerate(items):
                        item = dict(item)
                        shape = item.pop("shape")
                        packed = data[f"f{frame_index}_m{i}"]
                        mask = np.unpackbits(packed)[:int(np.prod(shape))].reshape(shape).astype(bool)
                        frames[int(frame_index)].append(FoodComponent(mask=mask, **item))
                return frames, metadata["info"]
        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as exc:
            LOG.warning("Ignoring invalid prediction cache %s: %s", path, exc)
            return None

    def save(self, key, fingerprint, frames, info):
        import json
        metadata = {"fingerprint": fingerprint, "components": {}, "info": info}
        arrays = {}
        for frame_index, components in frames.items():
            items = []
            for i, component in enumerate(components):
                item = {field: value for field, value in vars(component).items() if field != "mask"}
                item["shape"] = list(component.mask.shape)
                arrays[f"f{frame_index}_m{i}"] = np.packbits(component.mask.reshape(-1))
                items.append(item)
            metadata["components"][str(frame_index)] = items
        arrays["metadata"] = np.array(json.dumps(metadata, allow_nan=False))
        temp = self.root / f"{key}.tmp.npz"
        np.savez_compressed(temp, **arrays)
        temp.replace(self.root / f"{key}.npz")


class HeadlessInference:
    def __init__(self, app_config, cache_dir, force=False, segmenter_factory=None):
        self.config = app_config
        self.force = force
        self.cache = PredictionCache(cache_dir)
        self.factory = segmenter_factory or GroundedSAM2Segmenter
        self.segmenter = None
        self.load_error = None
        self.versions = package_versions()
        model = app_config["model"]
        self.pinned = all(re.fullmatch(r"[a-fA-F0-9]{40}", str(model[f"{name}_revision"])) for name in ("detector", "segmenter"))
        if not self.pinned:
            LOG.warning("Unresolved model revisions: prediction cache disabled. Pin checkpoint commits to enable safe reuse.")
        if segmenter_factory is None:
            try:
                import torch
            except ImportError as exc:
                raise BenchmarkError("Vision dependencies missing. Install requirements-benchmark.txt.") from exc
            self.selected_device = choose_device(torch, app_config["device"])
        else:
            self.selected_device = "test_adapter"

    def context(self, extra=None):
        root = Path(__file__).resolve().parents[1]
        # Hash implementation files as well as config; code edits cannot silently reuse old predictions.
        implementation = {name: file_hash(root / name) for name in ("segmentation.py", "tracking.py", "benchmarking/inference.py", "benchmarking/temporal.py")}
        return {"model_config": self.config["model"], "selected_device": self.selected_device,
                "backend_class": f"{self.factory.__module__}.{self.factory.__qualname__}",
                "implementation": implementation, "extra": extra or {}}

    def predict(self, image, labels):
        started = time.perf_counter()
        context = self.context()
        key, fingerprint = cache_key(image_hash(image), labels, self.config["model"], context, self.versions)
        hit = self.cache.load(key, fingerprint) if self.pinned and not self.force else None
        if hit is not None:
            frames, info = hit
            return frames[0], {**info, "cache_hit": True, "cache_key": key,
                               "execution_time_seconds": time.perf_counter()-started}
        if self.segmenter is None:
            if self.load_error:
                raise BenchmarkError(self.load_error)
            try:
                self.segmenter = self.factory(self.config["model"], self.config["device"])
            except Exception as exc:
                self.load_error = f"Cannot load pretrained models: {exc}. Install requirements-benchmark.txt; download weights online once or set local_files_only only after caching them."
                raise BenchmarkError(self.load_error) from exc
        inference_start = time.perf_counter()
        components = self.segmenter.segment(image, labels)
        info = {"model": self.segmenter.metadata(), "cache_hit": False, "cache_key": key,
                "inference_time_seconds": time.perf_counter()-inference_start,
                "execution_time_seconds": time.perf_counter()-started, "input_hash": fingerprint["input_hash"],
                "config_hash": fingerprint["config_hash"], "labels": list(labels)}
        if self.pinned:
            self.cache.save(key, fingerprint, {0: components}, info)
        return components, info
