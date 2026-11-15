from copy import deepcopy
import numpy as np
from src.benchmarking.config import application_config, load_benchmark_config
from src.benchmarking.inference import HeadlessInference, PredictionCache, cache_key
from src.models import FoodComponent


def test_cache_keys_cover_inputs_labels_models_and_config():
    key = lambda **kw: cache_key(kw.get("image", "abc"), kw.get("labels", ["rice"]), kw.get("model", {"commit": "one"}), kw.get("config", {"threshold": .3}), {"torch": "v"})[0]
    base = key()
    assert all(key(**change) != base for change in [dict(image="different"), dict(labels=["rice", "chicken"]), dict(model={"commit": "two"}), dict(config={"threshold": .4})])


def test_reuses_existing_segmenter_once_and_cache_has_no_ground_truth(tmp_path):
    calls = []
    class FakeSegmenter:
        def __init__(self, model, device):
            calls.append("load")
        def segment(self, image, labels):
            calls.append((image.shape, labels))
            return [FoodComponent("component_01", labels[0], np.ones(image.shape[:2], bool))]
        def metadata(self):
            return {"backend": "unit_test", "device": "cpu"}
    app = application_config(load_benchmark_config())
    inference = HeadlessInference(app, tmp_path, segmenter_factory=FakeSegmenter)
    image = np.zeros((20, 30, 3), np.uint8)
    first, info = inference.predict(image, ["rice"])
    again, cached = inference.predict(image, ["rice"])
    assert not info["cache_hit"] and cached["cache_hit"]
    assert np.array_equal(first[0].mask, again[0].mask)
    assert len(calls) == 2 and calls[0] == "load"
    inference.predict(image+1, ["rice"])
    assert calls.count("load") == 1


def test_corrupt_cache_is_a_miss(tmp_path):
    key, fingerprint = cache_key("image", ["rice"], {"model": "pinned"}, {}, {"torch": "test"})
    (tmp_path / f"{key}.npz").write_bytes(b"broken archive")
    assert PredictionCache(tmp_path).load(key, fingerprint) is None
