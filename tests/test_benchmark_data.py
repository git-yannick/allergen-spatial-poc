from copy import deepcopy
import numpy as np
import pytest
from PIL import Image
from src.benchmarking.config import load_benchmark_config
from src.benchmarking.common import BenchmarkError
from src.benchmarking.datasets import class_masks, extract_labels, normalize_label
from src.benchmarking.preparation import select_examples


def test_label_extraction_and_class_masks():
    mask = np.array([[0, 3, 3], [255, 66, 66]], np.uint8)
    mapping = {"0": "background", "3": "French_Fries", "66": "rice"}
    assert extract_labels(mask, mapping) == ([3, 66], ["french fries", "rice"])
    masks = class_masks(mask, mapping)
    assert masks["rice"].sum() == 2 and masks["french fries"].sum() == 2
    assert normalize_label(" French_fries ") == "french fries"
    assert normalize_label("chicken") != normalize_label("chicken duck")
    with pytest.raises(BenchmarkError, match="missing names"):
        extract_labels(mask, {"3": "fries"})


def test_selection_prefers_multiple_classes_and_records_bad_rows():
    config = load_benchmark_config()
    config["dataset"].update(num_cases=1, min_classes=2)
    rgb = Image.new("RGB", (3, 2))
    rows = [{"id": 1, "image": rgb, "label": Image.fromarray(np.ones((2, 3), np.uint8))},
            {"id": 2, "image": rgb, "label": Image.fromarray(np.full((2, 3), 8, np.uint8))},
            {"id": 3, "image": rgb, "label": Image.fromarray(np.array([[0, 1, 1], [0, 2, 2]], np.uint8))}]
    selected, failures = select_examples(rows, {"1": "rice", "2": "chicken"}, config)
    assert selected[0][0] == "3" and failures[0]["source_id"] == "2"


def test_loader_requests_only_validation_and_uses_maintained_api(tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace
    from src.benchmarking.preparation import load_foodseg_rows
    path = tmp_path / "id2label.json"
    path.write_text(json.dumps({"1": "rice"}))
    calls = []
    class Rows:
        def shuffle(self, seed):
            calls.append(("seed", seed))
            return self
    def load_dataset(repo, **kwargs):
        calls.append((repo, kwargs))
        return Rows()
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset, DownloadConfig=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=lambda *a, **k: str(path)))
    config = load_benchmark_config()
    rows, mapping = load_foodseg_rows(config)
    assert calls[0][0] == "EduardoPacheco/FoodSeg103"
    assert calls[0][1]["data_files"] == {"validation": "data/validation-*"}
    assert calls[0][1]["split"] == "validation"
    assert "streaming" not in calls[0][1]
    assert calls[1] == ("seed", 42) and mapping == {"1": "rice"}
