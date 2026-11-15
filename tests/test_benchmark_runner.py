import json
from pathlib import Path
import cv2
import numpy as np
from src.models import FoodComponent
from src.benchmarking.config import load_benchmark_config
from src.benchmarking.datasets import BenchmarkCase, GroundTruth
from src.benchmarking.runner import run_static


def test_runner_predicts_before_opening_gt_and_retains_failures(tmp_path):
    events = []
    image = np.zeros((20, 30, 3), np.uint8)
    cv2.imwrite(str(tmp_path / "source.jpg"), image)
    cv2.imwrite(str(tmp_path / "ground_truth.png"), np.ones((20, 30), np.uint8))
    class Dataset:
        def get_labels(self, case):
            return ["rice"]
        def get_masks(self, case):
            assert events[-1] == "predicted"
            events.append("evaluated")
            return GroundTruth({"rice": np.ones((20, 30), bool)}, np.ones((20, 30), bool), {})
    class Inference:
        def predict(self, image, labels):
            events.append("predicted")
            return [], {"model": {"device": "test"}, "cache_hit": False, "inference_time_seconds": .01}
    config = load_benchmark_config()
    config["benchmark"]["output_dir"] = str(tmp_path / "results")
    cases = [BenchmarkCase("good", tmp_path, {}), BenchmarkCase("bad", tmp_path / "missing", {})]
    summary = run_static(Dataset(), cases, config, Inference())
    assert summary["successful_cases"] == summary["failed_cases"] == 1
    assert summary["mean_iou"] == 0
    root = tmp_path / "results/foodseg103"
    assert (root / "good/comparison.png").is_file()
    assert json.loads((root / "bad/metrics.json").read_text())["status"] == "error"
    assert len(summary["cases"]) == 2 and (root / "summary.csv").is_file()
