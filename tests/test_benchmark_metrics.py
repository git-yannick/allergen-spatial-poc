import numpy as np
import pytest
from src.models import FoodComponent
from src.benchmarking.common import BenchmarkError
from src.benchmarking.datasets import GroundTruth
from src.benchmarking.metrics import aggregate, align_mask, binary_metrics, evaluate_segmentation


def test_iou_dice_and_explicit_alignment():
    truth = np.zeros((10, 10), bool)
    truth[:5] = True
    predicted = np.zeros_like(truth)
    predicted[:3] = True
    m = binary_metrics(predicted, truth)
    assert m["iou"] == .6 and m["dice"] == .75
    actions = []
    assert align_mask(np.ones((5, 5), bool), (10, 10), actions).all()
    assert actions[0]["operation"] == "nearest_neighbor_scale_only"
    with pytest.raises(BenchmarkError, match="aspect"):
        align_mask(np.ones((3, 7), bool), (10, 10))


def test_semantic_label_unions_and_no_fuzzy_matching():
    a = np.zeros((10, 10), bool); a[:5] = True
    b = ~a
    gt = GroundTruth({"french fries": np.ones((10, 10), bool), "chicken": a}, np.ones_like(a), {})
    components = [FoodComponent("1", "French_fries", a), FoodComponent("2", "french fries", b),
                  FoodComponent("3", "chicken duck", a)]
    m, _, _ = evaluate_segmentation(components, gt, a.shape)
    assert m["per_class"]["french fries"]["iou"] == 1
    assert m["missed_classes"] == ["chicken"] and m["false_classes"] == ["chicken duck"]
    assert m["mean_iou"] == pytest.approx(1/3)
    empty, _, _ = evaluate_segmentation([], gt, a.shape)
    assert empty["mean_iou"] == 0 and empty["num_predicted_classes"] == 0


def test_summary_keeps_failures_and_zero_scores():
    gt = GroundTruth({"rice": np.ones((5, 5), bool)}, np.ones((5, 5), bool), {})
    zero, _, _ = evaluate_segmentation([], gt, (5, 5))
    summary = aggregate([{**zero, "case_id": "one", "status": "ok"}, {"case_id": "bad", "status": "error", "error": "corrupt"}])
    assert summary["attempted_cases"] == 2 and summary["failed_cases"] == 1
    assert summary["mean_iou"] == 0 and summary["missed_labels"] == {"rice": 1}
    assert aggregate([])["mean_iou"] is None
