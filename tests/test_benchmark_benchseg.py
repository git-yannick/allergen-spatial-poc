import cv2
import numpy as np
from src.benchmarking.config import load_benchmark_config
from src.benchmarking.datasets import BenchSegDataset
from src.benchmarking.preparation import prepare_benchseg


def test_verified_flat_format_groups_sequences_and_does_not_invent_ids(tmp_path):
    raw = tmp_path / "raw"
    (raw / "images").mkdir(parents=True)
    (raw / "ground_truth").mkdir()
    for number in [10, 2, 1]:
        cv2.imwrite(str(raw / "images" / f"dish_a_{number:03d}.png"), np.zeros((30, 40, 3), np.uint8))
        mask = np.zeros((30, 40), np.uint8); mask[5:10, 5:10] = 255
        cv2.imwrite(str(raw / "ground_truth" / f"dish_a_{number:03d}.png"), mask)
    config = load_benchmark_config()
    config["dataset"].update(root=str(tmp_path / "prepared"), benchseg_root=str(raw))
    manifest = prepare_benchseg(config)
    assert len(manifest["cases"]) == 1
    assert manifest["cases"][0]["source_frame_numbers"] == [1, 2, 10]
    adapter = BenchSegDataset(tmp_path / "prepared/benchseg")
    case = adapter.load_cases()[0]
    assert adapter.get_labels(case) == ["food"]
    truth = adapter.get_masks(case)
    assert truth.masks["food"].sum() == 25
    assert not truth.metadata["instance_identity_available"]
    source = adapter.get_frames(case)
    assert source.frame_count == 3 and source.read(2).index == 2
    source.close()
