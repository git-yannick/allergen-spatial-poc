import cv2
import numpy as np
import pytest
from PIL import Image
from src.benchmarking.config import load_benchmark_config
from src.benchmarking.common import BenchmarkError
from src.benchmarking.datasets import FoodSeg103Dataset
from src.benchmarking.preparation import prepare_foodseg, finalize_manifest
from src.benchmarking.video import create_video, prepare_videos, video_spec, transform_annotation


def test_static_video_creation_with_odd_image_size(tmp_path):
    config = load_benchmark_config()
    image = np.full((31, 45, 3), 120, np.uint8)
    settings = {**config["synthetic_video"], "fps": 10, "duration_seconds": .3}
    spec = video_spec(image, settings)
    create_video(image, tmp_path / "input.mp4", spec)
    capture = cv2.VideoCapture(str(tmp_path / "input.mp4"))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    assert capture.read()[1].shape == (32, 46, 3)
    capture.release()
    _, valid = transform_annotation(np.ones((31, 45), np.uint8), np.ones((31, 45), bool), spec, 0)
    assert valid.sum() == 31*45 and not valid[-1].any()


def test_preparation_configs_labels_manifest_and_reuse(tmp_path):
    config = load_benchmark_config()
    config["dataset"].update(root=str(tmp_path), num_cases=1)
    config["synthetic_video"]["duration_seconds"] = .2
    row = {"id": 42, "image": Image.new("RGB", (40, 30), "white"),
           "label": Image.fromarray(np.tile(np.array([1, 2], np.uint8), (30, 20)))}
    mapping = {"1": "rice", "2": "chicken"}
    manifest = prepare_foodseg(config, rows=[row], class_map=mapping)
    root = tmp_path / "foodseg103"
    prepare_videos(root, manifest, config["synthetic_video"])
    finalize_manifest(config, manifest)
    dataset = FoodSeg103Dataset(root)
    case = dataset.load_cases()[0]
    assert dataset.get_labels(case) == ["rice", "chicken"]
    assert set(dataset.get_masks(case).masks) == {"rice", "chicken"}
    assert (case.directory / "config.yaml").is_file()
    assert prepare_foodseg(config)["cases"][0]["source_id"] == "42"
    (case.directory / "pan.mp4").write_bytes(b"stale video from an older preparation")
    with pytest.raises(BenchmarkError, match="not prepared"):
        dataset.get_frames(case, "pan")
