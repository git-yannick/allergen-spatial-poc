from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.models import FoodComponent, Frame
from src.benchmarking.common import BenchmarkError, file_hash, read_json, write_json
from src.benchmarking.config import application_config, load_benchmark_config
from src.benchmarking.datasets import FoodSeg103Dataset
from src.benchmarking.inference import HeadlessInference
from src.benchmarking.preparation import finalize_manifest, prepare_foodseg
from src.benchmarking.temporal import temporal_case, track_predictions
from src.benchmarking.tracking_rendering import (
    annotate_tracking_frame, complete_tracking_frames, render_trajectory, render_tracking_video,
)
from src.benchmarking.video import prepare_videos
from src.benchmarking.visualization import color_for
from src.video_source import DemoVideoSource


def test_mp4_renders_each_frame_with_stable_id_color_and_status(tmp_path):
    source = DemoVideoSource()
    mask = source.masks(0)[0]
    frames = {
        0: [FoodComponent("component_01", "chicken", mask)],
        1: [FoodComponent("component_01", "chicken", mask, uncertain=True)],
        2: [FoodComponent("component_01", "chicken", np.zeros_like(mask))],
    }
    path = tmp_path / "pan_tracking.mp4"
    result = render_tracking_video(source, frames, path, "pan", [{"frame_index": 0, "status": "ok", "mean_iou": .75}])
    assert result["component_colors_bgr"]["component_01"] == list(color_for("component_01"))
    capture = cv2.VideoCapture(str(path))
    assert capture.isOpened() and int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    assert capture.get(cv2.CAP_PROP_FPS) == source.fps
    decoded = []
    while True:
        ok, image = capture.read()
        if not ok:
            break
        decoded.append(image)
    capture.release()
    assert len(decoded) == 3 and np.abs(decoded[0].astype(float)-decoded[1]).sum() > 100
    assert all(image.shape[0] % 2 == image.shape[1] % 2 == 0 for image in decoded)
    assert not list(tmp_path.glob("*.tmp.mp4"))


def test_sparse_snapshots_are_replayed_and_checked_instead_of_held(tmp_path):
    config = load_benchmark_config()
    class MovingSource:
        fps = 20
        frame_count = 11
        image = np.random.default_rng(7).integers(20, 230, (120, 180, 3), dtype=np.uint8)
        def read(self, index):
            image = cv2.warpAffine(self.image, np.float32([[1, 0, index*2], [0, 1, 0]]), (180, 120))
            return Frame(image, index, index/self.fps)
    source = MovingSource()
    mask = np.zeros((120, 180), bool); mask[30:90, 35:95] = True
    class Fake:
        def __init__(self, model, device): pass
        def segment(self, image, labels):
            return [FoodComponent("component_01", "chicken", mask)]
        def metadata(self): return {"device": "test"}
    inference = HeadlessInference(application_config(config), tmp_path, segmenter_factory=Fake)
    sparse, _ = track_predictions(source, ["chicken"], {"tracking": inference.config["tracking"], "frame_stride": 5, "max_frames": 11}, inference, "source")
    full, mode = complete_tracking_frames(source, sparse, 11, inference.config["tracking"])
    assert list(full) == list(range(11)) and "replay" in mode
    assert not np.array_equal(full[4][0].mask, full[0][0].mask)
    sparse[5][0].mask[:] = False
    with pytest.raises(BenchmarkError, match="differs"):
        complete_tracking_frames(source, sparse, 11, inference.config["tracking"])
    with pytest.raises(BenchmarkError, match="every frame"):
        render_tracking_video(source, sparse, tmp_path / "bad.mp4", "pan", [])


def prepare_result(tmp_path):
    config = load_benchmark_config()
    config["dataset"].update(root=str(tmp_path / "data"), num_cases=1)
    config["synthetic_video"].update(fps=10, duration_seconds=.4)
    config["benchmark"].update(frame_stride=2, output_dir=str(tmp_path / "results"), cache_dir=str(tmp_path / "cache"))
    mask = np.ones((64, 96), np.uint8); mask[:, 48:] = 2
    row = {"id": 1, "image": Image.new("RGB", (96, 64), "white"), "label": Image.fromarray(mask)}
    manifest = prepare_foodseg(config, rows=[row], class_map={"1": "rice", "2": "chicken"})
    root = tmp_path / "data/foodseg103"
    prepare_videos(root, manifest, config["synthetic_video"])
    finalize_manifest(config, manifest)
    class Fake:
        def __init__(self, model, device): pass
        def segment(self, image, labels):
            return [FoodComponent("component_01", "rice", np.ones(image.shape[:2], bool))]
        def metadata(self): return {"device": "test"}
    inference = HeadlessInference(application_config(config), config["benchmark"]["cache_dir"], segmenter_factory=Fake)
    dataset = FoodSeg103Dataset(root)
    case = dataset.load_cases()[0]
    directory = Path(config["benchmark"]["output_dir"]) / "foodseg103/case_001/temporal/static"
    directory.mkdir(parents=True)
    record = temporal_case(dataset, case, "static", config, inference, directory)
    write_json(directory / "metrics.json", record)
    write_json(directory.parents[2] / "temporal_summary.json", {"config": config})
    return config, dataset, case, directory


def test_standalone_reuses_full_masks_without_models_tracker_or_gt(tmp_path, monkeypatch):
    config, dataset, case, directory = prepare_result(tmp_path)
    benchmark_hash = file_hash(directory / "metrics.json")
    first = render_trajectory(dataset, case, "static", config)
    assert first["frame_count"] == 4 and not first["model_inference_run"]
    assert Path(first["tracking_archive"]).exists()
    # Keep ONLY the persisted full masks; do not rely on global cache or scored-frame PNGs.
    for path in Path(config["benchmark"]["cache_dir"]).glob("*.npz"):
        path.unlink()
    import shutil
    for path in directory.glob("frame_*/predicted_masks"):
        shutil.rmtree(path)
    def forbidden(*args, **kwargs):
        pytest.fail("Standalone rendering must not load models, replay complete masks, or read GT")
    monkeypatch.setattr(HeadlessInference, "__init__", forbidden)
    monkeypatch.setattr(FoodSeg103Dataset, "get_masks", forbidden)
    import src.benchmarking.tracking_rendering as rendering
    monkeypatch.setattr(rendering.OpticalFlowFoodTracker, "initialize", forbidden)
    yaml_path = tmp_path / "benchmark.yaml"
    import yaml
    yaml_path.write_text(yaml.safe_dump(config))
    from tools.render_tracking import main
    assert main(["--case", "case_001", "--config", str(yaml_path)]) == 0
    assert read_json(directory / "tracking_render.json")["tracking_data_mode"] == "persisted_full_frame_masks"
    assert file_hash(directory / "metrics.json") == benchmark_hash


def test_no_predictions_or_changed_source_produce_clear_error(tmp_path):
    config, dataset, case, directory = prepare_result(tmp_path)
    for path in Path(config["benchmark"]["cache_dir"]).glob("*.npz"):
        path.unlink()
    import shutil
    for path in directory.glob("frame_*/predicted_masks"):
        shutil.rmtree(path)
    with pytest.raises(BenchmarkError, match="frame-zero"):
        render_trajectory(dataset, case, "static", config)
    path = case.directory / "input.mp4"
    # A valid but different MP4 must not be combined with the old masks.
    image = np.zeros((64, 96, 3), np.uint8)
    from src.benchmarking.video import create_video, video_spec
    create_video(image, path, video_spec(image, config["synthetic_video"]))
    with pytest.raises(BenchmarkError, match="Source frames changed"):
        render_trajectory(dataset, case, "static", config)


def test_forced_prediction_replacement_does_not_render_stale_full_masks(tmp_path):
    config, dataset, case, directory = prepare_result(tmp_path)
    render_trajectory(dataset, case, "static", config)
    record = read_json(directory / "metrics.json")
    path = Path(config["benchmark"]["cache_dir"]) / f"{record['cache_key']}.npz"
    with np.load(path, allow_pickle=False) as data:
        fingerprint = json.loads(str(data["metadata"]))["fingerprint"]
    from src.benchmarking.inference import PredictionCache
    cache = PredictionCache(path.parent)
    frames, info = cache.load(path.stem, fingerprint)
    for components in frames.values():
        for component in components:
            component.mask[:] = False
    cache.save(path.stem, fingerprint, frames, info)
    new = render_trajectory(dataset, case, "static", config)
    assert "replay" in new["tracking_data_mode"]
    full_path = Path(new["tracking_archive"])
    with np.load(full_path, allow_pickle=False) as data:
        full_fingerprint = json.loads(str(data["metadata"]))["fingerprint"]
    full_frames, _ = PredictionCache(full_path.parent).load(full_path.stem, full_fingerprint)
    assert all(not c.mask.any() for items in full_frames.values() for c in items)
