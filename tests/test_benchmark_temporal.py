import numpy as np
from src.benchmarking.config import load_benchmark_config, application_config
from src.benchmarking.inference import HeadlessInference
from src.benchmarking.video import video_spec, render_frame, transform_annotation
from src.benchmarking.temporal import track_predictions
from src.models import FoodComponent
from src.video_source import DemoVideoSource


def test_deterministic_transforms_and_known_gt_geometry():
    config = load_benchmark_config()
    image = np.zeros((100, 160, 3), np.uint8)
    mask = np.zeros((100, 160), np.uint8); mask[30:70, 50:100] = 1
    image[mask > 0] = 200
    for variant in ["static", "pan", "zoom", "rotation", "occlusion"]:
        spec = video_spec(image, config["synthetic_video"], variant)
        a = render_frame(image, spec, 25)
        assert np.array_equal(a, render_frame(image, spec, 25))
        transformed, valid = transform_annotation(mask, np.ones(mask.shape, bool), spec, 25)
        if variant != "occlusion":
            assert np.mean(a[transformed == 1]) > 180
        else:
            assert valid.sum() < valid.size


def test_existing_tracker_reuse_and_temporal_cache(tmp_path):
    config = load_benchmark_config()
    source = DemoVideoSource()
    class Fake:
        def __init__(self, model, device): pass
        def segment(self, image, labels):
            return [FoodComponent("component_01", "chicken", source.masks(0)[0])]
        def metadata(self): return {"device": "test"}
    inference = HeadlessInference(application_config(config), tmp_path, segmenter_factory=Fake)
    options = {"tracking": inference.config["tracking"], "frame_stride": 2, "max_frames": 6}
    first, info = track_predictions(source, ["chicken"], options, inference, "video-hash")
    again, cached = track_predictions(source, ["chicken"], options, inference, "video-hash")
    assert list(first) == [0, 2, 4, 5] and cached["cache_hit"]
    assert all(items[0].component_id == "component_01" for items in again.values())
    assert np.array_equal(first[5][0].mask, again[5][0].mask)


def test_full_temporal_evaluation_from_predictions_not_gt(tmp_path):
    from PIL import Image
    from src.benchmarking.datasets import FoodSeg103Dataset
    from src.benchmarking.preparation import prepare_foodseg, finalize_manifest
    from src.benchmarking.temporal import temporal_case
    from src.benchmarking.video import prepare_videos
    config = load_benchmark_config()
    config["dataset"].update(root=str(tmp_path / "data"), num_cases=1)
    config["synthetic_video"].update(fps=10, duration_seconds=.3)
    config["benchmark"].update(frame_stride=1, output_dir=str(tmp_path / "results"))
    mask = np.ones((30, 40), np.uint8); mask[:, 20:] = 2
    row = {"id": 1, "image": Image.new("RGB", (40, 30), "white"), "label": Image.fromarray(mask)}
    manifest = prepare_foodseg(config, rows=[row], class_map={"1": "rice", "2": "chicken"})
    root = tmp_path / "data/foodseg103"
    prepare_videos(root, manifest, config["synthetic_video"])
    finalize_manifest(config, manifest)
    class Fake:
        def __init__(self, model, device): pass
        def segment(self, image, labels):
            return [FoodComponent("component_01", "rice", np.ones(image.shape[:2], bool))]
        def metadata(self): return {"device": "test"}
    inference = HeadlessInference(application_config(config), tmp_path / "cache", segmenter_factory=Fake)
    dataset = FoodSeg103Dataset(root)
    output = tmp_path / "result_case"; output.mkdir()
    result = temporal_case(dataset, dataset.load_cases()[0], "static", config, inference, output)
    assert result["status"] == "ok" and result["evaluated_frames"] == 3
    assert result["average_temporal_iou"] == .25
    assert result["identity_evaluation"]["id_switches"] is None
    assert any(e["kind"] == "semantic_class_missing" for e in result["events"])
