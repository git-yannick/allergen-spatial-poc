from copy import deepcopy
from pathlib import Path
import cv2
import numpy as np
from src.config import DEFAULTS
from src.models import FoodComponent
from src.benchmarking.inference import HeadlessInference
from src.benchmarking.real_video import DiskTrackingFrames, run_video_test


def test_disk_frame_store_roundtrip(tmp_path):
    store = DiskTrackingFrames(tmp_path, {"source": "test"})
    for i in range(3):
        store.save(i, [FoodComponent("c1", "rice", np.full((12, 20), i % 2, bool), uncertain=bool(i))])
    store.flush(complete=True)
    loaded = DiskTrackingFrames(tmp_path, {"source": "test"})
    assert loaded.complete and list(loaded) == [0, 1, 2]
    assert loaded[1][0].mask.all() and loaded[1][0].uncertain
    assert len(DiskTrackingFrames(tmp_path, {"source": "different"})) == 0


def test_unannotated_full_video_no_fake_accuracy_or_samples(tmp_path):
    path = tmp_path / "input.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (96, 64))
    assert writer.isOpened()
    for _ in range(4):
        writer.write(np.full((64, 96, 3), 160, np.uint8))
    writer.release()
    app = deepcopy(DEFAULTS); app["video"] = str(path)
    class Fake:
        def __init__(self, model, device): pass
        def segment(self, image, labels):
            return [FoodComponent("component_01", "rice", np.ones(image.shape[:2], bool), uncertain=True),
                    FoodComponent("component_02", "broccoli", np.ones(image.shape[:2], bool))]
        def metadata(self): return {"backend": "unit_test", "device": "test"}
    inference = HeadlessInference(app, tmp_path / "cache", segmenter_factory=Fake)
    out = tmp_path / "result"
    result = run_video_test(app, out, tmp_path / "cache", reviewed_components=["component_01"], inference=inference)
    assert result["processed_frames"] == 4 and result["tracking_component_count"] == 1
    assert result["accuracy_metrics"] is None and result["sample_events_created"] == 0
    assert not result["initial_components"][0]["uncertain"]
    assert result["initialization_review"]["rejected_ids"] == ["component_02"]
    assert Path(result["rendering"]["video"]).exists()
    reused = run_video_test(app, out, tmp_path / "cache", reviewed_components=["component_01"])
    assert reused["processed_frames"] == 4
