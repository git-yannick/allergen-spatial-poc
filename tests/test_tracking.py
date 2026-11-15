import numpy as np
from src.config import DEFAULTS
from src.models import FoodComponent, Frame
from src.tracking import OpticalFlowFoodTracker, TrackingTimeline
from src.data_logger import TrialLogger
from src.segmentation import DemoSegmenter
from src.video_source import DemoVideoSource


def test_identity_and_mask_translation():
    import cv2
    rng = np.random.default_rng(7)
    before = np.zeros((120, 180, 3), np.uint8)
    before[30:90, 35:95] = rng.integers(20, 230, (60, 60, 3), dtype=np.uint8)
    mask = np.zeros((120, 180), bool)
    mask[30:90, 35:95] = True
    after = cv2.warpAffine(before, np.float32([[1, 0, 9], [0, 1, 4]]), (180, 120))
    tracker = OpticalFlowFoodTracker(DEFAULTS["tracking"])
    tracker.initialize(Frame(before, 0, 0), [FoodComponent("component_02", "chicken", mask)])
    tracked = tracker.update(Frame(after, 1, .04))[0]
    assert (tracked.component_id, tracked.label) == ("component_02", "chicken")
    ys, xs = np.nonzero(tracked.mask)
    assert abs(xs.min()-44) <= 1 and abs(ys.min()-34) <= 1
    assert not tracked.uncertain


def test_uncertainty_and_seek_replay(tmp_path):
    source = DemoVideoSource()
    components = DemoSegmenter(source).segment(source.read(0).image, ["chicken", "rice", "broccoli"])
    logger = TrialLogger(tmp_path, {})
    timeline = TrackingTimeline(source, OpticalFlowFoodTracker(DEFAULTS["tracking"]), logger)
    timeline.initialize(source.read(0), components)
    _, first = timeline.seek(10)
    timeline.seek(3)
    _, replay = timeline.seek(10)
    assert all(np.array_equal(a.mask, b.mask) for a, b in zip(first, replay))
    timeline.initialize(source.read(3), components)
    assert max(timeline.indices) == 3
    blank = np.zeros((40, 40, 3), np.uint8)
    tracker = OpticalFlowFoodTracker(DEFAULTS["tracking"])
    tracker.initialize(Frame(blank, 0, 0), [FoodComponent("c", "rice", np.ones((40, 40), bool))])
    result = tracker.update(Frame(blank+10, 1, .04))[0]
    assert result.uncertain and result.component_id == "c"
