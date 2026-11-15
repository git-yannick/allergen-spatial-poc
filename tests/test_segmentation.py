import numpy as np
from src.segmentation import DemoSegmenter, non_max_suppression
from src.video_source import DemoVideoSource


def test_segmentation_contract_without_weights():
    source = DemoVideoSource()
    segmenter = DemoSegmenter(source)
    components = segmenter.segment(source.read(0).image, ["chicken", "rice", "broccoli"])
    assert len({c.component_id for c in components}) == 3
    assert all(c.mask.dtype == bool and c.mask.shape == (420, 640) for c in components)
    assert segmenter.metadata()["backend"] == "demo_fixtures"


def test_nms_and_empty_detections():
    assert non_max_suppression([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], [.9, .8, .7], .5) == [0, 2]
    assert non_max_suppression(np.empty((0, 4)), [], .5) == []
