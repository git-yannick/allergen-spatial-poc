import numpy as np
import pytest
from src.models import FoodComponent, Frame
from src.sampling import component_at, MousePositionProvider, SampleController
from src.data_logger import TrialLogger


class InvalidSensor:
    def result(self, label):
        return "INVALID"


def test_mapping_has_no_nearest_fallback_and_detects_ambiguity():
    mask = np.zeros((20, 20), bool)
    mask[3:9, 4:12] = True
    component = FoodComponent("component_01", "rice", mask)
    assert component_at([component], 4, 3)[0] is component
    for xy in [(12, 3), (0, 0), (-1, 3), (21, 3)]:
        assert component_at([component], *xy)[0] is None
    assert component_at([component, FoodComponent("component_02", "chicken", mask)], 4, 3)[0] is None


def test_explicit_creation_and_unknown(tmp_path):
    logger = TrialLogger(tmp_path, {})
    position = MousePositionProvider()
    controller = SampleController(position, InvalidSensor(), logger)
    frame = Frame(np.zeros((20, 20, 3), np.uint8), 8, .32)
    with pytest.raises(ValueError, match="Click"):
        controller.start(frame, [])
    position.set_position(4, 3)
    assert controller.samples == []  # clicking cannot create an event
    sample = controller.start(frame, [])
    assert (sample.sample_id, sample.timestamp, sample.frame_index, sample.x, sample.y) == (1, .32, 8, 4, 3)
    assert sample.food_component_id == sample.food_component_label == "UNKNOWN"
    assert sample.change_detected is None
    assert (logger.path / sample.before_frame_reference).exists()
    with pytest.raises(ValueError, match="pending"):
        controller.start(frame, [])
    controller.abort_pending("exit")
    assert sample.status == "aborted"
