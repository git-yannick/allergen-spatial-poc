import json
import numpy as np
import pytest
from src.change_detection import RGBChangeDetector
from src.config import DEFAULTS
from src.data_logger import TrialLogger
from src.models import FoodComponent, Frame
from src.sampling import MousePositionProvider, SampleController
from src.sensor_simulation import ConfigurableSensorSimulator


def test_before_after_event_is_explicit_and_immutable(tmp_path):
    position = MousePositionProvider()
    position.set_position(10, 10)
    logger = TrialLogger(tmp_path, {})
    sensor = ConfigurableSensorSimulator({"mode": "predefined", "sequences": {"rice": ["POSITIVE"]}})
    controller = SampleController(position, sensor, logger, RGBChangeDetector({**DEFAULTS["change_detection"], "align": False}))
    before = np.zeros((40, 40, 3), np.uint8)
    component = FoodComponent("component_02", "rice", np.ones((40, 40), bool))
    sample = controller.start(Frame(before, 4, .16), [component])
    assert sample.sensor_result == "POSITIVE" and sample.status == "pending"
    before[:] = 200  # captured before state must not alias the live frame
    position.set_position(39, 39)
    with pytest.raises(ValueError, match="Advance"):
        controller.confirm(Frame(before, 4, .16), [component])
    controller.confirm(Frame(before, 5, .20), [component])
    assert sample.change_detected and sample.change_score == 1
    assert (sample.x, sample.y, sample.food_component_id) == (10, 10, "component_02")
    assert controller.pending is None and len(controller.samples) == 1
    state = json.loads((logger.path / "trial.json").read_text())
    for key in ("before_frame_reference", "after_frame_reference", "changed_region_mask_reference"):
        assert (logger.path / state["samples"][0][key]).is_file()
