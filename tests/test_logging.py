import csv
import json
import numpy as np
from src.data_logger import TrialLogger
from src.models import SampleEvent, FoodComponent


def test_logging_and_no_overwrite(tmp_path):
    logger = TrialLogger(tmp_path, {"test": 1}, {"backend": "demo"})
    sample = SampleEvent(1, .4, 10, 2, 3, "component_01", "rice", "NEGATIVE")
    logger.update_samples([sample])
    logger.save_components([FoodComponent("component_01", "rice", np.ones((10, 10), bool))], 0)
    logger.close()
    state = json.loads((logger.path / "trial.json").read_text())
    assert state["samples"][0]["food_component_label"] == "rice"
    assert state["model"]["backend"] == "demo"
    assert (logger.path / state["components"][0]["mask_reference"]).exists()
    with (logger.path / "samples.csv").open() as stream:
        row = next(csv.DictReader(stream))
    assert row["component_id"] == "component_01"
    assert row["change_detected"] == ""  # pending is distinct from false
    assert TrialLogger(tmp_path, {}).path != logger.path
