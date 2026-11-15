import pytest
from src.sensor_simulation import ConfigurableSensorSimulator


def test_predefined_is_per_label_and_does_not_wrap():
    sensor = ConfigurableSensorSimulator({"mode": "predefined", "sequences": {
        "chicken": ["NEGATIVE", "NEGATIVE", "POSITIVE"], "rice": ["NEGATIVE"]}})
    assert sensor.result("Chicken") == "NEGATIVE"
    assert sensor.result("rice") == "NEGATIVE"
    assert sensor.result("chicken") == "NEGATIVE"
    assert sensor.result("chicken") == "POSITIVE"
    assert sensor.result("rice") == sensor.result("chicken") == sensor.result("UNKNOWN") == "INVALID"


def test_random_seed_and_validation():
    a = ConfigurableSensorSimulator({"seed": 7})
    b = ConfigurableSensorSimulator({"seed": 7})
    assert [a.result("rice") for _ in range(20)] == [b.result("chicken") for _ in range(20)]
    with pytest.raises(ValueError):
        ConfigurableSensorSimulator({"probabilities": {"NEGATIVE": -.5, "POSITIVE": 1, "INVALID": .5}})
    with pytest.raises(ValueError):
        ConfigurableSensorSimulator({"sequences": {"rice": ["safe"]}})
