import pytest
from src.config import load_config


def test_config_paths_and_sequence_merge(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("video: frames\nfood_labels: [rice]\nsensor:\n  mode: predefined\n  sequences:\n    rice: [NEGATIVE, POSITIVE]\n")
    config = load_config(path)
    assert config["video"] == str(tmp_path / "frames")
    assert config["sensor"]["sequences"]["rice"] == ["NEGATIVE", "POSITIVE"]
    assert config["change_detection"]["threshold"] == .12


def test_bad_config_fails_before_trial(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("change_detection:\n  blur_kernel: 2\n")
    with pytest.raises(ValueError, match="odd"):
        load_config(path)
    path.write_text("food_labels: [rice, Rice]\n")
    with pytest.raises(ValueError, match="unique"):
        load_config(path)
