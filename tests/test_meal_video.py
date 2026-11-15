from copy import deepcopy
import json

import cv2
import numpy as np
import pytest
import yaml

from src.meal_video import (HEADER, SnapshotPainter, annotate_video_frame, frame_digest,
                            load_timeline, render_meal_state_video)
from src.models import FoodComponent, Frame, MealState
from src.video_source import FileVideoSource
from tools.render_meal_state_video import main


@pytest.fixture
def saved_run(tmp_path):
    video = tmp_path/"source.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 4, (96, 80))
    assert writer.isOpened()
    for i in range(12):
        image = np.full((80, 96, 3), 100, np.uint8)
        image[65:70, i*2:i*2+4] = 180  # Background movement must not move held masks.
        writer.write(image)
    writer.release()
    root = tmp_path/"saved"
    root.mkdir()
    pairs = [{"before_frame": 2, "after_frame": 4}, {"before_frame": 7, "after_frame": 9}]
    source = FileVideoSource(video, validate_first_frame=False)
    def state(directory, name, index, box):
        x, y, w, h = box
        mask = np.zeros((80, 96), bool); mask[y:y+h, x:x+w] = True
        component = FoodComponent("component_01", "rice", mask, uncertain=True)
        reference = name+".png"
        assert cv2.imwrite(str(directory/reference), mask.astype(np.uint8)*255)
        value = MealState(name, index, index/4, "unused_rgb.png", [component],
                          {"input_hash": frame_digest(source.read(index).image)})
        return value.to_dict({component.component_id: reference})
    records = []
    for i, pair in enumerate(pairs, 1):
        directory = root/f"event_{i:03d}"
        directory.mkdir()
        before = state(directory, f"before_{i}", pair["before_frame"], (8, 8, 18, 18) if i == 1 else (70, 35, 18, 18))
        after = state(directory, f"after_{i}", pair["after_frame"], (40, 12, 18, 18) if i == 1 else (20, 42, 18, 18))
        change = np.zeros((80, 96), np.uint8); change[40:48, 60:68] = 255
        cv2.imwrite(str(directory/"changed_region.png"), change)
        record = {"before_state": before, "after_state": after, "uncertain": True,
                  "sample_origin": {"status": "AMBIGUOUS"},
                  "sample_event": {"status": "completed", "sample_id": i,
                    "sensor_result": "POSITIVE" if i == 1 else "INVALID", "ambiguity_state": "AMBIGUOUS",
                    "meal_state_before": before["meal_state_id"], "meal_state_after": after["meal_state_id"]}}
        (directory/"summary.json").write_text(json.dumps(record))
        records.append(record)
    source.close()
    (root/"summary.json").write_text(json.dumps({"explicit_pairs": pairs, "events": [{"event": 1}, {"event": 2}]}))
    return video, root, pairs, records


def test_timeline_holds_confirmed_states_without_future_or_before_refresh(saved_run):
    video, root, pairs, _ = saved_run
    source = FileVideoSource(video, validate_first_frame=False)
    timeline = load_timeline(root, pairs, source)
    assert timeline.view(1, 2) == (None, None, None, None)
    assert timeline.view(2, 2)[0].number == 0
    assert timeline.view(2, 2)[1] is None  # no future sensor result
    assert timeline.view(3, 2)[2].sample_id == 1
    assert timeline.view(4, 2)[0].number == 1
    assert timeline.view(4, 2)[1].sensor_result == "POSITIVE"
    assert timeline.view(5, 2)[3].sample_id == 1
    assert timeline.view(6, 2)[3] is None
    snapshot, latest, pending, _ = timeline.view(7, 2)
    assert snapshot.state.meal_state_id == "after_1" and latest.sample_id == 1 and pending.sample_id == 2
    assert timeline.view(9, 2)[0].number == 2
    assert timeline.view(9, 0)[3] is None
    assert [s.state.frame_index for s in timeline.snapshots] == [2, 4, 9]
    source.close()


def test_static_masks_and_changed_overlay_expire_without_altering_saved_masks(saved_run):
    video, root, pairs, _ = saved_run
    source = FileVideoSource(video, validate_first_frame=False)
    timeline = load_timeline(root, pairs, source)
    painters = {s.number: SnapshotPainter(s, (80, 96)) for s in timeline.snapshots}
    original = timeline.snapshots[1].state.components[0].mask.copy()
    image = np.full((80, 96, 3), 100, np.uint8)
    painted = annotate_video_frame(Frame(image, 4, 1), timeline, painters, 12, 4, 2)
    expired = annotate_video_frame(Frame(image, 6, 1.5), timeline, painters, 12, 4, 2)
    assert not np.array_equal(painted[HEADER+44, 64], image[44, 64])
    assert np.array_equal(expired[HEADER+44, 64], image[44, 64])
    assert np.array_equal(timeline.snapshots[1].state.components[0].mask, original)
    assert np.array_equal(painters[1].mask, original)
    before = annotate_video_frame(Frame(image, 1, .25), timeline, painters, 12, 4, 2)
    assert np.array_equal(before[HEADER:HEADER+80, :96], image)
    source.close()


def test_export_decodes_background_only_and_uses_no_model_flow_sensor_or_alignment(saved_run, tmp_path, monkeypatch):
    from src.segmentation import GroundedSAM2Segmenter
    from src.tracking import OpticalFlowFoodTracker
    from src.benchmarking.inference import HeadlessInference
    from src.sensor_simulation import ConfigurableSensorSimulator
    def forbidden(*args, **kwargs):
        raise AssertionError("Visualization must not initialize a model, tracker, or sensor")
    for cls in [GroundedSAM2Segmenter, OpticalFlowFoodTracker, HeadlessInference, ConfigurableSensorSimulator]:
        monkeypatch.setattr(cls, "__init__", forbidden)
    monkeypatch.setattr(cv2, "findTransformECC", forbidden)
    video, root, pairs, _ = saved_run
    source = FileVideoSource(video, validate_first_frame=False)
    timeline = load_timeline(root, pairs, source)
    calls, original_read = [], source.read
    def read(index): calls.append(index); return original_read(index)
    monkeypatch.setattr(source, "read", read)
    report = render_meal_state_video(source, timeline, tmp_path/"movie.mp4", .5)
    assert calls == list(range(12))
    assert report["frame_count"] == 12 and report["fps"] == 4
    assert report["checked_endpoint_fingerprints"] == [2, 4, 7, 9]
    assert not report["model_inference_run"] and not report["optical_flow_run"] and not report["alignment_run"]
    assert not report["sensor_results_generated"]
    assert [(s["start_frame"], s["end_frame_exclusive"]) for s in report["state_intervals"]] == [(2, 4), (4, 9), (9, 12)]
    cap = cv2.VideoCapture(report["video"])
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) == 12
    cap.release(); source.close()
    assert (tmp_path/"movie.render.json").exists()


def test_missing_or_mismatched_results_fail_instead_of_running_inference(saved_run, tmp_path):
    video, root, pairs, _ = saved_run
    source = FileVideoSource(video, validate_first_frame=False)
    with pytest.raises(ValueError, match="No saved"):
        load_timeline(tmp_path/"missing", pairs, source)
    with pytest.raises(ValueError, match="Events do not match"):
        load_timeline(root, pairs[:1], source)
    (root/"event_001/after_1.png").unlink()
    with pytest.raises(ValueError, match="Missing/corrupt saved mask"):
        load_timeline(root, pairs, source)
    source.close()


def test_wrong_background_hash_rejected_without_publishing_video(saved_run, tmp_path):
    video, root, pairs, _ = saved_run
    source = FileVideoSource(video, validate_first_frame=False)
    timeline = load_timeline(root, pairs, source)
    timeline.fingerprints[2] = "0"*64
    with pytest.raises(ValueError, match="differs from the saved segmentation"):
        render_meal_state_video(source, timeline, tmp_path/"bad.mp4")
    assert not (tmp_path/"bad.mp4").exists() and not (tmp_path/"bad.tmp.mp4").exists()
    source.close()


def test_overlapping_event_pairs_rejected(saved_run):
    video, root, pairs, _ = saved_run
    pairs = deepcopy(pairs); pairs[1]["before_frame"] = 3
    (root/"summary.json").write_text(json.dumps({"explicit_pairs": pairs, "events": [{}, {}]}))
    source = FileVideoSource(video, validate_first_frame=False)
    with pytest.raises(ValueError, match="chronological, nonoverlapping"):
        load_timeline(root, pairs, source)
    source.close()


def test_cli_uses_existing_results_and_custom_output(saved_run, tmp_path):
    video, root, pairs, _ = saved_run
    config, events = tmp_path/"config.yaml", tmp_path/"events.yaml"
    config.write_text(yaml.safe_dump({"video": str(video)}))
    events.write_text(yaml.safe_dump({"sample_events": pairs}))
    output = tmp_path/"custom.mp4"
    assert main(["--config", str(config), "--events", str(events), "--results-dir", str(root), "--output", str(output)]) == 0
    assert output.is_file()
    assert main(["--config", str(config), "--events", str(events), "--results-dir", str(tmp_path/"absent")]) == 2
