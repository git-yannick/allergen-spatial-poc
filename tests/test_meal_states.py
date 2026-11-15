from copy import deepcopy
import json
import cv2
import numpy as np
import pytest
from src.config import DEFAULTS
from src.data_logger import TrialLogger
from src.meal_analysis import MealStateAnalyzer
from src.meal_matching import align_states, match_components
from src.meal_sampling import MealStateSampleController
from src.meal_validation import load_events, validate_pairs
from src.models import FoodComponent, Frame, MealState
from src.sampling import MousePositionProvider
from src.ui import ResearchUI
from src.video_source import DemoVideoSource, FileVideoSource


SHAPE = (80, 100)


def component(identifier="c1", label="chicken", box=(20, 20, 60, 60)):
    mask = np.zeros(SHAPE, bool)
    x1, y1, x2, y2 = box
    mask[y1:y2, x1:x2] = True
    return FoodComponent(identifier, label, mask)


def config():
    result = deepcopy(DEFAULTS)
    result["meal_states"]["align"] = False
    return result


def comparison(before, after, images=None):
    images = images or [np.full((*SHAPE, 3), 100, np.uint8)]*2
    frames = [Frame(images[i], i, float(i)) for i in range(2)]
    states = [MealState(f"state{i}", i, float(i), "frame.png", cc) for i, cc in enumerate([before, after])]
    c = config()
    return MealStateAnalyzer(c["meal_states"], c["change_detection"]).compare(*frames, *states)


def test_meal_state_serialization_is_complete_and_round_trips(tmp_path):
    logger = TrialLogger(tmp_path, {})
    frame = Frame(np.zeros((*SHAPE, 3), np.uint8), 25, 1.0)
    state = MealState("meal_state_000", 25, 1., "", [component()])
    record = logger.save_meal_state(state, frame)
    assert record["components"][0]["bbox"] == [20, 20, 60, 60]
    assert record["components"][0]["centroid"] == [39.5, 39.5]
    assert record["components"][0]["area"] == 1600
    loaded = MealState.from_dict(json.loads(json.dumps(record)), lambda ref: cv2.imread(str(logger.path/ref), 0) > 0)
    assert loaded.meal_state_id == state.meal_state_id
    assert np.array_equal(loaded.components[0].mask, state.components[0].mask)


def test_one_to_one_matches_semantics_and_geometry_not_old_id():
    result = match_components([component("before")], [component("new")], SHAPE, config()["meal_states"])
    assert result["matches"][0]["kind"] == "one_to_one"
    assert result["matches"][0]["after_ids"] == ["new"]
    assert not result["matches"][0]["uncertain"]
    evidence = result["matches"][0]["evidence"][0]
    assert evidence["mask_iou"] == evidence["bbox_iou"] == evidence["relative_area"] == 1


def test_split_and_merge_are_groups_not_marker_duplication():
    before = [component()]
    after = [component("a1", box=(20, 20, 38, 60)), component("a2", box=(42, 20, 60, 60))]
    split = match_components(before, after, SHAPE, config()["meal_states"])["matches"][0]
    assert split["kind"] == "one_to_many" and split["after_ids"] == ["a1", "a2"]
    assert split["historical_marker_transfer"] == "not_inferred"
    merge = match_components(after, before, SHAPE, config()["meal_states"])["matches"][0]
    assert merge["kind"] == "many_to_one"
    result = comparison(before, after)
    assert result.summary["sample_origin"]["status"] == "UNCERTAIN"


def test_unmatched_components_and_moved_tentative_correspondence():
    result = match_components([component(label="chicken")], [component("a", "rice")], SHAPE, config()["meal_states"])
    assert result["matches"] == []
    assert result["unmatched_before"] == ["c1"] and result["unmatched_after"] == ["a"]
    result = match_components([component(box=(20, 20, 30, 30))], [component("a", box=(32, 20, 42, 30))], SHAPE, config()["meal_states"])
    assert result["matches"][0]["kind"] == "one_to_one"
    assert result["matches"][0]["uncertain"]  # proximity alone is not authoritative identity


def test_overlapping_duplicate_candidates_are_ambiguous_not_a_split():
    result = match_components([component()], [component("a"), component("b")], SHAPE, config()["meal_states"])
    assert result["matches"][0]["kind"] == "ambiguous"
    assert result["matches"][0]["uncertain"]


def test_competitive_proximity_candidates_remain_ambiguous():
    result = match_components([component(box=(20, 20, 30, 30))],
        [component("left", box=(10, 20, 20, 30)), component("right", box=(30, 20, 40, 30))],
        SHAPE, config()["meal_states"])
    assert result["matches"][0]["kind"] == "ambiguous"
    assert set(result["matches"][0]["after_ids"]) == {"left", "right"}


def test_alignment_failure_is_explicit_and_origin_not_confident():
    b, a = component(), component("new", box=(20, 20, 40, 60))
    before = np.full((*SHAPE, 3), 100, np.uint8)
    after = np.full((*SHAPE, 3), 110, np.uint8)
    cfg = config(); cfg["meal_states"]["align"] = True
    matrix, alignment = align_states(before, after, [b], [a], cfg["meal_states"])
    assert alignment["status"] == "failed" and np.array_equal(matrix, np.eye(2, 3))
    result = MealStateAnalyzer(cfg["meal_states"], cfg["change_detection"]).compare(
        Frame(before, 0, 0), Frame(after, 1, 1), MealState("b", 0, 0, "", [b]), MealState("a", 1, 1, "", [a]))
    assert result.summary["uncertain"] and result.summary["sample_origin"]["status"] == "UNCERTAIN"


def test_ecc_camera_translation_direction_and_change_suppression():
    rng = np.random.default_rng(6)
    before = rng.integers(0, 255, (*SHAPE, 3), dtype=np.uint8)
    before = cv2.GaussianBlur(before, (5, 5), 0)
    transform = np.float32([[1, 0, 3], [0, 1, 2]])
    after = cv2.warpAffine(before, transform, (SHAPE[1], SHAPE[0]))
    b, a = component(), component("new", box=(23, 22, 63, 62))
    cfg = config(); cfg["meal_states"]["align"] = True
    matrix, record = align_states(before, after, [b], [a], cfg["meal_states"])
    assert record["status"] == "ok"
    assert np.allclose(matrix[:, 2], [3, 2], atol=.5)
    result = MealStateAnalyzer(cfg["meal_states"], cfg["change_detection"]).compare(
        Frame(before, 0, 0), Frame(after, 1, 1), MealState("b", 0, 0, "", [b]), MealState("a", 1, 1, "", [a]))
    assert not result.summary["change_detected"]


def test_changed_region_uses_semantic_geometry_and_localizes_origin():
    result = comparison([component()], [component("new", box=(20, 20, 40, 60))])
    assert result.summary["change_detected"]
    assert result.summary["rgb_changed_pixels"] == 0
    assert result.changed_region[20:60, 40:60].all()
    assert result.summary["sample_origin"]["label"] == "chicken"
    assert result.summary["sample_origin"]["status"] == "INFERRED"
    assert result.origin_before.sum() == 800
    assert "REMOVED REGION" in result.summary["changed_components"][0]["terms"]


def test_rgb_change_is_detected_even_when_masks_are_unchanged():
    before = np.full((*SHAPE, 3), 100, np.uint8)
    after = before.copy(); after[30:50, 30:50] = 200
    result = comparison([component()], [component("new")], [before, after])
    assert result.summary["rgb_changed_pixels"] > 0 and result.summary["change_detected"]
    assert result.summary["sample_origin"]["label"] == "chicken"


def test_removed_region_counts_are_specific_to_each_semantic_label():
    result = comparison([component("chicken"), component("rice", "rice")],
                        [component("chicken_after"), component("rice_after", "rice", (20, 20, 40, 60))])
    records = {c["label"]: c for c in result.summary["changed_components"] if c["state"] == "before"}
    assert records["chicken"]["removed_pixels"] == 0
    assert records["rice"]["removed_pixels"] == 800


def test_no_change_unknown_and_multiple_changed_components_ambiguous():
    result = comparison([component()], [component("new")])
    assert not result.summary["change_detected"]
    assert result.summary["sample_origin"]["status"] == "UNKNOWN"
    assert not result.origin_before.any()
    bb = [component("b1", box=(10, 10, 35, 40)), component("b2", "rice", box=(60, 10, 90, 40))]
    aa = [component("a1", box=(10, 10, 22, 40)), component("a2", "rice", box=(60, 10, 75, 40))]
    result = comparison(bb, aa)
    assert result.summary["sample_origin"]["status"] == "AMBIGUOUS"
    assert len(result.summary["sample_origin_candidates"]) == 2
    assert not result.origin_before.any()  # no silent winner


def test_empty_after_detections_do_not_confidently_establish_removal():
    result = comparison([component()], [])
    assert result.summary["sample_origin"]["status"] == "UNCERTAIN"
    assert "Empty endpoint segmentation" in " ".join(result.summary["uncertainty_reasons"])


def test_manual_fallback_is_explicit_historical_and_does_not_redraw_sensor(tmp_path):
    class Sensor:
        calls = 0
        def result(self, label): self.calls += 1; return "NEGATIVE"
    position = MousePositionProvider(); position.set_position(30, 30)
    sensor = Sensor()
    controller = MealStateSampleController(position, sensor, TrialLogger(tmp_path, {}), lambda frame: [component()], config())
    image = np.zeros((*SHAPE, 3), np.uint8)
    event = controller.start(Frame(image, 0, 0))
    controller.confirm(Frame(image, 1, 1))
    assert event.ambiguity_state == "UNKNOWN" and event.food_component_id == "UNKNOWN"
    position.set_position(90, 70)  # current coordinates cannot override historical reference
    controller.manual_fallback()
    assert event.food_component_id == "c1" and event.ambiguity_state == "MANUAL"
    assert sensor.calls == 1 and event.origin_confidence is None
    assert event.comparison_metadata["manual_fallback"]["does_not_resolve_after_correspondence"]


@pytest.mark.parametrize("text", ["sample_events: []", "sample_events: [{before_frame: true, after_frame: 3}]",
    "sample_events: [{before_frame: 4, after_frame: 4}]", "sample_events: [{before_frame: -1, after_frame: 3}]",
    "sample_events: [{before_frame: 3}]", "video: foo"])
def test_invalid_explicit_pairs_rejected(tmp_path, text):
    path = tmp_path/"events.yaml"; path.write_text(text)
    with pytest.raises(ValueError): load_events(path)


def test_explicit_pair_parser_and_validation_reads_only_requested_endpoints(tmp_path):
    path = tmp_path/"events.yaml"
    path.write_text("sample_events:\n  - before_frame: 20\n    after_frame: 25\n  - before_frame: 30\n    after_frame: 60\n")
    events = load_events(path)
    base = DemoVideoSource()
    class Source:
        frame_count = base.frame_count
        calls = []
        def read(self, index):
            self.calls.append(index)
            return base.read(index)
    class Inference:
        calls = 0
        def predict(self, image, labels):
            self.calls += 1
            mask = np.zeros(image.shape[:2], bool); mask[100:200, 100:200] = True
            return [FoodComponent("c1", "chicken", mask)], {"cache_hit": False, "model": "test"}
    source, inference = Source(), Inference()
    summary = validate_pairs(config(), events, source, inference, tmp_path/"out")
    assert source.calls == [20, 25, 30, 60] and inference.calls == 4
    assert summary["frames_analyzed"] == 4 and not summary["optical_flow_run"]
    for number in [1, 2]:
        for name in ["before.jpg", "after.jpg", "before_segmentation.png", "after_segmentation.png",
                     "matched_components.png", "changed_region.png", "summary.json"]:
            assert (tmp_path/f"out/event_{number:03d}"/name).exists()
        directory = tmp_path/f"out/event_{number:03d}"
        record = json.loads((directory/"summary.json").read_text())
        for candidate in record["sample_origin_candidates"]:
            assert (directory/candidate["region_before_reference"]).exists()
            assert (directory/candidate["region_after_reference"]).exists()


def test_pending_event_no_click_fresh_after_sensor_once_and_historical_snapshots(tmp_path):
    class Sensor:
        calls = []
        def result(self, label): self.calls.append(label); return "NEGATIVE"
    sensor, logger = Sensor(), TrialLogger(tmp_path, {})
    calls = []
    def segment(frame):
        calls.append(frame.index)
        return [component(box=(20, 20, 60 if frame.index == 0 else 40, 60))]
    controller = MealStateSampleController(MousePositionProvider(), sensor, logger, segment, config())
    image = np.full((*SHAPE, 3), 100, np.uint8)
    event = controller.start(Frame(image, 0, 0))
    assert sensor.calls == [] and event.sensor_result == "PENDING" and event.x is None
    image[:] = 130
    before_state = controller.before_state
    assert before_state.components[0].area == 1600
    frame = Frame(np.full((*SHAPE, 3), 100, np.uint8), 1, 1)
    controller.confirm(frame, [component("incorrect_playback_mask", "rice")])
    assert calls == [0, 1] and sensor.calls == ["chicken"]
    assert event.food_component_label == "chicken" and event.meal_state_before != event.meal_state_after
    assert before_state.components[0].area == 1600
    assert (logger.path/event.sample_origin_region_reference).exists()
    with pytest.raises(ValueError): controller.confirm(frame)
    assert len(sensor.calls) == 1


def test_segmentation_failure_keeps_pending_event_without_sensor_result(tmp_path):
    class Sensor:
        def result(self, label): raise AssertionError("must not draw before a completed confirmation")
    calls = []
    def segment(frame):
        calls.append(frame.index)
        if frame.index: raise RuntimeError("model unavailable")
        return [component()]
    controller = MealStateSampleController(MousePositionProvider(), Sensor(), TrialLogger(tmp_path, {}), segment, config())
    image = np.zeros((*SHAPE, 3), np.uint8)
    event = controller.start(Frame(image, 0, 0))
    with pytest.raises(ValueError, match="Fresh segmentation failed"):
        controller.confirm(Frame(image, 1, 1))
    assert controller.pending is event and event.status == "pending" and event.meal_state_after is None


def test_historical_mouse_marker_not_copied_to_after_or_split_pieces():
    from src.models import SampleEvent
    event = SampleEvent(1, 0, 0, 20, 20, "c1", "chicken", "NEGATIVE", meal_state_before="state0")
    ui = ResearchUI(); frame = Frame(np.zeros((*SHAPE, 3), np.uint8), 1, 1)
    assert np.array_equal(ui.render(frame, samples=[event]), ui.render(frame))


def test_video_source_endpoint_mode_does_not_decode_frame_zero(tmp_path, monkeypatch):
    path = tmp_path/"video.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (100, 80))
    for _ in range(5): writer.write(np.zeros((*SHAPE, 3), np.uint8))
    writer.release()
    original, calls = FileVideoSource.read, []
    def read(self, index): calls.append(index); return original(self, index)
    monkeypatch.setattr(FileVideoSource, "read", read)
    source = FileVideoSource(path, validate_first_frame=False)
    assert calls == []
    source.read(3); assert calls == [3]
    source.close()


def test_event_ui_default_space_without_click_and_enter_runs_fresh_inference(tmp_path):
    from src.app import ResearchApplication
    from src.segmentation import DemoSegmenter
    source = DemoVideoSource()
    class CountingSegmenter(DemoSegmenter):
        calls = []
        def segment_frame(self, frame, labels):
            self.calls.append(frame.index)
            return super().segment_frame(frame, labels)
    segmenter = CountingSegmenter(source)
    cfg = config(); cfg["output_path"] = str(tmp_path)
    app = ResearchApplication(cfg, source, segmenter)
    app.handle_key(ord("a"))
    app.seek(30); app.handle_key(32)
    assert app.sampler.pending is not None and app.sampler.pending.x is None
    before_id = app.sampler.pending.meal_state_before
    app.seek(60)
    assert app.components == []  # no old shape is treated as the current meal
    app.handle_key(13)
    event = app.sampler.samples[0]
    assert event.status == "completed" and event.food_component_label == "chicken"
    assert event.meal_state_before == before_id and event.meal_state_after != before_id
    assert segmenter.calls == [30, 60]
    assert app.sampler.current_state.frame_index == 60
    assert app.render().shape == (780, 1260, 3)
    app.close()
