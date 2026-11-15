from copy import deepcopy
from pathlib import Path
import cv2
import numpy as np
import pytest

from src.config import DEFAULTS, load_config, validate
from src.models import FoodComponent, Frame
from src.sam2_tracking import SAM2VideoTracker, TrackingDiagnostics
from src.tracking_backends import ConfiguredTracker
from src.proposal_selection import filter_proposals, stable_initial_ids
from src.sam2_timeline import SAM2TrackingTimeline
from src.data_logger import TrialLogger


def component(identifier="component_01", label="rice", box=(8, 8, 25, 25)):
    mask = np.zeros((48, 64), bool)
    x1, y1, x2, y2 = box; mask[y1:y2, x1:x2] = True
    return FoodComponent(identifier, label, mask, .7, provenance="test")


def cfg():
    value = deepcopy(DEFAULTS); value["tracking"]["backend"] = "sam2_video"
    return value


class Source:
    frame_count = 6
    path = Path("unit-test-only.mp4")
    def read(self, index): return Frame(np.zeros((48, 64, 3), np.uint8), index, index/10)


class Predictor:
    def __init__(self):
        self.prompts, self.points, self.starts, self.state_count = [], [], [], 0
    def init_state(self): self.state_count += 1; return {"masks": {}}
    def add_new_mask(self, state, frame_idx, obj_id, mask):
        self.prompts.append((frame_idx, obj_id, mask.copy()))
        state["masks"][obj_id] = mask.copy()
    def add_new_points_or_box(self, state, **kwargs):
        self.points.append(kwargs)
    def propagate_in_video(self, state, start_frame_idx, reverse=False):
        self.starts.append(start_frame_idx)
        for index in range(start_frame_idx, 6):
            ids = list(reversed(state["masks"]))  # Deliberately different output order.
            logits = np.stack([np.where(state["masks"][key], 4., -4.) for key in ids])[:, None]
            yield index, ids, logits


def tracker():
    predictor = Predictor()
    model = SAM2VideoTracker(cfg(), Source(), predictor_factory=lambda: predictor,
                             state_initializer=lambda p: p.init_state())
    return model, predictor


def test_backend_config_and_model_sizes(tmp_path):
    for backend in ["sam2_video", "optical_flow"]:
        for size in ["tiny", "small", "base_plus", "large"]:
            value = cfg(); value["tracking"]["backend"] = backend; value["tracking"]["sam2"]["size"] = size
            validate(value)
    value["tracking"]["backend"] = "unknown"
    with pytest.raises(ValueError, match="tracking.backend"): validate(value)
    path = tmp_path/"config.yaml"
    path.write_text("tracking:\n  backend: sam2_video\n  sam2:\n    checkpoint: tiny.pt\n")
    loaded = load_config(path)
    assert loaded["tracking"]["sam2"]["checkpoint"] == str(tmp_path/"tiny.pt")


def test_mask_initialization_and_stable_ids_ignore_predictor_output_order():
    model, predictor = tracker()
    initial = [component("rice_original"), component("tofu_original", "tofu", (35, 8, 50, 25))]
    model.initialize(Source().read(0), initial)
    assert [(row[0], row[1]) for row in predictor.prompts] == [(0, 1), (0, 2)]
    output = model.update(Source().read(0))
    assert [c.component_id for c in output] == ["rice_original", "tofu_original"]
    assert [c.label for c in output] == ["rice", "tofu"]
    assert all(np.array_equal(a.mask, b.mask) for a, b in zip(output, initial))
    assert all(c.tracking_status == "TRACKING" for c in output)
    assert model.id_map == {"rice_original": 1, "tofu_original": 2}


def test_per_frame_conversion_missing_output_is_lost_and_invalid_shapes_rejected():
    model, _ = tracker(); initial = [component()]
    model.initialize(Source().read(0), initial)
    converted = model.convert([], np.empty((0, 1, 48, 64), np.float32))
    model.diagnostics.evaluate(converted)
    assert converted[0].tracking_status == "LOST" and not converted[0].mask.any()
    with pytest.raises(ValueError, match="unknown object"): model.convert([99], np.ones((1, 1, 48, 64)))
    with pytest.raises(ValueError, match="geometry"): model.convert([1], np.ones((1, 1, 2, 2)))


def test_diagnostic_uncertainty_recovers_after_occlusion():
    initial = component(); initial.confidence = .99
    settings = deepcopy(DEFAULTS["tracking"]["diagnostics"]); settings["recovery_frames"] = 2
    diagnostic = TrackingDiagnostics(settings, [initial])
    lost = initial.copy(); lost.mask[:] = False; lost.confidence = 0
    diagnostic.evaluate([lost]); assert lost.tracking_status == "LOST"
    first = initial.copy(); diagnostic.evaluate([first]); assert first.tracking_status == "UNCERTAIN"
    second = initial.copy(); diagnostic.evaluate([second]); assert second.tracking_status == "TRACKING"
    other = initial.copy(); other.component_id = "component_02"
    diagnostic.initial_areas[other.component_id] = other.area; diagnostic.clean[other.component_id] = 2
    diagnostic.evaluate([second, other])
    assert second.uncertain and other.uncertain and "overlap" in second.reason


def test_mask_and_click_corrections_keep_state_and_resume_at_correction_frame():
    model, predictor = tracker()
    model.initialize(Source().read(0), [component()]); model.update(Source().read(3))
    corrected = component(box=(10, 10, 26, 26))
    result = model.correct(Source().read(2), components=[corrected])
    assert predictor.state_count == 1 and predictor.starts == [0, 2]
    assert predictor.prompts[-1][:2] == (2, 1)
    assert np.array_equal(result[0].mask, corrected.mask)
    model.correct(Source().read(3), component_id="component_01", points=[[15, 15]], labels=[1])
    assert predictor.points[-1]["obj_id"] == 1
    assert predictor.state_count == 1 and model.index == 3


def test_runtime_device_fallback_preserves_memory_and_ids(caplog):
    from contextlib import nullcontext
    from types import SimpleNamespace
    class FailingPredictor(Predictor):
        device = "mps"
        def to(self, device): self.device = device; return self
        def propagate_in_video(self, state, start_frame_idx, reverse=False):
            for row in super().propagate_in_video(state, start_frame_idx, reverse):
                if row[0] == 2 and self.device == "mps": raise RuntimeError("unsupported accelerator operation")
                yield row
    class FakeTorch:
        class Tensor: pass
        backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
        def inference_mode(self): return nullcontext()
        def device(self, name): return name
    predictor = FailingPredictor()
    model = SAM2VideoTracker(cfg(), Source(), predictor_factory=lambda: predictor, state_initializer=lambda p: p.init_state())
    model.initialize(Source().read(0), [component()])
    model.device, model.torch = "mps", FakeTorch()
    result = model.update(Source().read(3))
    assert model.device == "cpu" and predictor.state_count == 1
    assert predictor.starts == [0, 2] and result[0].component_id == "component_01"
    assert "switching predictor/state to CPU" in caplog.text


def test_fallback_requires_explicit_configuration(caplog):
    class Broken:
        def __init__(self, *args): pass
        def initialize(self, *args): raise ValueError("checkpoint unavailable")
    value = cfg()
    selected = ConfiguredTracker(value, Source(), sam_factory=Broken)
    with pytest.raises(ValueError, match="checkpoint"): selected.initialize(Source().read(0), [component()])
    value["tracking"]["fallback_backend"] = "optical_flow"
    selected = ConfiguredTracker(value, Source(), sam_factory=Broken)
    selected.initialize(Source().read(0), [component()])
    assert selected.backend == "optical_flow" and selected.metadata()["device"] == "cpu"
    assert "Explicit optical_flow fallback" in caplog.text


def test_geometry_filter_retains_coherent_whole_mask_and_preserves_label_conflicts():
    whole = component("whole", "broccoli", (5, 5, 40, 40)); whole.confidence = .4
    fragment = component("fragment", "broccoli", (8, 8, 20, 20)); fragment.confidence = .99
    duplicate = whole.copy(); duplicate.component_id = "duplicate"; duplicate.confidence = .2
    wrong_label = whole.copy(); wrong_label.component_id = "wrong_label"; wrong_label.label = "tofu"
    kept, alternatives, report = filter_proposals([fragment, whole, duplicate, wrong_label])
    assert {c.component_id for c in kept} == {"whole", "wrong_label"}
    assert {c.component_id for c in alternatives} == {"fragment", "duplicate"}
    assert report["conflicts"]
    value = cfg(); value["food_labels"].append("tofu")
    with pytest.raises(ValueError, match="overlapping"): stable_initial_ids(kept, value)


def test_review_assigns_stable_ids_by_configured_semantics():
    rice = component("old_rice")
    broccoli = component("old_broccoli", "broccoli", (35, 8, 50, 25))
    accepted, mapping = stable_initial_ids([broccoli, rice], cfg())
    assert [(c.component_id, c.label) for c in accepted] == [("component_01", "rice"), ("component_02", "broccoli")]
    assert [row["source_id"] for row in mapping] == ["old_rice", "old_broccoli"]


def test_sam_timeline_backward_cache_and_correction_do_not_reinitialize(tmp_path):
    model, predictor = tracker()
    class Wrapper:
        backend = "sam2_video"
        tracker = model
        def initialize(self, frame, components): model.initialize(frame, components)
        def update(self, frame): return model.update(frame)
    timeline = SAM2TrackingTimeline(Source(), Wrapper(), TrialLogger(tmp_path, {}))
    timeline.initialize(Source().read(0), [component()])
    timeline.seek(4); timeline.seek(1); timeline.seek(3)
    assert predictor.state_count == 1
    timeline.initialize(Source().read(2), [component(box=(9, 9, 25, 25))])
    assert max(timeline.indices) == 2 and predictor.state_count == 1
    timeline.seek(5)
    assert predictor.state_count == 1 and set(timeline.indices) == set(range(6))


def test_tracking_only_ui_does_not_create_samples_and_supports_initial_label_review(tmp_path):
    from src.app import ResearchApplication
    from src.segmentation import DemoSegmenter
    from src.video_source import DemoVideoSource
    value = deepcopy(DEFAULTS); value["tracking"]["tracking_only"] = True
    value["meal_states"]["enabled"] = False; value["output_path"] = str(tmp_path)
    source = DemoVideoSource()
    app = ResearchApplication(value, source, DemoSegmenter(source))
    app.label_index = 1; app.handle_key(ord("y"))
    assert app.components[0].label == "rice"
    # Restore nonoverlapping original labels before accepting.
    app.components[0].label = "chicken"
    app.accept_components(); app.handle_key(32)
    assert app.sampler.samples == []
    assert "Tracking-only" in app.message
    app.close()


def test_output_video_and_cache_reuse_require_no_model(tmp_path):
    import json
    from src.continuous_tracking import run_continuous_tracking
    video = tmp_path/"input.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for _ in range(6): writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    initial = tmp_path/"initial"; initial.mkdir()
    cv2.imwrite(str(initial/"mask.png"), component().mask.astype(np.uint8)*255)
    (initial/"index.json").write_text(json.dumps({"instances": [{"component_id": "old_id", "label": "rice", "mask": "mask.png"}]}))
    value = cfg(); value["video"] = str(video)
    class Wrapper:
        backend = "sam2_video"
        def __init__(self, config, source, device):
            self.model = SAM2VideoTracker(config, source, predictor_factory=Predictor, state_initializer=lambda p: p.init_state())
        def initialize(self, frame, components): self.model.initialize(frame, components)
        def update(self, frame): return self.model.update(frame)
        def metadata(self): return self.model.metadata()
        def close(self): self.model.close()
    result = run_continuous_tracking(value, initial, tmp_path/"output", tracker_factory=Wrapper)
    assert result["processed_frames"] == 6 and Path(result["rendering"]["video"]).exists()
    assert result["state_frame_counts"]["component_01"]["TRACKING"] == 6
    def forbidden(*args): raise AssertionError("Do not initialize a model for cached rendering")
    reused = run_continuous_tracking(value, initial, tmp_path/"output", tracker_factory=forbidden)
    assert reused["processed_frames"] == 6 and reused["accuracy_metrics"] is None
    from src.tracking_review import reuse_identical_tracking
    copied = reuse_identical_tracking(value, initial, tmp_path/"output", tmp_path/"same_initialization")
    assert copied["initialization_bit_identical"] and not copied["new_tracking_inference_run"]
    cv2.imwrite(str(initial/"mask.png"), np.zeros((48, 64), np.uint8))
    with pytest.raises(ValueError): reuse_identical_tracking(value, initial, tmp_path/"output", tmp_path/"different")


def test_comparison_reuses_existing_movies(tmp_path):
    from tools.compare_tracking import compare_videos
    for name in ["old", "new"]:
        writer = cv2.VideoWriter(str(tmp_path/f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
        for _ in range(3): writer.write(np.zeros((48, 64, 3), np.uint8))
        writer.release()
    output = compare_videos(tmp_path/"old.mp4", tmp_path/"new.mp4", tmp_path/"comparison.mp4")
    cap = cv2.VideoCapture(output)
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 3
    cap.release()
