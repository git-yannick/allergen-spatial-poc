from copy import deepcopy
from src.app import ResearchApplication, RIGHT_KEYS
from src.config import DEFAULTS
from src.segmentation import DemoSegmenter
from src.video_source import DemoVideoSource


def make_app(tmp_path, event_based=False):
    config = deepcopy(DEFAULTS)
    config["output_path"] = str(tmp_path)
    config["change_detection"]["align"] = False
    # Retain regression coverage of the original position/flow workflow.
    # New event-based UI behavior is exercised independently in test_meal_states.
    config["meal_states"]["enabled"] = event_based
    source = DemoVideoSource()
    return ResearchApplication(config, source, DemoSegmenter(source))


def test_ui_controls_sample_history_and_reset(tmp_path):
    app = make_app(tmp_path)
    assert app.review
    app.handle_key(ord("a"))
    assert not app.review and app.paused
    app.position.set_position(190, 170)
    app.handle_key(32)
    assert len(app.sampler.samples) == 1
    app.handle_key(next(iter(RIGHT_KEYS)))
    assert app.frame.index == 1
    app.handle_key(13)
    assert app.sampler.samples[0].status == "completed"
    assert app.render().shape == (780, 1260, 3)
    first_path = app.logger.path
    app.handle_key(ord("r"))
    assert app.logger.path != first_path and not app.sampler.samples
    assert app.frame.index == 0 and app.review
    app.handle_key(ord("q"))
    assert not app.running
    app.close()


def test_letterbox_mapping_excludes_panel(tmp_path):
    app = make_app(tmp_path)
    app.render()
    left, top, width, height = app.ui.image_rect
    assert app.ui.image_position(left, top) == (0, 0)
    assert app.ui.image_position(1000, 200) is None
    assert app.ui.image_position(left, top-1) is None
    app.close()


def test_unbounded_source_port_without_camera_hardware(tmp_path):
    import pytest
    base = DemoVideoSource()

    class BufferedSourceStub:
        fps = base.fps
        frame_count = None
        supports_seeking = False

        def read(self, index):
            return base.read(index)

        def close(self):
            pass

    config = deepcopy(DEFAULTS)
    config["output_path"] = str(tmp_path)
    app = ResearchApplication(config, BufferedSourceStub(), DemoSegmenter(base))
    app.accept_components()
    app.seek(2)
    assert "unbounded" in app.panel_lines()[1]
    with pytest.raises(ValueError, match="backward"):
        app.seek(1)
    app.close()
