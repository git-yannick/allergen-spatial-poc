from src.mask_editor import MaskEditor
from tests.test_ui import make_app


def test_manual_replace_append_reject_and_id_retention(tmp_path):
    app = make_app(tmp_path)
    original_id = app.components[0].component_id
    app.handle_key(ord("c"))
    app.editor.vertices = [(10, 10), (30, 10), (30, 30), (10, 30)]
    app.handle_key(13)
    assert app.components[0].component_id == original_id
    assert app.components[0].mask[20, 20] and not app.components[0].mask[170, 190]
    app.handle_key(ord("b"))
    app.editor.vertices = [(100, 100), (120, 100), (120, 120)]
    app.handle_key(13)
    assert app.components[0].mask[105, 110] and app.components[0].mask[20, 20]
    app.handle_key(ord("n"))
    app.editor.vertices = [(200, 200), (210, 200), (210, 210)]
    app.handle_key(13)
    deleted_id = app.selected_id
    app.handle_key(ord("d"))
    app.handle_key(ord("n"))
    app.editor.vertices = [(200, 200), (210, 200), (210, 210)]
    app.handle_key(13)
    assert app.selected_id != deleted_id
    app.close()


def test_reinitialization_does_not_rewrite_sample_association(tmp_path):
    app = make_app(tmp_path)
    app.handle_key(ord("a"))
    app.position.set_position(190, 170)
    app.handle_key(32)
    event = app.sampler.pending
    app.seek(5)
    app.handle_key(ord("e"))
    app.handle_key(ord("c"))
    app.editor.vertices = [(1, 1), (10, 1), (10, 10)]
    app.handle_key(13)
    app.handle_key(ord("a"))
    app.handle_key(13)
    assert (event.x, event.y, event.food_component_id) == (190, 170, "component_01")
    assert event.status == "completed"
    app.close()
