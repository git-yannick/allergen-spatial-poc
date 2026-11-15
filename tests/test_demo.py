import json
from src.demo import run_scripted_demo
from tests.test_ui import make_app


def test_scripted_pipeline_exports_complete_trial(tmp_path):
    app = make_app(tmp_path)
    run_scripted_demo(app)
    path = app.logger.path
    app.close("demo_completed")
    trial = json.loads((path / "trial.json").read_text())
    assert trial["status"] == "demo_completed"
    assert len(trial["samples"]) == 3
    for sample in trial["samples"]:
        assert sample["status"] == "completed"
        for key in ("before_frame_reference", "after_frame_reference", "before_mask_reference",
                    "after_mask_reference", "changed_region_mask_reference"):
            assert (path / sample[key]).is_file()
    assert (path / "samples.csv").is_file()
    assert (path / "change_preview.png").is_file()
