"""Explicit scripted actions for synthetic integration validation only."""


def run_scripted_demo(app):
    app.logger.event("scripted_synthetic_demo", notice="Script explicitly issues SPACE/ENTER; no automatic sample inference")
    app.handle_key(ord("a"))
    app.seek(20)
    app.position.set_position(200, 170)
    app.handle_key(32)
    app.seek(25)
    app.handle_key(13)
    app.seek(30)
    app.handle_key(32)
    app.seek(60)
    # Emulate a researcher correcting the after mask after an occlusion.
    if not app.config["meal_states"]["enabled"]:
        app.begin_review()
        app.components[0].mask = app.source.masks(60)[0]
        app.components[0].provenance = "synthetic_scripted_manual_correction"
        app.logger.event("demo_scripted_mask_correction", component_id=app.components[0].component_id,
                         frame_index=60, notice="Uses synthetic fixture; not a tracking prediction")
        app.accept_components()
    app.handle_key(13)
    app.logger.save_image("change_preview.png", app.render())
    app.seek(70)
    app.position.set_position(15, 15)
    app.handle_key(32)
    app.seek(71)
    app.handle_key(13)
    assert len(app.sampler.samples) == 3
    assert all(sample.status == "completed" for sample in app.sampler.samples)
    assert not app.sampler.samples[0].change_detected
    assert app.sampler.samples[1].change_detected
    assert app.sampler.samples[2].food_component_id == "UNKNOWN"
    for sample in app.sampler.samples:
        print(f"Sample {sample.sample_id}: {sample.food_component_label}, simulated {sample.sensor_result}, "
              f"visual change={sample.change_detected}, score={sample.change_score:.3f}")
