"""Explicit frame-pair validation. No trajectory processing, search, or optical flow."""
from pathlib import Path
import json
import yaml
from .data_logger import TrialLogger
from .meal_sampling import MealStateSampleController
from .meal_visualization import export_event
from .sampling import MousePositionProvider
from .sensor_simulation import ConfigurableSensorSimulator


def load_events(path):
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict) or set(data) != {"sample_events"}:
        raise ValueError("Events file must contain only a sample_events list")
    events = data["sample_events"]
    if not isinstance(events, list) or not events:
        raise ValueError("sample_events must be a nonempty list of explicit before_frame/after_frame pairs")
    for index, event in enumerate(events, 1):
        if not isinstance(event, dict) or set(event) != {"before_frame", "after_frame"}:
            raise ValueError(f"Event {index} must contain exactly before_frame and after_frame")
        before, after = event["before_frame"], event["after_frame"]
        if type(before) is not int or type(after) is not int or before < 0 or after <= before:
            raise ValueError(f"Event {index} needs integer indices 0 <= before_frame < after_frame")
    return events


def validate_pairs(config, events, source, inference, output):
    for event in events:
        if not 0 <= event["before_frame"] < event["after_frame"] < source.frame_count:
            raise ValueError(f"Explicit pair is outside the video: {event}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    logger = TrialLogger(output/"trials", config)
    requested, inference_records, exported = [], [], []
    def segment(frame):
        components, info = inference.predict(frame.image, config["food_labels"])
        inference_records.append({"frame_index": frame.index, **info})
        return components, {"source": "fresh_frame_prediction_or_matching_semantic_cache", **info}
    controller = MealStateSampleController(MousePositionProvider(), ConfigurableSensorSimulator(config["sensor"]),
                                           logger, segment, config)
    try:
        for number, event in enumerate(events, 1):
            requested.append(event["before_frame"])
            before = source.read(event["before_frame"])
            controller.start(before)
            before_state = controller.before_state
            requested.append(event["after_frame"])
            after = source.read(event["after_frame"])
            sample = controller.confirm(after)
            directory = output/f"event_{number:03d}"
            export_event(directory, before, after, before_state, controller.current_state, controller.last_comparison, sample)
            exported.append({"event": number, **event, "directory": str(directory.resolve()),
                             "origin_status": sample.ambiguity_state, "label": sample.food_component_label,
                             "change_score": sample.change_score})
            summary = {"status": "ok", "events": exported, "explicit_pairs": events,
                       "source_read_requests": requested, "processed_frame_indices": sorted(set(requested)),
                       "frames_analyzed": len(set(requested)), "nearby_frames_inspected": 0,
                       "optical_flow_run": False, "full_video_scan": False,
                       "segmentation": inference_records, "trial_directory": str(logger.path.resolve()),
                       "notice": "Only supplied endpoints analyzed. These explicit validation events have simulated sensor results; no automatic sample detection or allergen inference."}
            (output/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
        logger.close("explicit_pairs_completed")
        return summary
    except BaseException:
        controller.abort_pending("Explicit-pair validation failed/interrupted")
        logger.close("failed")
        raise
