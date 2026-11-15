from copy import deepcopy
from pathlib import Path
import math
import yaml


DEFAULTS = {
    "video": None, "food_labels": ["chicken", "rice", "broccoli"],
    "device": "auto", "output_path": "outputs", "sequence_fps": 25.0,
    "model": {"backend": "grounded_sam2", "detector": "IDEA-Research/grounding-dino-tiny",
              "segmenter": "facebook/sam2.1-hiera-tiny", "detector_revision": "a2bb814dd30d776dcf7e30523b00659f4f141c71",
              "segmenter_revision": "de431c4043854a71d8101e17995dfe596bf101a5", "cache_dir": ".cache/huggingface",
              "local_files_only": False, "box_threshold": .30, "text_threshold": .25,
              "min_mask_area": 80, "nms_iou": .5},
    "tracking": {"backend": "optical_flow", "fallback_backend": None, "tracking_only": False,
                 "label_aliases": {}, "filter_proposals": False,
                 "min_points": 6, "confidence_threshold": .5, "max_motion_pixels": 60,
                 "sam2": {"size": "tiny", "checkpoint": None, "model_config": None,
                          "offload_state_to_cpu": True},
                 "diagnostics": {"min_area": 40, "min_confidence": .60, "max_area_ratio": 2.2,
                                 "max_centroid_jump": .10, "max_overlap": .35,
                                 "max_frame_fraction": .65, "max_initial_area_ratio": 4., "recovery_frames": 3}},
    "change_detection": {"threshold": .12, "pixel_threshold": 25, "min_region_area": 20,
                         "blur_kernel": 3, "margin_pixels": 12, "unknown_radius": 40,
                         "align": True, "max_alignment_pixels": 30},
    "meal_states": {"enabled": True, "playback_tracking": False, "align": True, "max_alignment_pixels": 40,
                    "max_rotation_degrees": 4.0, "min_ecc": .65,
                    "min_match_score": .45, "max_centroid_distance": .18,
                    "match_margin": .12, "overlap_coverage": .35,
                    "split_coverage": .55, "change_threshold": .03,
                    "component_change_threshold": .08},
    "sensor": {"mode": "random", "seed": 7,
               "probabilities": {"NEGATIVE": .7, "POSITIVE": .25, "INVALID": .05},
               "sequences": {}, "exhausted_result": "INVALID"},
}


def merge(base, overrides):
    result = deepcopy(base)
    for key, value in overrides.items():
        if key not in base:
            raise ValueError(f"Unknown configuration key: {key}")
        result[key] = merge(base[key], value) if isinstance(value, dict) and key not in {"sequences", "probabilities", "label_aliases"} else value
    return result


def load_config(path=None):
    base = Path(path).resolve().parent if path else Path.cwd()
    raw = yaml.safe_load(Path(path).read_text()) if path else {}
    if not isinstance(raw or {}, dict):
        raise ValueError("Configuration must be a YAML/JSON mapping")
    config = merge(DEFAULTS, raw or {})
    for key in ("video", "output_path"):
        if config[key]:
            config[key] = str((base / config[key]).resolve())
    config["model"]["cache_dir"] = str((base / config["model"]["cache_dir"]).resolve())
    if config["tracking"]["sam2"]["checkpoint"]:
        config["tracking"]["sam2"]["checkpoint"] = str((base / config["tracking"]["sam2"]["checkpoint"]).resolve())
    validate(config)
    return config


def validate(config):
    labels = config["food_labels"]
    if not isinstance(labels, list) or not labels or any(not isinstance(s, str) or not s.strip() for s in labels):
        raise ValueError("food_labels must contain non-empty strings")
    if len(set(s.casefold().strip() for s in labels)) != len(labels):
        raise ValueError("food_labels must be unique")
    if config["device"] not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("device must be auto, cpu, cuda, or mps")
    if config["model"]["backend"] not in {"grounded_sam2", "manual", "demo"}:
        raise ValueError("Unknown segmentation backend")
    for key in ("box_threshold", "text_threshold", "nms_iou"):
        if not 0 <= config["model"][key] <= 1:
            raise ValueError(f"model.{key} must be between 0 and 1")
    if config["model"]["min_mask_area"] < 1:
        raise ValueError("model.min_mask_area must be positive")
    tracking = config["tracking"]
    if tracking["backend"] not in {"sam2_video", "optical_flow"}:
        raise ValueError("tracking.backend must be sam2_video or optical_flow")
    if tracking["fallback_backend"] not in {None, "optical_flow"}:
        raise ValueError("tracking.fallback_backend must be null or optical_flow")
    if tracking["sam2"]["size"] not in {"tiny", "small", "base_plus", "large"}:
        raise ValueError("tracking.sam2.size must be tiny, small, base_plus, or large")
    for key in ("tracking_only", "filter_proposals"):
        if not isinstance(tracking[key], bool):
            raise ValueError(f"tracking.{key} must be boolean")
    if not isinstance(tracking["label_aliases"], dict) or any(not isinstance(k, str) or not isinstance(v, str) or not v.strip() for k, v in tracking["label_aliases"].items()):
        raise ValueError("tracking.label_aliases must map strings to nonempty labels")
    diagnostics = tracking["diagnostics"]
    if type(diagnostics["recovery_frames"]) is not int or diagnostics["recovery_frames"] < 1:
        raise ValueError("tracking.diagnostics.recovery_frames must be a positive integer")
    for key in ("min_confidence", "max_centroid_jump", "max_overlap", "max_frame_fraction"):
        if not isinstance(diagnostics[key], (int, float)) or not math.isfinite(diagnostics[key]) or not 0 <= diagnostics[key] <= 1:
            raise ValueError(f"tracking.diagnostics.{key} must be finite and in [0, 1]")
    for key in ("min_area", "max_area_ratio", "max_initial_area_ratio"):
        if not isinstance(diagnostics[key], (int, float)) or not math.isfinite(diagnostics[key]) or diagnostics[key] <= 0:
            raise ValueError(f"tracking.diagnostics.{key} must be finite and positive")
    if tracking["min_points"] < 3 or not 0 <= tracking["confidence_threshold"] <= 1 or tracking["max_motion_pixels"] <= 0:
        raise ValueError("Invalid tracking parameters")
    if not math.isfinite(config["sequence_fps"]) or config["sequence_fps"] <= 0:
        raise ValueError("sequence_fps must be positive")
    change = config["change_detection"]
    if not 0 <= change["threshold"] <= 1 or not 0 <= change["pixel_threshold"] <= 255:
        raise ValueError("Invalid change threshold")
    if change["blur_kernel"] < 1 or change["blur_kernel"] % 2 != 1:
        raise ValueError("blur_kernel must be a positive odd integer")
    for key in ("min_region_area", "margin_pixels", "unknown_radius", "max_alignment_pixels"):
        if change[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    meal = config["meal_states"]
    for key in ("enabled", "playback_tracking", "align"):
        if not isinstance(meal[key], bool):
            raise ValueError(f"meal_states.{key} must be boolean")
    for key in ("min_ecc", "min_match_score", "max_centroid_distance", "match_margin",
                "overlap_coverage", "split_coverage", "change_threshold", "component_change_threshold"):
        if not isinstance(meal[key], (int, float)) or not math.isfinite(meal[key]) or not 0 <= meal[key] <= 1:
            raise ValueError(f"meal_states.{key} must be finite and between 0 and 1")
    for key in ("max_alignment_pixels", "max_rotation_degrees"):
        if not isinstance(meal[key], (int, float)) or not math.isfinite(meal[key]) or meal[key] < 0:
            raise ValueError(f"meal_states.{key} must be finite and nonnegative")
