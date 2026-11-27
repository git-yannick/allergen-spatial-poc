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
                 "max_dimension": None,
                 "sam2": {"size": "tiny", "checkpoint": None, "model_config": None,
                          "image_size": 1024, "precision": "float32", "compile_vos": False,
                          "offload_video_to_cpu": True, "offload_state_to_cpu": True,
                          "async_frame_loading": False, "mps_cache_gc_interval": 0,
                          "mps_cache_high_watermark": .75, "mps_attention_query_chunk_size": 0},
                 "diagnostics": {"min_area": 40, "min_confidence": .60, "max_area_ratio": 2.2,
                                 "max_centroid_jump": .10, "max_overlap": .35,
                                 "max_frame_fraction": .65, "max_initial_area_ratio": 4., "recovery_frames": 3,
                                 "max_area_loss_fraction": .20, "min_initial_area_fraction": .65,
                                 "min_fragment_area": 20, "max_fragments": 8,
                                 "max_fragment_loss_fraction": .20}},
    "change_detection": {"threshold": .12, "pixel_threshold": 25, "min_region_area": 20,
                         "blur_kernel": 3, "margin_pixels": 12, "unknown_radius": 40,
                         "align": True, "max_alignment_pixels": 30},
    "meal_states": {"enabled": True, "playback_tracking": False, "align": True, "max_alignment_pixels": 40,
                    "max_rotation_degrees": 4.0, "min_ecc": .65,
                    "min_match_score": .45, "max_centroid_distance": .18,
                    "match_margin": .12, "overlap_coverage": .35,
                    "split_coverage": .55, "change_threshold": .03,
                    "component_change_threshold": .08},
    "sampling": {"enabled": False, "association_strategy": "owned_change_v2",
                 "persistence_frames": 3, "persistence_fraction": .66,
                 "persistence_max_age_seconds": 1.5, "max_localized_fraction": .5,
                 "lab_threshold": 18., "intensity_threshold": 12., "edge_threshold": 30.,
                 "blur_kernel": 3, "morph_kernel": 3, "margin_pixels": 2, "boundary_pixels": 1,
                 "min_region_area": 20, "min_relative_area": .02, "ambiguity_ratio": .35,
                 "min_alignment_iou": .60, "min_ecc": .65, "max_rotation_degrees": 35.,
                 "max_alignment_fraction": .5, "motion_fraction": .025, "manual_radius": 5},
    "sensor": {"mode": "random", "seed": 7,
               "probabilities": {"NEGATIVE": .7, "POSITIVE": .25, "INVALID": .05},
               "sequences": {}, "exhausted_result": "INVALID"},
}


def merge(base, overrides, path=()):
    result = deepcopy(base)
    for key, value in overrides.items():
        if key not in base:
            if path == ('tracking', 'sam2') and key == 'memory_overrides':
                from .sam2_memory_experiments import validate_memory
                validate_memory(value)
                result[key] = deepcopy(value)
                continue
            raise ValueError(f"Unknown configuration key: {key}")
        result[key] = merge(base[key], value, path+(key,)) if isinstance(value, dict) and key not in {"sequences", "probabilities", "label_aliases"} else value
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
    sampling = config["sampling"]
    if sampling.get("association_strategy", "owned_change_v2") not in {"legacy", "owned_change_v2"}:
        raise ValueError("sampling.association_strategy must be legacy or owned_change_v2")
    for key in ("persistence_max_age_seconds", "max_localized_fraction"):
        value = sampling.get(key, DEFAULTS['sampling'][key])
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"sampling.{key} must be finite and positive")
    if sampling.get('max_localized_fraction', .5) > 1:
        raise ValueError('sampling.max_localized_fraction must be at most 1')
    if not isinstance(sampling["enabled"], bool):
        raise ValueError("sampling.enabled must be boolean")
    if sampling["enabled"] and config["meal_states"]["enabled"]:
        raise ValueError("Tracked sampling requires meal_states.enabled: false; endpoints use tracking masks")
    if sampling["enabled"] and not config["tracking"]["tracking_only"]:
        raise ValueError("Tracked sampling requires tracking.tracking_only: true to preserve the reviewed identity registry")
    for key in ("persistence_frames", "min_region_area", "manual_radius"):
        if type(sampling[key]) is not int or sampling[key] < 1:
            raise ValueError(f"sampling.{key} must be a positive integer")
    for key in ("blur_kernel", "morph_kernel"):
        if type(sampling[key]) is not int or sampling[key] < 1 or sampling[key] % 2 != 1:
            raise ValueError(f"sampling.{key} must be a positive odd integer")
    for key in ("margin_pixels", "boundary_pixels"):
        if type(sampling[key]) is not int or sampling[key] < 0:
            raise ValueError(f"sampling.{key} must be a nonnegative integer")
    for key in ("persistence_fraction", "min_relative_area", "ambiguity_ratio", "min_alignment_iou", "min_ecc", "max_alignment_fraction", "motion_fraction"):
        if not isinstance(sampling[key], (int, float)) or not math.isfinite(sampling[key]) or not 0 < sampling[key] <= 1:
            raise ValueError(f"sampling.{key} must be finite and in (0, 1]")
    for key in ("lab_threshold", "intensity_threshold", "edge_threshold", "max_rotation_degrees"):
        if not isinstance(sampling[key], (int, float)) or not math.isfinite(sampling[key]) or sampling[key] <= 0:
            raise ValueError(f"sampling.{key} must be finite and positive")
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
    sam2 = tracking["sam2"]
    for key in ("compile_vos", "offload_video_to_cpu", "offload_state_to_cpu", "async_frame_loading"):
        if not isinstance(sam2[key], bool):
            raise ValueError(f"tracking.sam2.{key} must be boolean")
    if sam2["precision"] not in {"float32", "float16", "bfloat16", "auto"}:
        raise ValueError("tracking.sam2.precision must be float32, float16, bfloat16, or auto")
    if type(sam2["image_size"]) is not int or not 256 <= sam2["image_size"] <= 1024 or sam2["image_size"] % 32:
        raise ValueError("tracking.sam2.image_size must be a multiple of 32 from 256 to 1024")
    if type(sam2["mps_cache_gc_interval"]) is not int or sam2["mps_cache_gc_interval"] < 0:
        raise ValueError("tracking.sam2.mps_cache_gc_interval must be a nonnegative integer")
    if type(sam2["mps_attention_query_chunk_size"]) is not int or sam2["mps_attention_query_chunk_size"] < 0:
        raise ValueError("tracking.sam2.mps_attention_query_chunk_size must be a nonnegative integer")
    if not isinstance(sam2["mps_cache_high_watermark"], (float, int)) or not 0 < sam2["mps_cache_high_watermark"] <= 1:
        raise ValueError("tracking.sam2.mps_cache_high_watermark must be in (0, 1]")
    if tracking["max_dimension"] is not None and (type(tracking["max_dimension"]) is not int or tracking["max_dimension"] < 64):
        raise ValueError("tracking.max_dimension must be null or an integer >= 64")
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
    for key in ("max_area_loss_fraction", "min_initial_area_fraction", "max_fragment_loss_fraction"):
        if not isinstance(diagnostics[key], (float, int)) or not math.isfinite(diagnostics[key]) or not 0 <= diagnostics[key] <= 1:
            raise ValueError(f"tracking.diagnostics.{key} must be finite and in [0, 1]")
    for key in ("min_fragment_area", "max_fragments"):
        if type(diagnostics[key]) is not int or diagnostics[key] < 1:
            raise ValueError(f"tracking.diagnostics.{key} must be a positive integer")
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
