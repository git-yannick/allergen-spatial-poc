from copy import deepcopy
from pathlib import Path
import math
import yaml
from ..config import load_config as load_app_config
from .common import BenchmarkError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/benchmark.yaml"


def load_benchmark_config(path=None):
    path = Path(path or DEFAULT_CONFIG).resolve()
    defaults = yaml.safe_load(DEFAULT_CONFIG.read_text())
    raw = yaml.safe_load(path.read_text()) or {}
    config = deepcopy(defaults)
    if not isinstance(raw, dict) or set(raw)-set(defaults):
        raise BenchmarkError("Benchmark configuration must contain dataset, synthetic_video, benchmark, and inference sections.")
    for section, values in raw.items():
        if not isinstance(values, dict) or set(values)-set(defaults[section]):
            raise BenchmarkError(f"Unknown configuration keys in {section}")
        config[section].update(values)
    # Defaults are project-relative; overrides are relative to their own YAML file.
    for section, keys in {"dataset": ["root", "cache_dir", "benchseg_root"],
                          "benchmark": ["output_dir", "cache_dir"], "inference": ["app_config"]}.items():
        for key in keys:
            value = config[section][key]
            if value is not None:
                base = path.parent if key in raw.get(section, {}) else DEFAULT_CONFIG.parent
                config[section][key] = str((base / value).resolve())
    validate(config)
    return config


def validate(config):
    d, v, b = config["dataset"], config["synthetic_video"], config["benchmark"]
    if d["name"] not in {"foodseg103", "benchseg"}:
        raise BenchmarkError("dataset must be foodseg103 or benchseg")
    for key in ("num_cases", "min_classes", "scan_limit", "max_dimension"):
        if not isinstance(d[key], int) or d[key] < 1:
            raise BenchmarkError(f"dataset.{key} must be a positive integer")
    if not math.isfinite(v["fps"]) or v["fps"] <= 0 or not math.isfinite(v["duration_seconds"]) or v["duration_seconds"] <= 0:
        raise BenchmarkError("Video FPS and duration must be positive")
    if not set(v["variants"]) <= {"static", "pan", "zoom", "rotation", "occlusion"}:
        raise BenchmarkError("Unknown synthetic video variant")
    if not 0 <= v["pan_fraction"] <= .25 or not 1 <= v["zoom_factor"] <= 1.5 or not 0 <= v["rotation_degrees"] <= 30 or not 0 < v["occlusion_fraction"] < 1:
        raise BenchmarkError("Synthetic transformations exceed supported mild bounds")
    if b["frame_stride"] < 1 or b["max_frames"] < 1 or b["max_failure_frames"] < 0 or not 0 <= b["failure_iou"] <= 1:
        raise BenchmarkError("Invalid benchmark frame/failure settings")
    if config["inference"]["device"] not in {"auto", "cpu", "cuda", "mps"}:
        raise BenchmarkError("Invalid inference device")


def application_config(config):
    app = load_app_config(config["inference"]["app_config"])
    if not config["inference"]["app_config"]:
        app["model"]["cache_dir"] = str(PROJECT_ROOT / ".cache/huggingface")
    app["device"] = config["inference"]["device"]
    if app["model"]["backend"] != "grounded_sam2":
        raise BenchmarkError("Benchmarks require the existing grounded_sam2 backend; manual/demo masks are not predictions.")
    return app
