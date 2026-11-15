"""Deterministic local transforms; no image generation or manipulation semantics."""
from pathlib import Path
import shutil
import cv2
import numpy as np
from .common import BenchmarkError, file_hash, load_image, read_json, write_json


def video_spec(image, settings, variant="static"):
    h, w = image.shape[:2]
    return {"version": 1, "generator_hash": file_hash(__file__), "variant": variant, "fps": settings["fps"],
            "frame_count": max(1, round(settings["fps"]*settings["duration_seconds"])),
            "source_size": [w, h], "frame_size": [w+w%2, h+h%2],
            "pan_fraction": settings["pan_fraction"], "zoom_factor": settings["zoom_factor"],
            "rotation_degrees": settings["rotation_degrees"], "occlusion_fraction": settings["occlusion_fraction"],
            "notice": "Deterministic synthetic stress test, not real food manipulation; video padded bottom/right to even dimensions."}


def frame_transform(spec, index):
    if not 0 <= index < spec["frame_count"]:
        raise BenchmarkError("Synthetic frame index outside transformation metadata")
    progress = index/max(1, spec["frame_count"]-1)
    width, height = spec["source_size"]
    variant = spec["variant"]
    transform = np.float32([[1, 0, 0], [0, 1, 0]])
    rectangle = None
    if variant == "pan":
        transform[:, 2] = [progress*width*spec["pan_fraction"], progress*height*spec["pan_fraction"]*.5]
    elif variant in {"zoom", "rotation"}:
        angle = progress*spec["rotation_degrees"] if variant == "rotation" else 0
        scale = 1+progress*(spec["zoom_factor"]-1) if variant == "zoom" else 1
        transform = cv2.getRotationMatrix2D((width/2, height/2), angle, scale).astype(np.float32)
    elif variant == "occlusion":
        # Clean endpoints; a neutral rectangle traverses the image during the middle 60%.
        if .2 < progress < .8:
            side = max(1, round(min(width, height)*spec["occlusion_fraction"]))
            x = round((progress-.2)/.6*(width+side))-side
            y = max(0, height//2-side//2)
            rectangle = (max(0, x), y, min(width, x+side), min(height, y+side))
    elif variant != "static":
        raise BenchmarkError(f"Unsupported video variant: {variant}")
    return transform, rectangle


def render_frame(image, spec, index):
    transform, rectangle = frame_transform(spec, index)
    frame = cv2.warpAffine(image, transform, tuple(spec["frame_size"]), flags=cv2.INTER_LINEAR)
    if rectangle:
        x1, y1, x2, y2 = rectangle
        frame[y1:y2, x1:x2] = 128
    return frame


def transform_annotation(mask, valid, spec, index):
    transform, rectangle = frame_transform(spec, index)
    size = tuple(spec["frame_size"])
    transformed = cv2.warpAffine(mask, transform, size, flags=cv2.INTER_NEAREST, borderValue=255)
    visible = cv2.warpAffine(valid.astype(np.uint8), transform, size, flags=cv2.INTER_NEAREST).astype(bool)
    if rectangle:
        x1, y1, x2, y2 = rectangle
        visible[y1:y2, x1:x2] = False
    return transformed, visible


def create_video(image, path, spec):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem+".tmp.mp4")
    writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), spec["fps"], tuple(spec["frame_size"]))
    if not writer.isOpened():
        raise BenchmarkError("MP4 encoding unavailable. Install opencv-python with MP4 support; do not use a codec-less custom build.")
    try:
        for index in range(spec["frame_count"]):
            writer.write(render_frame(image, spec, index))
    finally:
        writer.release()
    capture = cv2.VideoCapture(str(temp))
    try:
        if not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != spec["frame_count"]:
            raise BenchmarkError(f"MP4 write/decode validation failed for {path}. Check codecs and disk space.")
    finally:
        capture.release()
    temp.replace(path)


def prepare_videos(root, manifest, settings, force=False):
    root = Path(root)
    variants = list(dict.fromkeys(["static"] + (settings["variants"] if settings["enabled"] else [])))
    for entry in manifest["cases"]:
        directory = root / entry["directory"]
        image = load_image(directory / "source.jpg")
        metadata_path = directory / "transformations.json"
        previous = read_json(metadata_path) if metadata_path.exists() else {}
        metadata = {}
        for variant in variants:
            spec = video_spec(image, settings, variant)
            path = directory / ("input.mp4" if variant == "static" else f"{variant}.mp4")
            if force or previous.get(variant) != spec or not path.exists():
                create_video(image, path, spec)
            metadata[variant] = spec
        if settings["enabled"]:
            shutil.copyfile(directory / "input.mp4", directory / "static.mp4")
        write_json(metadata_path, metadata)
