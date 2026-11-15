from contextlib import contextmanager
from importlib import metadata
import hashlib
import json
import logging
import os
from pathlib import Path
import cv2


class BenchmarkError(Exception):
    """Expected setup/data errors presented without an opaque CLI traceback."""


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            result.update(chunk)
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    os.replace(temp, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise BenchmarkError(f"Cannot write image: {path}. Check output permissions and disk space.")


def load_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise BenchmarkError(f"Missing or corrupt image: {path}. Re-run data preparation.")
    return image


def package_versions():
    result = {}
    for name in ("torch", "torchvision", "transformers", "numpy", "opencv-python", "datasets", "pyarrow", "Pillow"):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


@contextmanager
def case_log(path):
    handler = logging.FileHandler(path, mode="w")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        yield
    finally:
        root.removeHandler(handler)
        handler.close()
