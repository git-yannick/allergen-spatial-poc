from pathlib import Path
import re
import cv2
import numpy as np
from .models import Frame


def natural_key(path):
    return [int(p) if p.isdigit() else p.casefold() for p in re.split(r"(\d+)", path.name)]


class FileVideoSource:
    """Random-access MP4/other OpenCV video, still image, or naturally sorted image directory."""
    supports_seeking = True

    @classmethod
    def from_image_paths(cls, paths, sequence_fps=25):
        """Read an explicit ordered subset using the same decoder and shape validation."""
        paths = [Path(path).resolve() for path in paths]
        if not paths:
            raise ValueError("Image sequence is empty")
        source = cls(paths[0], sequence_fps)
        source.files = paths
        source.frame_count = len(paths)
        return source
    def __init__(self, path, sequence_fps=25, validate_first_frame=True):
        self.path = Path(path).resolve()
        self.capture = None
        self.files = []
        if self.path.is_dir():
            self.files = sorted((p for p in self.path.iterdir() if p.suffix.lower() in
                                 {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}), key=natural_key)
            if not self.files:
                raise ValueError(f"No images in {self.path}")
        elif self.path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
            self.files = [self.path]
        else:
            self.capture = cv2.VideoCapture(str(self.path))
            if not self.capture.isOpened():
                self.close()
                raise ValueError(f"Cannot open video: {self.path}")
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS)) if self.capture else float(sequence_fps)
        if not np.isfinite(self.fps) or self.fps <= 0:
            self.fps = float(sequence_fps)
        self.frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT)) if self.capture else len(self.files)
        if self.frame_count < 1:
            self.close()
            raise ValueError("Source has no readable frames")
        if validate_first_frame:
            self.shape = self.read(0).image.shape

    def read(self, index):
        if not 0 <= index < self.frame_count:
            raise IndexError(f"Frame {index} outside source")
        if self.capture:
            # Explicit seeks are essential when replaying tracking after backward steps.
            if int(self.capture.get(cv2.CAP_PROP_POS_FRAMES)) != index:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = self.capture.read()
            if not ok:
                raise OSError(f"Could not decode frame {index}")
        else:
            image = cv2.imread(str(self.files[index]))
            if image is None:
                raise OSError(f"Could not read {self.files[index]}")
        if hasattr(self, "shape") and image.shape != self.shape:
            raise ValueError("All source frames must have the same dimensions")
        self.shape = image.shape
        return Frame(image, index, index / self.fps)

    def close(self):
        if self.capture is not None:
            self.capture.release()


class DemoVideoSource:
    """Deterministic textured shapes; labels are fixtures, never model predictions."""
    fps = 20.0
    frame_count = 100
    supports_seeking = True

    def __init__(self):
        rng = np.random.default_rng(14)
        self.texture = rng.integers(-25, 26, (420, 640, 1), dtype=np.int16)
        self.shape = (420, 640, 3)

    def masks(self, index):
        masks = []
        for center, axes in [((190, 170), (78, 56)), ((370, 170), (70, 66)), ((320, 300), (65, 40))]:
            mask = np.zeros(self.shape[:2], np.uint8)
            dx = min(index, 30) // 3 if len(masks) == 0 else 0
            cv2.ellipse(mask, (center[0] + dx, center[1]), axes, 0, 0, 360, 1, -1)
            if len(masks) == 0 and index >= 50:
                cv2.rectangle(mask, (175 + dx, 135), (225 + dx, 205), 0, -1)
            masks.append(mask.astype(bool))
        return masks

    def read(self, index):
        if not 0 <= index < self.frame_count:
            raise IndexError(index)
        image = np.full(self.shape, (44, 39, 34), np.uint8)
        cv2.ellipse(image, (320, 215), (282, 190), 0, 0, 360, (220, 224, 226), -1)
        for mask, color in zip(self.masks(index), [(65, 137, 202), (190, 210, 221), (58, 143, 58)]):
            colored = np.clip(np.array(color, dtype=np.int16) + self.texture, 0, 255).astype(np.uint8)
            image[mask] = colored[mask]
        # Visible occlusion deliberately exists only between clean endpoints.
        if 34 <= index <= 44:
            cv2.rectangle(image, (150, 40), (230, 190), (120, 165, 205), -1)
        return Frame(image, index, index / self.fps)

    def close(self):
        pass
