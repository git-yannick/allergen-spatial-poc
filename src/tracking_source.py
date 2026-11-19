"""Bounded source view for a tracking frame range and optional input resize."""
from collections import OrderedDict
from threading import RLock

import cv2

from .models import Frame
from .video_source import FileVideoSource


class TrackingSource:
    supports_seeking = True

    def __init__(self, path, sequence_fps=25., start_frame=0, max_frames=None, max_dimension=None):
        self.raw = FileVideoSource(path, sequence_fps, validate_first_frame=False)
        self.path, self.fps = self.raw.path, self.raw.fps
        if type(start_frame) is not int or not 0 <= start_frame < self.raw.frame_count:
            self.raw.close()
            raise ValueError("--start-frame must be inside the source video")
        if max_frames is not None and (type(max_frames) is not int or max_frames < 1):
            self.raw.close()
            raise ValueError("--max-frames must be positive")
        self.frame_offset = start_frame
        self.frame_count = min(self.raw.frame_count-start_frame, max_frames or self.raw.frame_count)
        self.max_dimension = max_dimension
        self.cache = OrderedDict()
        self.lock = RLock()
        self.native_shape = self.output_shape = None

    def native_frame(self, index):
        if not 0 <= index < self.frame_count:
            raise IndexError(index)
        with self.lock:
            return self.raw.read(index+self.frame_offset)

    def read(self, index):
        with self.lock:
            if index in self.cache:
                self.cache.move_to_end(index)
                return self.cache[index]
            frame = self.native_frame(index)
            self.native_shape = frame.image.shape[:2]
            image = frame.image
            if self.max_dimension and max(image.shape[:2]) > self.max_dimension:
                scale = self.max_dimension/max(image.shape[:2])
                image = cv2.resize(image, (max(1, round(image.shape[1]*scale)), max(1, round(image.shape[0]*scale))),
                                   interpolation=cv2.INTER_AREA)
            self.output_shape = image.shape[:2]
            result = Frame(image, index, frame.timestamp)
            self.cache[index] = result
            while len(self.cache) > 2:
                self.cache.popitem(last=False)
            return result

    def scale_mask(self, mask):
        if mask.shape != self.native_shape:
            raise ValueError("Initialization/correction mask must use original source coordinates")
        if mask.shape == self.output_shape:
            return mask.astype(bool)
        return cv2.resize(mask.astype("uint8"), (self.output_shape[1], self.output_shape[0]),
                          interpolation=cv2.INTER_NEAREST).astype(bool)

    def scale_points(self, points):
        import numpy as np
        result = np.asarray(points, dtype="float32").copy()
        if result.ndim != 2 or result.shape[1] != 2 or not np.isfinite(result).all():
            raise ValueError("Correction points must be finite Nx2 original-image coordinates")
        height, width = self.native_shape
        if (result < 0).any() or (result[:, 0] >= width).any() or (result[:, 1] >= height).any():
            raise ValueError("Correction point lies outside the original source image")
        result *= [self.output_shape[1]/width, self.output_shape[0]/height]
        return result

    def close(self):
        with self.lock:
            self.cache.clear()
            self.raw.close()
