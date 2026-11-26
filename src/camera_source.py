"""Generic OpenCV camera capture with a single immutable latest-frame slot.

Only the capture thread touches VideoCapture. No inference or disk I/O runs here.
Frame.timestamp is elapsed monotonic capture time, never frame_index / nominal FPS.
"""
from collections import deque
from dataclasses import dataclass
import threading
import time

import cv2
import numpy as np

from .models import Frame


@dataclass(frozen=True)
class CameraFrame:
    frame: Frame
    captured_monotonic: float
    captured_wall_time: float

    def metadata(self):
        return dict(frame_id=self.frame.index, source_seconds=self.frame.timestamp,
                    capture_monotonic=self.captured_monotonic,
                    capture_wall_time=self.captured_wall_time)


class LatestFrameBuffer:
    """One slot, shared by independent consumers. Reading never removes a frame."""
    def __init__(self):
        self.condition = threading.Condition()
        self.value = None

    def put(self, value):
        with self.condition:
            self.value = value
            self.condition.notify_all()

    def latest(self):
        with self.condition:
            return self.value

    def wait_after(self, index, timeout=.1):
        with self.condition:
            self.condition.wait_for(lambda: self.value is not None and self.value.frame.index > index, timeout)
            return self.value if self.value is not None and self.value.frame.index > index else None


class CameraSource:
    supports_seeking = False
    frame_offset = 0

    def __init__(self, settings=None, capture_factory=None):
        self.settings = dict(settings or {})
        self.index = self.settings.get('index', 0)
        if type(self.index) is not int or self.index < 0:
            raise ValueError('Camera index must be a nonnegative integer')
        for name in ('width', 'height', 'fps', 'max_dimension', 'failure_limit', 'startup_timeout', 'frame_timeout'):
            if name in self.settings and (isinstance(self.settings[name], bool) or
                    not isinstance(self.settings[name], (int, float)) or not np.isfinite(self.settings[name]) or self.settings[name] <= 0):
                raise ValueError(f'camera.{name} must be positive')
        for name in ('width', 'height', 'max_dimension', 'failure_limit'):
            if name in self.settings and type(self.settings[name]) is not int:
                raise ValueError(f'camera.{name} must be an integer')
        self.capture_factory = capture_factory or cv2.VideoCapture
        self.buffer = LatestFrameBuffer()
        self.stop_event = threading.Event()
        self.opened_event = threading.Event()
        self.thread = None
        self.lock = threading.Lock()
        self.error = ''
        self.connected = False
        self.sequence = -1
        self.epoch = None
        self.geometry = None
        self.native_shape = None
        self.times = deque(maxlen=120)
        self.read_failures = 0
        self.frames_captured = 0
        self.backend = None
        self.properties = {}
        self.nominal_fps = float(self.settings.get('fps', 30))
        self.path = f'webcam://{self.index}'

    def start(self, timeout=None):
        if self.thread and self.thread.is_alive():
            if self.stop_event.is_set():
                raise RuntimeError('Previous camera read has not stopped; restart the camera process')
            return self
        self.stop_event.clear()
        self.opened_event.clear()
        with self.lock:
            self.error = ''
        previous = self.latest()
        after = previous.frame.index if previous else -1
        self.thread = threading.Thread(target=self._capture, name=f'camera-{self.index}', daemon=True)
        self.thread.start()
        deadline = time.monotonic() + (timeout or self.settings.get('startup_timeout', 8.))
        while time.monotonic() < deadline:
            packet = self.buffer.wait_after(after, min(.1, max(0., deadline-time.monotonic())))
            if packet is not None and self.connected:
                return self
            if self.opened_event.is_set() and self.error:
                self.close()
                raise OSError(self.error)
        self.stop_event.set()
        raise OSError('Camera startup timed out. Check macOS Camera permission and whether another app owns the camera')

    def _properties(self, capture):
        names = {'width': cv2.CAP_PROP_FRAME_WIDTH, 'height': cv2.CAP_PROP_FRAME_HEIGHT,
                 'fps': cv2.CAP_PROP_FPS, 'autofocus': cv2.CAP_PROP_AUTOFOCUS,
                 'exposure': cv2.CAP_PROP_EXPOSURE, 'white_balance': cv2.CAP_PROP_WB_TEMPERATURE,
                 'auto_white_balance': cv2.CAP_PROP_AUTO_WB}
        for name, prop in names.items():
            requested = self.settings.get(name)
            accepted, note = None, ''
            if requested is not None:
                try:
                    accepted = bool(capture.set(prop, float(requested)))
                except (cv2.error, ValueError, TypeError) as exc:
                    accepted, note = False, str(exc)
            try:
                actual = float(capture.get(prop))
                if not np.isfinite(actual): actual = None
            except cv2.error:
                actual = None
            self.properties[name] = dict(requested=requested, set_returned=accepted,
                                         reported=actual, note=note,
                                         notice='Backend reports may be zero/unsupported; set success does not prove hardware applied a control')
        reported = self.properties['fps']['reported']
        if reported and reported > 0: self.nominal_fps = reported

    def _capture(self):
        capture = None
        try:
            capture = self.capture_factory(self.index)
            if not capture.isOpened():
                raise OSError(f'Cannot open camera index {self.index}; check device and macOS Camera permission')
            try: self.backend = capture.getBackendName()
            except (cv2.error, AttributeError): self.backend = 'unknown'
            self._properties(capture)
            failures = 0
            self.opened_event.set()
            while not self.stop_event.is_set():
                ok, image = capture.read()
                captured, wall = time.monotonic(), time.time()
                if not ok or image is None:
                    failures += 1
                    with self.lock: self.read_failures += 1
                    if failures >= self.settings.get('failure_limit', 10):
                        raise OSError('Camera disconnected or repeatedly failed to read. Reopen the camera after checking its connection')
                    self.stop_event.wait(.03)
                    continue
                failures = 0
                if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                    raise OSError('Camera did not return a uint8 BGR frame')
                self.native_shape = image.shape[:2]
                limit = self.settings.get('max_dimension', 640)
                if max(image.shape[:2]) > limit:
                    scale = limit/max(image.shape[:2])
                    image = cv2.resize(image, (round(image.shape[1]*scale), round(image.shape[0]*scale)), interpolation=cv2.INTER_AREA)
                if self.geometry is not None and image.shape[:2] != self.geometry:
                    raise OSError('Camera frame geometry changed; prepare a new trial and review its ROI/masks')
                self.geometry = image.shape[:2]
                image = image.copy()
                image.setflags(write=False)
                with self.lock:
                    if self.epoch is None: self.epoch = captured
                    self.sequence += 1
                    self.frames_captured += 1
                    self.times.append(captured)
                    self.connected = True
                self.buffer.put(CameraFrame(Frame(image, self.sequence, captured-self.epoch), captured, wall))
        except Exception as exc:
            with self.lock:
                self.error = f'{type(exc).__name__}: {exc}'
        finally:
            if capture is not None: capture.release()
            with self.lock: self.connected = False
            self.opened_event.set()

    def latest(self):
        return self.buffer.latest()

    @property
    def healthy(self):
        packet = self.latest()
        return bool(self.connected and not self.error and packet and
                    time.monotonic()-packet.captured_monotonic <= self.settings.get('frame_timeout', 2.))

    def metadata(self):
        with self.lock:
            times = list(self.times)
            rate = (len(times)-1)/(times[-1]-times[0]) if len(times)>1 and times[-1]>times[0] else 0.
            packet = self.latest()
            age = time.monotonic()-packet.captured_monotonic if packet else None
            error = self.error or ('Camera frames stopped arriving; check connection or Reopen camera' if self.connected and age is not None and age > self.settings.get('frame_timeout', 2.) else '')
            return dict(source='webcam', index=self.index, path=self.path, connected=self.healthy,
                        requested=dict(self.settings), actual_native_wh=list(self.native_shape[::-1]) if self.native_shape else None,
                        view_wh=list(self.geometry[::-1]) if self.geometry else None,
                        nominal_fps=self.nominal_fps, capture_fps=rate, backend=self.backend,
                        frames_captured=self.frames_captured, read_failures=self.read_failures,
                        properties=dict(self.properties), error=error, latest_frame_age_seconds=age,
                        timestamp_definition='Frame.timestamp = elapsed monotonic time since first capture; capture timestamp is read-completion time, not hardware exposure time')

    def close(self, timeout=3.):
        self.stop_event.set()
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout)
            if self.thread.is_alive():
                raise OSError('Camera driver read is still blocked; the capture thread is daemonized. Restart the process before reopening')

    def reopen(self):
        self.close()
        return self.start()

    def __enter__(self): return self.start()
    def __exit__(self, *args): self.close()
