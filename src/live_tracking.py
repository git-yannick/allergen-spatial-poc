"""Single-owner ML worker. Camera candidates occupy one slot, never a queue."""
from collections import deque
import csv
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue, Full
import threading
import time


@dataclass(frozen=True)
class TrackingResult:
    packet: object
    components: tuple
    inference_start: float
    inference_end: float
    result_timestamp: float
    result_wall_time: float
    operation: str = 'propagate'

    def metadata(self, now=None):
        now = time.monotonic() if now is None else now
        return dict(source_frame_id=self.packet.frame.index,
                    operation=self.operation,
                    source_seconds=self.packet.frame.timestamp,
                    source_capture_timestamp=self.packet.captured_monotonic,
                    source_capture_wall_time=self.packet.captured_wall_time,
                    inference_start=self.inference_start, inference_end=self.inference_end,
                    result_timestamp=self.result_timestamp, result_wall_time=self.result_wall_time,
                    inference_seconds=self.inference_end-self.inference_start,
                    latency_seconds=self.result_timestamp-self.packet.captured_monotonic,
                    tracking_age_seconds=max(0., now-self.packet.captured_monotonic),
                    result_age_seconds=max(0., now-self.result_timestamp))

    def fresh(self, threshold, now=None):
        return self.metadata(now)['tracking_age_seconds'] <= threshold


class AsyncTrackingWorker:
    def __init__(self, source, tracker_factory, timing_path=None):
        self.source, self.tracker_factory = source, tracker_factory
        self.commands = Queue(maxsize=1)  # Only explicit initialization/correction commands.
        self.stop_event = threading.Event()
        self.paused = threading.Event()
        self.paused.set()
        self.lock = threading.Lock()
        self.thread = None
        self.latest_result = None
        self.error = ''
        self.initialized = False
        self.in_flight = False
        self.tracker_metadata = None
        self.count = self.skipped = self.correction_count = 0
        self.completed_commands = 0
        self.latency_sum = self.latency_max = self.inference_sum = 0.
        self.times = deque(maxlen=120)
        self.first_result = None
        self.last_source_id = -1
        self.timing_path = Path(timing_path) if timing_path else None
        self.timing_writer = None

    def start(self):
        if self.thread and self.thread.is_alive(): return self
        self.thread = threading.Thread(target=self._run, name='cutie-live', daemon=True)
        self.thread.start()
        return self

    def submit(self, kind, packet, components):
        if kind not in {'initialize', 'correct'}: raise ValueError('Unknown tracking command')
        if self.error: raise RuntimeError(self.error)
        copied = tuple(c.copy() for c in components)
        for c in copied: c.mask.setflags(write=False)
        try: self.commands.put_nowait((kind, packet, copied))
        except Full: raise ValueError('A tracking setup/correction is already pending')

    def latest(self):
        with self.lock: return self.latest_result

    def request_pause(self):
        """Return whether the last result is stable; never wait for ML here."""
        with self.lock:
            self.paused.set()
            return not self.in_flight

    def _publish(self, packet, components, started, ended, previous, correction=False):
        copied = tuple(c.copy() for c in components)
        for c in copied: c.mask.setflags(write=False)
        now = time.monotonic()
        operation = 'correct' if correction else 'initialize' if previous < 0 else 'propagate'
        result = TrackingResult(packet, copied, started, ended, now, time.time(), operation)
        with self.lock:
            self.latest_result = result
            self.initialized = True
            if previous >= 0 and not correction:
                self.skipped += max(0, packet.frame.index-previous-1)
            self.last_source_id = max(self.last_source_id, packet.frame.index)
            self.count += 1
            self.correction_count += int(correction)
            latency = now-packet.captured_monotonic
            self.latency_sum += latency
            self.latency_max = max(self.latency_max, latency)
            self.inference_sum += ended-started
            self.times.append(now)
            if self.first_result is None: self.first_result = now
        if self.timing_writer is not None:
            self.timing_writer.writerow(result.metadata(now))

    def _run(self):
        tracker = None
        last = -1
        timing_stream = None
        try:
            if self.timing_path:
                self.timing_path.parent.mkdir(parents=True, exist_ok=True)
                timing_stream = self.timing_path.open('w', newline='', buffering=1)
            while not self.stop_event.is_set():
                try: command = self.commands.get_nowait()
                except Empty: command = None
                if command:
                    kind, packet, components = command
                    with self.lock:self.in_flight = True
                    started = time.monotonic()
                    if timing_stream is not None and self.timing_writer is None:
                        sample = TrackingResult(packet, (), started, started, started, time.time())
                        self.timing_writer = csv.DictWriter(timing_stream, fieldnames=list(sample.metadata()))
                        self.timing_writer.writeheader()
                    if kind == 'initialize':
                        if tracker is not None: raise ValueError('Tracker already initialized; use a permanent correction')
                        tracker = self.tracker_factory()
                        tracker.initialize(packet.frame, components)
                        # Match existing accepted initialization display: reviewed masks.
                        output = components
                    else:
                        if tracker is None: raise ValueError('Initialize tracking first')
                        output = tracker.correct(packet.frame, components)
                    self._publish(packet, output, started, time.monotonic(), last, kind == 'correct')
                    last = max(last, packet.frame.index)
                    self.tracker_metadata = tracker.metadata()
                    self.commands.task_done()
                    with self.lock:
                        self.in_flight = False
                        self.paused.clear()
                        self.completed_commands += 1
                    continue
                if tracker is None or self.paused.is_set() or not self.source.healthy:
                    self.stop_event.wait(.02)
                    continue
                packet = self.source.buffer.wait_after(last, .05)
                if packet is None: continue
                if self.stop_event.is_set() or self.paused.is_set() or not self.source.healthy:
                    continue
                # No inference candidates were queued while the previous step ran.
                # Fetch once again immediately before inference to prefer the newest.
                packet = self.source.latest()
                if packet is None or packet.frame.index <= last: continue
                with self.lock:
                    if self.stop_event.is_set() or self.paused.is_set(): continue
                    self.in_flight = True
                started = time.monotonic()
                output = tracker.update(packet.frame)
                self._publish(packet, output, started, time.monotonic(), last)
                with self.lock:self.in_flight = False
                last = packet.frame.index
        except Exception as exc:
            with self.lock: self.error = f'{type(exc).__name__}: {exc}'
        finally:
            self.in_flight = False
            if timing_stream is not None: timing_stream.close()
            if tracker is not None:
                try: self.tracker_metadata = tracker.metadata()
                except Exception: pass  # Failed initialization may have no model.
                try: tracker.close()
                except Exception as exc:
                    if not self.error:self.error=f'{type(exc).__name__}: {exc}'

    def diagnostics(self, stale_seconds=1.):
        result = self.latest()
        with self.lock:
            times = list(self.times)
            fps = (len(times)-1)/(times[-1]-times[0]) if len(times)>1 and times[-1]>times[0] else 0.
            return dict(initialized=self.initialized, running=bool(self.thread and self.thread.is_alive()),
                        paused=self.paused.is_set(), in_flight=self.in_flight, error=self.error,
                        tracking_fps=fps, processed_frames=self.count, skipped_camera_frames=self.skipped,
                        permanent_corrections=self.correction_count,
                        mean_inference_seconds=self.inference_sum/self.count if self.count else None,
                        mean_latency_seconds=self.latency_sum/self.count if self.count else None,
                        max_latency_seconds=self.latency_max if self.count else None,
                        status='TRACKING FRESH' if result and result.fresh(stale_seconds) else 'TRACKING STALE',
                        latest=result.metadata() if result else None)

    def close(self, timeout=30.):
        self.stop_event.set()
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout)
            if self.thread.is_alive(): raise OSError('Tracking worker did not stop; restart the process before starting another tracker')
