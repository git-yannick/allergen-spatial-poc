"""Active-time and device measurements for short tracking runs, without model imports."""
from contextlib import contextmanager
import platform
import time
try:
    import resource
except ImportError:  # Windows does not expose getrusage.
    resource = None


def active_time():
    # Darwin CLOCK_UPTIME_RAW excludes time spent in system sleep. A monotonic
    # fallback cannot promise this on every OS; record that limitation explicitly.
    if hasattr(time, "CLOCK_UPTIME_RAW"):
        return time.clock_gettime(time.CLOCK_UPTIME_RAW)
    return time.perf_counter()


def clock_description():
    if hasattr(time, "CLOCK_UPTIME_RAW"):
        return "CLOCK_UPTIME_RAW; system sleep excluded"
    return "perf_counter; sleep exclusion unavailable, keep the machine awake"


class TrackingPerformance:
    def __init__(self):
        self.started = active_time()
        self.wall_started = time.time()
        self.phases = {}

    @contextmanager
    def measure(self, name):
        started = active_time()
        try:
            yield
        finally:
            self.phases[name] = self.phases.get(name, 0.) + active_time() - started

    def report(self, count, tracking_seconds):
        elapsed = active_time() - self.started
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None
        # ru_maxrss is bytes on macOS, KiB on Linux.
        if peak is not None and platform.system() != "Darwin":
            peak *= 1024
        return {"clock": clock_description(), "phases_seconds": self.phases.copy(),
                "total_active_seconds": elapsed, "elapsed_wall_seconds": time.time()-self.wall_started,
                "tracking_active_seconds": tracking_seconds,
                "effective_tracking_fps": count/tracking_seconds if tracking_seconds > 0 else None,
                "end_to_end_fps": count/elapsed if elapsed > 0 else None,
                "peak_process_rss_bytes": peak, "peak_memory_scope": "process lifetime high-water RSS",
                "machine": {"system": platform.system(), "machine": platform.machine(),
                            "processor": platform.processor()},
                "notice": "Active elapsed time includes compute/wait/I/O, not CPU-only process time. Cached replay is not an inference benchmark."}
