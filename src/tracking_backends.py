"""Backend selection leaves the original optical-flow implementation intact."""
import logging
from .tracking import OpticalFlowFoodTracker
from .sam2_tracking import SAM2VideoTracker

LOG = logging.getLogger(__name__)


class ConfiguredTracker:
    def __init__(self, config, source, device="auto", sam_factory=SAM2VideoTracker):
        self.config, self.source = config, source
        self.backend = config["tracking"]["backend"]
        if (self.backend == 'sam2_video' and sam_factory is SAM2VideoTracker
                and config['tracking']['sam2'].get('memory_overrides')):
            from .sam2_memory_experiments import MemoryExperimentTracker
            sam_factory = MemoryExperimentTracker
        self.tracker = (sam_factory(config, source, device) if self.backend == "sam2_video" else
                        OpticalFlowFoodTracker(config["tracking"]))
        self.fallback_reason = None

    def initialize(self, frame, components):
        try:
            self.tracker.initialize(frame, components)
        except (ImportError, ValueError, RuntimeError) as exc:
            if self.backend != "sam2_video" or self.config["tracking"]["fallback_backend"] != "optical_flow": raise
            LOG.warning("Explicit optical_flow fallback selected because SAM 2 setup failed: %s", exc)
            if hasattr(self.tracker, "close"): self.tracker.close()
            self.fallback_reason = str(exc)
            self.backend = "optical_flow"
            self.tracker = OpticalFlowFoodTracker(self.config["tracking"])
            self.tracker.initialize(frame, components)

    def update(self, frame):
        return self.tracker.update(frame)

    def metadata(self):
        data = self.tracker.metadata() if hasattr(self.tracker, "metadata") else {"backend": "optical_flow", "device": "cpu"}
        return {**data, "fallback_backend_reason": self.fallback_reason}

    def close(self):
        if hasattr(self.tracker, "close"): self.tracker.close()
