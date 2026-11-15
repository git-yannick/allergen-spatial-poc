"""SAM-aware seeking/correction: cached backwards playback never resets video memory."""
from collections.abc import Mapping
from .tracking import TrackingTimeline


class SAM2TrackingTimeline(TrackingTimeline):
    def __init__(self, source, tracker, logger):
        super().__init__(source, tracker, logger)
        self.started = False
        self.last_components = []
        self.point_prompts = {}

    def _load(self, index):
        components = super()._load(index)
        for c in components:
            c.tracking_status = "LOST" if not c.area else "UNCERTAIN" if c.uncertain else "TRACKING"
        return components

    def invalidate(self, index):
        for old in list(self.indices):
            if old >= index:
                self._path(old).unlink(missing_ok=True); self.indices.remove(old)

    def initialize(self, frame, components):
        self.invalidate(frame.index)
        if not self.started:
            self.tracker.initialize(frame, components)
            self.started = True
            self.last_components = self.tracker.update(frame) if self.tracker.backend == "sam2_video" else [c.copy() for c in components]
        elif self.tracker.backend == "sam2_video":
            self.last_components = self.tracker.tracker.correct(frame, components=components)
            self.logger.event("sam2_mask_correction", frame_index=frame.index, component_ids=[c.component_id for c in components])
        else:
            self.tracker.initialize(frame, components)
            self.last_components = [c.copy() for c in components]
        self._save(frame.index, self.last_components)

    def seek(self, index):
        if index < 0 or index >= self.source.frame_count: raise IndexError(index)
        if index in self.indices:
            return self.source.read(index), self._load(index)
        if not self.started: raise ValueError("Accept initial masks before playback")
        start = max(self.indices)
        for next_index in range(start+1, index+1):
            frame = self.source.read(next_index)
            components = self.tracker.update(frame)
            self._save(next_index, components)
        return self.source.read(index), self._load(index)

    def correct_points(self, frame, component_id, point, label):
        if self.tracker.backend != "sam2_video": raise ValueError("SAM 2 point correction requires the sam2_video backend")
        self.invalidate(frame.index)
        points, labels = self.point_prompts.setdefault((frame.index, component_id), ([], []))
        points.append(point); labels.append(label)
        self.last_components = self.tracker.tracker.correct(frame, component_id=component_id, points=points, labels=labels)
        self._save(frame.index, self.last_components)
        self.logger.event("sam2_point_correction", frame_index=frame.index, component_id=component_id, point=list(point), label=label)
        return [c.copy() for c in self.last_components]


class TimelineFrames(Mapping):
    def __init__(self, timeline): self.timeline = timeline
    def __len__(self): return len(self.timeline.indices)
    def __iter__(self): return iter(sorted(self.timeline.indices))
    def __getitem__(self, index):
        if index not in self.timeline.indices: raise KeyError(index)
        return self.timeline._load(index)
