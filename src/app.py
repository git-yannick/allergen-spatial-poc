"""General research app with legacy optical-flow and experimental MealState defaults. Preferred SAM 2 workflow: python -m tools.track_food --config configs/lunch_sam2.yaml --review."""
import argparse
import logging
from pathlib import Path
import time
import cv2

from .change_detection import RGBChangeDetector
from .config import load_config, validate
from .data_logger import TrialLogger
from .mask_editor import MaskEditor
from .meal_sampling import MealStateSampleController
from .sampling import MousePositionProvider, KeyboardSampleTrigger, SampleController
from .tracked_sampling import TrackedSamplingController
from .segmentation import GroundedSAM2Segmenter, DemoSegmenter, ManualSegmenter
from .sensor_simulation import ConfigurableSensorSimulator
from .tracking import OpticalFlowFoodTracker, TrackingTimeline
from .tracking_backends import ConfiguredTracker
from .sam2_timeline import SAM2TrackingTimeline
from .proposal_selection import filter_proposals, stable_initial_ids
from .ui import ResearchUI
from .video_source import DemoVideoSource, FileVideoSource

LOG = logging.getLogger(__name__)
LEFT_KEYS = {63234, 65361, 2424832, 16777234, 2, ord(",")}
RIGHT_KEYS = {63235, 65363, 2555904, 16777236, 3, ord(".")}


class ResearchApplication:
    def __init__(self, config, source, segmenter=None, position_provider=None,
                 sample_trigger=None, tracker=None, sensor_factory=None, change_detector=None, logger=None):
        self.config, self.source = config, source
        self.ui = ResearchUI()
        self.position = position_provider or MousePositionProvider()
        self.trigger = sample_trigger or KeyboardSampleTrigger()
        self._tracker = tracker or (ConfiguredTracker(config, source, config["device"]) if config["tracking"]["backend"] == "sam2_video" else OpticalFlowFoodTracker(config["tracking"]))
        self._sensor_factory = sensor_factory or (lambda: ConfigurableSensorSimulator(config["sensor"]))
        self._change_detector = change_detector or RGBChangeDetector(config["change_detection"])
        self.logger = logger or TrialLogger(config["output_path"], config)
        self.frame = source.read(0)
        self.segmentation_error = None
        try:
            if segmenter is None:
                segmenter = ManualSegmenter() if config["model"]["backend"] == "manual" else GroundedSAM2Segmenter(config["model"], config["device"])
            self.components = segmenter.segment(self.frame.image, config["food_labels"])
            self.model_info = segmenter.metadata()
        except Exception as exc:
            self.segmentation_error = f"{type(exc).__name__}: {exc}"
            LOG.exception("Pretrained segmentation failed; manual polygon review remains available")
            self.components = []
            self.model_info = {"backend": "manual_fallback", "error": self.segmentation_error,
                               "requested": config["model"], "device": "cpu"}
        self.proposal_alternatives = []
        self.proposal_selection_report = None
        if config["tracking"]["filter_proposals"]:
            self.components, self.proposal_alternatives, self.proposal_selection_report = filter_proposals(self.components, config["tracking"]["label_aliases"])
            self.logger._json(self.logger.path/"proposal_selection.json", self.proposal_selection_report)
        self.baseline = [c.copy() for c in self.components]
        self.segmenter = segmenter
        self._prepare_trial()
        self.logger.save_components(self.components, 0, "proposed")
        self._initialize_interaction()

    def _prepare_trial(self):
        self.logger.state["model"] = self.model_info
        self.logger.state["source"] = {"path": str(getattr(self.source, "path", "synthetic://meal")),
                                       "fps": self.source.fps, "frame_count": self.source.frame_count,
                                       "width": self.frame.image.shape[1], "height": self.frame.image.shape[0]}
        if getattr(self.source, "files", None):
            self.logger.state["source"]["image_sequence"] = [str(p) for p in self.source.files]
        self.logger.save_image("frames/initial.png", self.frame.image)
        self.logger.flush()
        if self.config["sampling"]["enabled"]:
            self.sampler = TrackedSamplingController(self._sensor_factory(), self.logger, self.config["sampling"])
            self.logger.state["coordinate_system"] = "Tracking-view pixels; sample coordinates belong to their captured AFTER frame only"
            if getattr(self.source, "native_shape", None):
                self.logger.state["source"]["native_resolution"] = list(self.source.native_shape[::-1])
            self.logger.flush()
        elif self.config["meal_states"]["enabled"]:
            self.sampler = MealStateSampleController(self.position, self._sensor_factory(), self.logger,
                                                    self._segment_frame, self.config)
        else:
            self.sampler = SampleController(self.position, self._sensor_factory(), self.logger,
                                             self._change_detector, self.config["change_detection"]["unknown_radius"])
        self.timeline = (SAM2TrackingTimeline(self.source, self._tracker, self.logger)
                         if isinstance(self._tracker, ConfiguredTracker) else TrackingTimeline(self.source, self._tracker, self.logger))
        LOG.info("Trial %s; %s; outputs %s", self.logger.trial_id, self.model_info["backend"], self.logger.path)
        if self.config["tracking"]["backend"] == "sam2_video":
            LOG.info("Recognition device: %s; selected tracking backend: sam2_video (effective device printed at initialization)", self.model_info.get("device", "cpu"))
        else:
            LOG.info("Vision device: %s; tracking and change detection: OpenCV CPU", self.model_info.get("device", "cpu"))

    def _segment_frame(self, frame):
        if self.segmenter is None:
            raise ValueError("Segmentation model unavailable; check the model error and retry")
        components = (self.segmenter.segment_frame(frame, self.config["food_labels"])
                      if hasattr(self.segmenter, "segment_frame") else
                      self.segmenter.segment(frame.image, self.config["food_labels"]))
        return components, {"source": "fresh_endpoint_segmentation", "model": self.segmenter.metadata()}

    def _initialize_interaction(self):
        self.review = True
        self.paused = True
        self.running = True
        self.overlays = True
        self.selected_id = self.components[0].component_id if self.components else None
        self.label_index = 0
        self.editor = MaskEditor(self.components)
        self.history_page = 0
        self.click_correction_mode = None
        self.message = "Model unavailable: draw masks with N." if self.segmentation_error else "Review proposals, then A accepts masks."

    def accept_components(self):
        if self.config["tracking"]["tracking_only"] and not getattr(self.timeline, "started", False):
            try:
                self.components, mapping = stable_initial_ids(self.components, self.config)
            except ValueError as exc:
                self.message = str(exc)
                return
            self.logger.event("tracking_initialization_confirmed", id_mapping=mapping)
            self.selected_id = self.components[0].component_id if self.components else None
        for component in self.components:
            if component.uncertain:
                self.logger.event("researcher_confirmed_tracking", frame_index=self.frame.index,
                                  component_id=component.component_id, previous_reason=component.reason)
            component.uncertain, component.reason = False, ""
        self.message = ("Masks accepted. SPACE saves BEFORE; ENTER segments AFTER. Click is optional."
                        if isinstance(self.sampler, MealStateSampleController) else
                        "Masks accepted. Click a location, then SPACE.")
        if isinstance(self.sampler, TrackedSamplingController):
            self.message = "SPACE: start sample. ENTER: clean AFTER. Y: confirm, N/ESC: cancel."
        try:
            self.timeline.initialize(self.frame, self.components)
        except (ValueError, RuntimeError, ImportError) as exc:
            self.message = f"Tracking initialization/correction failed: {exc}"
            LOG.exception(self.message)
            return
        if isinstance(self.timeline, SAM2TrackingTimeline):
            self.components = [c.copy() for c in self.timeline.last_components]
        self.logger.save_components(self.components, self.frame.index, "accepted")
        if isinstance(self.sampler, MealStateSampleController) and not self.sampler.pending:
            self.sampler.capture_state(self.frame, self.components, {"source": "explicit_review_acceptance"})
        if self.frame.index == 0:
            self.baseline = [c.copy() for c in self.components]
            if self.config["tracking"]["tracking_only"]:
                from .benchmarking.visualization import save_predictions
                from .benchmarking.metrics import semantic_union
                save_predictions(self.logger.path/"initial_tracking_masks", self.components, semantic_union(self.components, self.frame.image.shape[:2]))
                self.logger.save_image("initial_frame.png", self.frame.image)
        self.review = False
        self.paused = True

    def seek(self, index):
        if self.review:
            raise ValueError("Accept masks with A before moving through the video.")
        if isinstance(self.sampler, TrackedSamplingController) and self.sampler.state == "AWAITING_REVIEW":
            raise ValueError("Y confirms or N/ESC rejects the captured AFTER before playback continues")
        if index < self.frame.index and not getattr(self.source, "supports_seeking", True):
            raise ValueError("This source does not support backward stepping.")
        if self.config["meal_states"]["enabled"] and not self.config["meal_states"]["playback_tracking"]:
            self.frame = self.source.read(index)
            state = next((s for s in reversed(list(self.sampler.states.values())) if s.frame_index == index), None)
            self.components = [c.copy() for c in state.components] if state else []
        else:
            self.frame, self.components = self.timeline.seek(index)
        if isinstance(self.sampler, TrackedSamplingController):
            self.sampler.observe(self.frame, self.components)
        if self.config["meal_states"]["enabled"] and isinstance(self.position, MousePositionProvider):
            self.position.clear()

    def begin_review(self):
        self.paused = True
        self.review = True
        self.logger.save_components(self.components, self.frame.index, "before_correction")
        self.message = "Review current masks; A accepts and reinitializes tracking."

    def handle_key(self, key):
        if key < 0:
            return
        if key == 27 and isinstance(self.sampler, TrackedSamplingController) and self.sampler.pending:
            try:
                self.sampler.cancel(); self.message = "Sample cancelled; no sensor result drawn."
            except (ValueError, OSError) as exc:
                self.message = str(exc)
            return
        if key in LEFT_KEYS or key in RIGHT_KEYS:
            if not self.paused:
                self.message = "Pause with P before stepping."
                return
            direction = -1 if key in LEFT_KEYS else 1
            index = max(self.frame.index+direction, 0)
            if self.source.frame_count is not None:
                index = min(index, self.source.frame_count-1)
            if index != self.frame.index:
                try:
                    self.seek(index)
                except ValueError as exc:
                    self.message = str(exc)
            return
        if 65 <= key <= 90:
            key += 32
        if self.review and self.handle_review_key(key):
            return
        if not self.review and isinstance(self.sampler, TrackedSamplingController) and self.handle_sampling_key(key):
            return
        if self.config["tracking"]["tracking_only"] and not self.review:
            if key in {ord("i"), ord("k")} and isinstance(self.timeline, SAM2TrackingTimeline):
                self.paused = True
                self.click_correction_mode = 1 if key == ord("i") else 0
                self.message = "Select component with TAB; click a positive food point." if key == ord("i") else "Select component with TAB; click a negative background point."
                return
            if self.trigger.action(key) and not isinstance(self.sampler, TrackedSamplingController):
                self.paused = True
                self.message = "Tracking-only mode: P plays, E edits a mask, I/K correct with a click."
                return
        if key in {ord("q"), 27}:
            self.running = False
        elif key == ord("r"):
            self.reset()
        elif key == ord("o"):
            self.overlays = not self.overlays
        elif key in {ord("["), ord("]")}:
            pages = max(1, (len(self.sampler.samples)+5)//6)
            self.history_page = (self.history_page + (1 if key == ord("]") else -1)) % pages
        elif key == ord("e"):
            self.begin_review()
        elif key == ord("f") and isinstance(self.sampler, MealStateSampleController):
            try:
                event = self.sampler.manual_fallback()
                self.message = f"Sample {event.sample_id}: manual historical BEFORE fallback recorded."
            except ValueError as exc:
                self.message = str(exc)
        elif key in {ord("a"), 13, 10} and self.review:
            self.accept_components()
        elif key == 9 and self.components:
            ids = [c.component_id for c in self.components]
            self.selected_id = ids[(ids.index(self.selected_id)+1) % len(ids)] if self.selected_id in ids else ids[0]
        elif key == ord("p"):
            if self.review:
                self.message = "Accept masks with A before playback."
            else:
                self.paused = not self.paused
        elif self.trigger.action(key) and not self.review:
            self.paused = True
            try:
                if self.trigger.action(key) == "sample":
                    self.message = "Capturing fresh BEFORE meal state..."
                    event = self.sampler.start(self.frame, self.components)
                    self.message = f"Sample {event.sample_id}: BEFORE saved. P/step, then ENTER on clean AFTER."
                else:
                    self.message = "Segmenting fresh AFTER and comparing meal states..."
                    event = self.sampler.confirm(self.frame, self.components)
                    self.message = (f"Sample {event.sample_id}: {event.ambiguity_state}, {event.food_component_label}; change {event.change_score:.3f}."
                                    if isinstance(self.sampler, MealStateSampleController) else
                                    f"Sample {event.sample_id}: {event.change_score:.3f} changed ratio.")
                if isinstance(self.sampler, MealStateSampleController):
                    self.components = [c.copy() for c in self.sampler.current_state.components]
                    self.timeline.initialize(self.frame, self.components)
                self.history_page = 0
            except ValueError as exc:
                self.message = str(exc)

    def handle_sampling_key(self, key):
        if self.sampler.state == "AWAITING_REVIEW" and key in {ord("p"), ord("e"), ord("i"), ord("k")}:
            self.message = "Review uses the frozen AFTER state. Y confirms; N/ESC rejects before playback or mask correction."
            return True
        action = self.trigger.action(key)
        if action is None and key not in {ord("y"), ord("n"), ord("m")}:
            return False
        try:
            if action == "sample":
                self.sampler.start(self.frame, self.components)
                if hasattr(self.position, "clear"): self.position.clear()
                self.message = "BEFORE saved; tracking continues. ENTER after hand/chopsticks leave."
            elif action == "confirm":
                self.paused = True
                result = self.sampler.complete(self.frame, self.components)
                if hasattr(self.position, "clear"): self.position.clear()
                self.message = f"{result.status}: Y confirms; N rejects. TAB/click selects; M overrides."
            elif key == ord("y"):
                event = self.sampler.accept()
                self.message = f"Sample {event.sample_id}: {event.detection_status}, {event.food_component_label}; simulated {event.sensor_result}."
            elif key == ord("n"):
                self.sampler.cancel("Researcher rejected association", rejected=True)
                self.message = "Sample rejected; no sensor result drawn."
            elif key == ord("m"):
                self.sampler.manual_select(self.selected_id, self.position.position())
                self.message = "Manual component/location proposed. Y confirms and draws one simulated result."
        except (ValueError, OSError, RuntimeError) as exc:
            self.message = str(exc)
        return True

    def handle_review_key(self, key):
        try:
            if self.config["tracking"]["tracking_only"]:
                started = getattr(self.timeline, "started", False)
                if started and key in {ord("n"), ord("d"), ord("y"), ord("v")}:
                    self.message = "Tracking IDs/labels are fixed. Use C/B to correct an existing mask."
                    return True
                if key == ord("y"):
                    component = next((c for c in self.components if c.component_id == self.selected_id), None)
                    if component is None: raise ValueError("Select an initial component before changing its label")
                    component.label = self.config["food_labels"][self.label_index]
                    self.logger.event("initial_label_corrected", component_id=component.component_id, label=component.label)
                    self.message = "Selected component relabeled: " + component.label
                    return True
                if key == ord("v"):
                    present = {c.component_id for c in self.components}
                    self.components.extend(c.copy() for c in self.proposal_alternatives if c.component_id not in present)
                    self.message = "Suppressed duplicates restored for review. D rejects alternatives before A."
                    return True
            if key == ord("l"):
                self.label_index = (self.label_index+1) % len(self.config["food_labels"])
                if self.editor.mode == "new":
                    self.editor.label = self.config["food_labels"][self.label_index]
                self.message = "New component label: " + self.config["food_labels"][self.label_index]
            elif key in {ord("n"), ord("c"), ord("b")}:
                mode = {ord("n"): "new", ord("c"): "replace", ord("b"): "append"}[key]
                self.editor.begin(mode, self.selected_id, self.config["food_labels"][self.label_index], self.components)
                self.message = "Click polygon vertices; ENTER commits; right-click undoes; X cancels."
            elif key == ord("d"):
                self.editor.reject(self.components, self.selected_id, self.logger, self.frame.index)
                self.selected_id = self.components[0].component_id if self.components else None
                self.message = "Detection rejected. N adds a new component."
            elif key == ord("x"):
                self.editor.cancel()
                self.message = "Polygon cancelled."
            elif self.editor.active and key in {13, 10}:
                self.selected_id = self.editor.commit(self.components, self.frame.image.shape[:2], self.logger, self.frame.index)
                self.message = "Mask corrected. A accepts masks and resumes the experiment."
            elif self.editor.active and key in {ord("a"), ord("e"), 9}:
                self.message = "Finish polygon with ENTER or cancel with X."
            else:
                return False
            return True
        except ValueError as exc:
            self.message = str(exc)
            return True

    def mouse(self, event, x, y, flags, param=None):
        if self.review and self.editor.active:
            if event == cv2.EVENT_RBUTTONDOWN and self.editor.vertices:
                self.editor.vertices.pop()
            elif event == cv2.EVENT_LBUTTONDOWN:
                position = self.ui.image_position(x, y)
                if position:
                    self.editor.vertices.append(position)
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        position = self.ui.image_position(x, y)
        if position:
            if self.click_correction_mode is not None and not self.review:
                try:
                    self.components = self.timeline.correct_points(self.frame, self.selected_id, position, self.click_correction_mode)
                    self.message = "SAM 2 correction applied; P continues propagation from this frame."
                except (ValueError, RuntimeError) as exc:
                    self.message = str(exc)
                self.click_correction_mode = None
                return
            if isinstance(self.position, MousePositionProvider):
                self.position.set_position(*position)
            if isinstance(self.sampler, TrackedSamplingController) and self.sampler.state == "AWAITING_REVIEW":
                from .sampling import component_at
                component, _ = component_at(self.sampler.pending.after.components, *position)
                if component: self.selected_id = component.component_id
            if self.review:
                from .sampling import component_at
                component, _ = component_at(self.components, *position)
                if component:
                    self.selected_id = component.component_id

    def panel_lines(self):
        from textwrap import wrap
        if self.config["tracking"]["tracking_only"]:
            backend = self._tracker.metadata() if hasattr(self._tracker, "metadata") else {"backend": "optical_flow", "device": "cpu"}
            lines = [self.logger.trial_id+" | CONTINUOUS FOOD TRACKING",
                     f"Frame {self.frame.index}/{self.source.frame_count-1} | {self.frame.timestamp:.3f}s",
                     f"Backend: {backend['backend']} | device: {backend.get('device') or 'not initialized'}",
                     "REVIEW MASKS" if self.review else "PAUSED" if self.paused else "PLAYING", ""]
            for c in self.components:
                status = c.tracking_status or ("UNCERTAIN" if c.uncertain else "TRACKING")
                lines.append(("> " if c.component_id == self.selected_id else "  ")+f"{c.component_id} {c.label} {status}")
            lines += ["", *wrap(self.message, 48)[:4], "", "TAB: select | O: overlays"]
            lines += (["L: choose label | Y: relabel selected", "D: reject | V: restore duplicate alternatives", "N: new | C: replace | B: append mask", "ENTER: polygon | A: accept"] if self.review else
                      ["P: play/pause | arrows or , .: step", "E: correct mask with C/B, then A", "I: positive click | K: negative click"])
            if isinstance(self.sampler, TrackedSamplingController):
                lines += ["", "SAMPLING: " + self.sampler.state, "SPACE: BEFORE | ENTER: clean AFTER",
                          "Y: confirm | N/ESC: cancel/reject", "Review: TAB/click selects; M overrides"]
                if self.sampler.pending and self.sampler.pending.analysis:
                    lines.append("Detection: " + self.sampler.pending.analysis.status)
                    for candidate in self.sampler.pending.analysis.candidates:
                        lines.append(f"{candidate['semantic_label']}: score {candidate['score']:.3f}")
                for event in self.sampler.samples[-3:]:
                    lines.append(f"#{event.sample_id} {event.food_component_label}: {event.detection_status}")
                if self.sampler.samples:
                    lines.append("SIMULATED SENSOR: " + str(self.sampler.samples[-1].sensor_result))
            return lines+["R: new trial | Q: save & exit"] if isinstance(self.sampler, TrackedSamplingController) else lines+["R: new trial | Q/ESC: save & exit"]
        last_frame = self.source.frame_count-1 if self.source.frame_count is not None else "unbounded"
        lines = [self.logger.trial_id + (" | SYNTHETIC DEMO" if isinstance(self.source, DemoVideoSource) else ""),
                 f"Frame {self.frame.index}/{last_frame}  |  {self.frame.timestamp:.3f} s",
                 "REVIEW MASKS" if self.review else ("PAUSED" if self.paused else "PLAYING"),
                 "BEFORE saved; ENTER on clean AFTER" if self.sampler.pending else "No sample pending",
                 f"Position (optional): {self.position.position()}", "", "COMPONENTS (TAB selects)"]
        if isinstance(self.sampler, MealStateSampleController):
            state = self.sampler.current_state
            lines.insert(4, "State: " + (state.meal_state_id if state else "pending acceptance"))
            if state and state.frame_index != self.frame.index:
                lines.insert(5, "Playback only; SPACE/ENTER segments endpoint")
        start = max(0, next((i for i, c in enumerate(self.components) if c.component_id == self.selected_id), 0)-3)
        for component in self.components[start:start+5]:
            lines.append(f"{'>' if component.component_id == self.selected_id else ' '} {component.component_id} {component.label}" + (" UNCERTAIN" if component.uncertain else ""))
        if not self.components:
            lines.append("None. Use N to draw a mask.")
        lines.extend(["", f"SAMPLES ({len(self.sampler.samples)}) | [ / ] pages"])
        history = list(reversed(self.sampler.samples))[self.history_page*6:(self.history_page+1)*6]
        for event in history:
            score = f"{event.change_score:.3f}" if event.change_score is not None else event.status
            lines.append(f"#{event.sample_id} {event.food_component_label} {event.sensor_result} " +
                         (event.ambiguity_state if isinstance(self.sampler, MealStateSampleController) else score))
        if self.sampler.samples:
            last = self.sampler.samples[-1]
            lines.extend(["", "SIMULATED SENSOR: " + last.sensor_result])
        completed = [event for event in self.sampler.samples if event.status == "completed"]
        if completed:
            last = completed[-1]
            lines.append("VISUAL CHANGE DETECTED" if last.change_detected else "No visual change above threshold")
            if not last.comparison_valid:
                lines.append("Comparison uncertain: review log")
        controls = ([f"N: new | L: label ({self.config['food_labels'][self.label_index]})",
                     "C: replace | B: append | D: reject",
                     "Click vertices; right-click: undo",
                     "ENTER: commit | X: cancel | A: accept"] if self.review else
                    ["SPACE: before | ENTER: fresh after", "Click: optional BEFORE fallback | F: apply", "P: play/pause",
                     "Arrows or , .: step while paused", "E: review masks | O: overlays"])
        if not self.review and not isinstance(self.sampler, MealStateSampleController):
            controls = ["Click: position | SPACE: sample", "ENTER: clean after | P: play/pause",
                        "Arrows or , .: step while paused", "E: review masks | O: overlays"]
        lines.extend(["", *wrap(self.message, 48)[:3], "", *controls, "R: new trial | Q/ESC: save & exit"])
        return lines

    def render(self):
        if isinstance(self.sampler, TrackedSamplingController):
            current = [s for s in self.sampler.samples if s.status == "completed" and s.after_frame_index == self.frame.index]
            return self.ui.render(self.frame, self.panel_lines(), self.components, self.position.position(), current,
                                  self.sampler.overlay_for(self.frame.index), polygon=self.editor.vertices,
                                  selected_id=self.selected_id, overlays=self.overlays)
        completed = [event for event in self.sampler.samples if event.status == "completed"]
        last = completed[-1] if completed else None
        change_mask = self.sampler.last_change.mask if (last and last.after_frame_index == self.frame.index) else None
        return self.ui.render(self.frame, self.panel_lines(), self.components, self.position.position(),
                              self.sampler.samples, change_mask, polygon=self.editor.vertices,
                              selected_id=self.selected_id, overlays=self.overlays)

    def reset(self):
        self.sampler.abort_pending("Trial reset before after-state confirmation")
        if hasattr(self._tracker, "metadata"):
            self.logger.state["tracking"] = self._tracker.metadata()
        self.logger.close("reset")
        self.frame = self.source.read(0)
        self.components = [c.copy() for c in self.baseline]
        if isinstance(self.position, MousePositionProvider):
            self.position = MousePositionProvider()
        self.logger = TrialLogger(self.config["output_path"], self.config, self.model_info)
        self._prepare_trial()
        self.logger.save_components(self.components, 0, "proposed")
        self._initialize_interaction()

    def close(self, reason="closed"):
        if not self.logger.closed:
            self.sampler.abort_pending("Application closed before after-state confirmation")
            self.logger.save_image("preview.png", self.render())
            self.logger.save_components(self.components, self.frame.index, "final")
            if hasattr(self._tracker, "metadata"):
                self.logger.state["tracking"] = self._tracker.metadata()
            self.logger.close(reason)
            if hasattr(self._tracker, "close"):
                self._tracker.close()


def run_window(app, smoke_frames=0):
    cv2.namedWindow(app.ui.title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(app.ui.title, app.mouse)
    next_frame = time.monotonic()
    rendered_count = 0
    while app.running:
        cv2.imshow(app.ui.title, app.render())
        app.handle_key(cv2.waitKeyEx(15))
        if cv2.getWindowProperty(app.ui.title, cv2.WND_PROP_VISIBLE) < 1:
            break
        rendered_count += 1
        if smoke_frames and rendered_count >= smoke_frames:
            break
        if not app.paused and time.monotonic() >= next_frame:
            if app.source.frame_count is not None and app.frame.index+1 >= app.source.frame_count:
                app.paused = True
                app.message = "End of video. ENTER completes pending samples; exit saves them as aborted."
            else:
                app.seek(app.frame.index+1)
            next_frame = time.monotonic()+1/app.source.fps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="YAML/JSON config; paths relative to config file")
    parser.add_argument("--video", help="Video file or image sequence directory")
    parser.add_argument("--labels", nargs="+", help="Candidate visible component labels")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--manual", action="store_true", help="Draw masks without ML")
    parser.add_argument("--demo", action="store_true", help="Synthetic source and fixture masks")
    parser.add_argument("--headless", action="store_true", help="Scripted synthetic experiment (requires --demo)")
    parser.add_argument("--segment-only", action="store_true", help="Export proposals/preview; creates no samples")
    parser.add_argument("--output", help="Output root, relative to working directory")
    parser.add_argument("--viewer-smoke", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--gui-smoke-frames", type=int, default=0, help="Show N UI frames, save preview, exit")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    if args.video:
        config["video"] = str(Path(args.video).resolve())
    if args.labels:
        config["food_labels"] = args.labels
    if args.device:
        config["device"] = args.device
    if args.output:
        config["output_path"] = str(Path(args.output).resolve())
    if args.manual:
        config["model"]["backend"] = "manual"
    if args.demo:
        config["model"]["backend"] = "demo"
    if args.headless and not args.demo:
        parser.error("--headless requires --demo; real input is never automatically sampled")
    if not args.demo and not config["video"]:
        parser.error("Provide --video /path/to/meal.mp4, a config video path, or --demo")
    if not args.demo and config["model"]["backend"] == "demo":
        parser.error("The demo backend requires --demo synthetic input")
    validate(config)
    ConfigurableSensorSimulator(config["sensor"])
    source = DemoVideoSource() if args.demo else FileVideoSource(config["video"], config["sequence_fps"])
    app = None
    reason = "closed"
    try:
        segmenter = DemoSegmenter(source) if args.demo else None
        app = ResearchApplication(config, source, segmenter)
        if args.viewer_smoke:
            assert app.render().shape == (780, 1260, 3)
            print("Viewer/source smoke passed")
        elif args.segment_only:
            if app.segmentation_error:
                raise RuntimeError(app.segmentation_error)
            reason = "segmentation_inspection"
        elif args.headless:
            from .demo import run_scripted_demo
            run_scripted_demo(app)
            reason = "demo_completed"
        else:
            run_window(app, args.gui_smoke_frames)
        print(f"Trial saved: {app.logger.path.resolve()}")
    except KeyboardInterrupt:
        reason = "interrupted"
    except BaseException:
        reason = "failed"
        raise
    finally:
        if app:
            app.close(reason)
        source.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
