"""Pretrained text detection + prompted masks, with explicit manual/demo backends."""
import logging
import cv2
import numpy as np
from .models import FoodComponent

LOG = logging.getLogger(__name__)


def choose_device(torch, requested):
    available = {"cpu": True, "cuda": torch.cuda.is_available(),
                 "mps": hasattr(torch.backends, "mps") and torch.backends.mps.is_available()}
    if requested != "auto":
        if not available[requested]:
            LOG.warning("Requested device %s unavailable; using CPU", requested)
            return "cpu"
        return requested
    return next(device for device in ("cuda", "mps", "cpu") if available[device])


def non_max_suppression(boxes, scores, threshold):
    order = np.argsort(-np.asarray(scores), kind="stable")
    keep = []
    boxes = np.asarray(boxes)
    while len(order):
        index = int(order[0])
        keep.append(index)
        remaining = order[1:]
        if not len(remaining):
            break
        lo = np.maximum(boxes[index, :2], boxes[remaining, :2])
        hi = np.minimum(boxes[index, 2:], boxes[remaining, 2:])
        intersection = np.prod(np.maximum(hi-lo, 0), axis=1)
        areas = np.prod(np.maximum(boxes[remaining, 2:]-boxes[remaining, :2], 0), axis=1)
        area = np.prod(np.maximum(boxes[index, 2:]-boxes[index, :2], 0))
        iou = intersection / np.maximum(area + areas - intersection, 1e-9)
        order = remaining[iou <= threshold]
    return keep


class GroundedSAM2Segmenter:
    def __init__(self, config, device="auto"):
        try:
            import torch
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, Sam2Model, Sam2Processor
        except ImportError as exc:
            raise RuntimeError("Install requirements-ml.txt to enable pretrained segmentation") from exc
        self.torch = torch
        self.config = config
        self.device = choose_device(torch, device)
        self.fallback_reason = None
        kwargs = {"cache_dir": config["cache_dir"], "local_files_only": config["local_files_only"]}
        LOG.info("Loading detector %s and segmenter %s on %s (float32)", config["detector"], config["segmenter"], self.device)
        self.det_processor = AutoProcessor.from_pretrained(config["detector"], revision=config["detector_revision"], **kwargs)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            config["detector"], revision=config["detector_revision"], disable_custom_kernels=True, **kwargs).eval().to(self.device)
        self.sam_processor = Sam2Processor.from_pretrained(config["segmenter"], revision=config["segmenter_revision"], **kwargs)
        self.sam = Sam2Model.from_pretrained(config["segmenter"], revision=config["segmenter_revision"], **kwargs).eval().to(self.device)

    def metadata(self):
        return {"backend": "grounded_sam2", "detector": self.config["detector"],
                "segmenter": self.config["segmenter"], "device": self.device, "dtype": "float32",
                "detector_commit": getattr(self.detector.config, "_commit_hash", None),
                "segmenter_commit": getattr(self.sam.config, "_commit_hash", None),
                "fallback_reason": self.fallback_reason, "trained_or_finetuned": False,
                "prompt_strategy": "one candidate label per detector pass; label-specific NMS; SAM2 boxes"}

    def segment(self, frame, labels):
        try:
            return self._segment(frame, labels)
        except (RuntimeError, NotImplementedError) as exc:
            if self.device == "cpu":
                raise
            self.fallback_reason = str(exc)
            LOG.warning("Accelerator inference failed (%s); retrying both models on CPU", exc)
            self.device = "cpu"
            self.detector.to("cpu")
            self.sam.to("cpu")
            return self._segment(frame, labels)

    def _segment(self, frame, labels):
        from PIL import Image
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        components = []
        with self.torch.inference_mode():
            for label in labels:
                LOG.info("Detecting candidate: %s", label)
                inputs = self.det_processor(images=image, text=label.strip().lower()+".", return_tensors="pt").to(self.device)
                outputs = self.detector(**inputs)
                result = self.det_processor.post_process_grounded_object_detection(
                    outputs, inputs.input_ids, threshold=self.config["box_threshold"],
                    text_threshold=self.config["text_threshold"], target_sizes=[frame.shape[:2]])[0]
                boxes, scores = result["boxes"].cpu().numpy(), result["scores"].cpu().numpy()
                for index in non_max_suppression(boxes, scores, self.config["nms_iou"]):
                    box = boxes[index].tolist()
                    sam_inputs = self.sam_processor(images=image, input_boxes=[[box]], return_tensors="pt").to(self.device)
                    sam_outputs = self.sam(**sam_inputs, multimask_output=False)
                    masks = self.sam_processor.post_process_masks(sam_outputs.pred_masks.cpu(), sam_inputs["original_sizes"].cpu())[0]
                    mask = masks[0, 0].numpy().astype(bool)
                    if mask.sum() >= self.config["min_mask_area"]:
                        components.append(FoodComponent(f"component_{len(components)+1:02d}", label, mask,
                                                        confidence=float(scores[index]), provenance="pretrained_grounded_sam2"))
        for i, component in enumerate(components):
            for other in components[i+1:]:
                overlap = np.count_nonzero(component.mask & other.mask)
                if overlap > .05 * min(component.mask.sum(), other.mask.sum()):
                    for item in (component, other):
                        item.uncertain = True
                        item.reason = "Overlapping component proposals; review masks"
        return components


class ManualSegmenter:
    def metadata(self):
        return {"backend": "manual", "device": "cpu", "trained_or_finetuned": False}

    def segment(self, frame, labels):
        return []


class DemoSegmenter:
    def __init__(self, source):
        self.source = source

    def metadata(self):
        return {"backend": "demo_fixtures", "device": "cpu", "notice": "Synthetic masks, not ML predictions"}

    def segment(self, frame, labels):
        if len(labels) != 3:
            raise ValueError("Synthetic demo requires exactly three labels")
        return [FoodComponent(f"component_{i+1:02d}", label, mask, provenance="synthetic_fixture")
                for i, (label, mask) in enumerate(zip(labels, self.source.masks(0)))]

    def segment_frame(self, frame, labels):
        if len(labels) != 3:
            raise ValueError("Synthetic demo requires exactly three labels")
        return [FoodComponent(f"component_{i+1:02d}", label, mask, provenance="synthetic_fixture")
                for i, (label, mask) in enumerate(zip(labels, self.source.masks(frame.index)))]
