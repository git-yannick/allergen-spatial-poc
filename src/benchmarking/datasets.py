"""Ground-truth access is separate from the input passed to the segmenter."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np
from .common import BenchmarkError, read_json, load_image


def normalize_label(label):
    return re.sub(r"[_\s]+", " ", str(label)).strip().casefold()


def indexed_mask(image):
    mask = np.asarray(image)
    if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
        raise BenchmarkError("Annotation must be a 2D indexed semantic mask, not an RGB color visualization.")
    return mask


def extract_labels(mask, class_map):
    ids = [int(i) for i in np.unique(indexed_mask(mask)) if i not in {0, 255}]
    missing = [i for i in ids if str(i) not in class_map]
    if missing:
        raise BenchmarkError(f"Class annotation missing names for IDs {missing}; verify id2label.json.")
    return ids, [normalize_label(class_map[str(i)]) for i in ids]


def class_masks(mask, class_map):
    ids, labels = extract_labels(mask, class_map)
    result = {}
    for class_id, label in zip(ids, labels):
        result[label] = result.get(label, np.zeros(mask.shape, bool)) | (mask == class_id)
    return result


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    directory: Path
    metadata: dict


@dataclass
class GroundTruth:
    masks: dict
    valid: np.ndarray
    metadata: dict


class BenchmarkDataset(ABC):
    @abstractmethod
    def load_cases(self): ...
    @abstractmethod
    def get_frames(self, case, variant="static"): ...
    @abstractmethod
    def get_labels(self, case): ...
    @abstractmethod
    def get_masks(self, case, frame_index=0, variant=None): ...


class FoodSeg103Dataset(BenchmarkDataset):
    def __init__(self, root):
        self.root = Path(root)

    def load_cases(self):
        path = self.root / "manifest.json"
        if not path.exists():
            raise BenchmarkError("FoodSeg103 is not prepared. Run: python -m tools.prepare_test_data")
        manifest = read_json(path)
        if not manifest.get("cases"):
            raise BenchmarkError("No valid FoodSeg103 cases in manifest. Re-run preparation with --force-redownload.")
        return [BenchmarkCase(entry["case_id"], self.root / entry["directory"], entry) for entry in manifest["cases"]]

    def get_labels(self, case):
        labels = read_json(case.directory / "labels.json")["labels"]
        if not labels:
            raise BenchmarkError(f"{case.case_id}: missing candidate labels; re-run preparation.")
        return labels

    def get_frames(self, case, variant="static"):
        from ..video_source import FileVideoSource
        if variant not in case.metadata.get("variants", ["static"]):
            raise BenchmarkError(f"Variant {variant} is not prepared for {case.case_id}. Run tools.prepare_test_data --synthetic-videos before requesting motion variants.")
        path = case.directory / ("input.mp4" if variant == "static" else f"{variant}.mp4")
        if not path.exists():
            raise BenchmarkError(f"{path} missing. Prepare with --synthetic-videos for motion variants.")
        return FileVideoSource(path)

    def get_masks(self, case, frame_index=0, variant=None):
        from PIL import Image
        with Image.open(case.directory / "ground_truth.png") as image:
            mask = indexed_mask(image).copy()
        class_map = read_json(self.root / "id2label.json")
        valid = mask != 255
        if variant is not None:
            from .video import transform_annotation, frame_transform
            spec = read_json(case.directory / "transformations.json")[variant]
            from .common import file_hash
            from . import video
            if spec.get("generator_hash") != file_hash(video.__file__):
                raise BenchmarkError("Synthetic transformation implementation changed. Re-run tools.prepare_test_data with the same video settings before temporal evaluation.")
            mask, valid = transform_annotation(mask, valid, spec, frame_index)
        metadata = {"evaluation_type": "semantic", "instance_identity_available": False}
        if variant is not None:
            metadata["synthetic_occlusion_rectangle"] = frame_transform(spec, frame_index)[1]
            metadata["synthetic_transform"] = variant
        return GroundTruth(class_masks(mask, class_map), valid, metadata)


class BenchSegDataset(BenchmarkDataset):
    """Verified authors' flat frame/foreground-mask convention; no invented class/ID map."""
    def __init__(self, root):
        self.root = Path(root)

    def load_cases(self):
        path = self.root / "manifest.json"
        if not path.exists():
            raise BenchmarkError("BenchSeg not indexed. Obtain the authors' restricted download, place images/ and ground_truth/ under dataset.benchseg_root, then run tools.prepare_test_data --dataset benchseg. See docs/BENCHSEG.md.")
        manifest = read_json(path)
        if not manifest.get("cases"):
            raise BenchmarkError("No BenchSeg sequences found; verify images/ground_truth filenames.")
        return [BenchmarkCase(entry["case_id"], self.root, entry) for entry in manifest["cases"]]

    def get_labels(self, case):
        return ["food"]

    def get_frames(self, case, variant="sequence"):
        from ..video_source import FileVideoSource
        if variant != "sequence":
            raise BenchmarkError("BenchSeg contains real image sequences; use its sequence variant, not synthetic variant names.")
        return FileVideoSource.from_image_paths(case.metadata["frames"], case.metadata["nominal_fps"])

    def get_masks(self, case, frame_index=0, variant=None):
        from PIL import Image
        from .metrics import align_mask
        path = case.metadata["annotations"][frame_index]
        if path is None:
            raise BenchmarkError(f"No annotation for BenchSeg frame {frame_index}; this frame is not silently scored as background.")
        with Image.open(path) as image:
            array = np.asarray(image)
        mask = np.any(array > 0, axis=2) if array.ndim == 3 else array > 0
        shape = load_image(case.metadata["frames"][frame_index]).shape[:2]
        actions = []
        mask = align_mask(mask, shape, actions, "BenchSeg foreground ground truth")
        return GroundTruth({"food": mask}, np.ones(shape, bool),
                           {"evaluation_type": "binary_food_foreground", "instance_identity_available": False,
                            "semantic_food_names_available": False, "alignment_actions": actions,
                            "annotation_policy": "Authors' public evaluation converts nonzero GT pixels to binary foreground"})
