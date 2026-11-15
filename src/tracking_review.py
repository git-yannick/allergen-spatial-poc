"""Apply explicit initialization decisions and reuse identical completed tracking."""
from pathlib import Path
import shutil
import cv2
import numpy as np
from .benchmarking.common import file_hash, read_json, write_json
from .benchmarking.metrics import semantic_union
from .benchmarking.visualization import save_predictions
from .continuous_tracking import load_initial_masks
from .proposal_selection import load_proposals, stable_initial_ids
from .video_source import FileVideoSource


def accept_review(path, config, output):
    path, output = Path(path).resolve(), Path(output).resolve()
    review = read_json(path)
    if review.get("accepted") is not True:
        raise ValueError("Initialization review is still pending. Accept explicitly in the UI or set accepted=true after reviewing the saved masks")
    directory = (path.parent/review["source"]).resolve()
    proposals = {c.component_id: c for c in load_proposals(directory)}
    selected = []
    decisions = review.get("decisions", [])
    if len({d["source_id"] for d in decisions}) != len(decisions): raise ValueError("Review decisions repeat a component ID")
    for decision in decisions:
        if type(decision.get("keep")) is not bool: raise ValueError("Each review decision needs an explicit boolean keep")
        if decision["source_id"] not in proposals: raise ValueError("Review references an unavailable original proposal")
        if decision["keep"]:
            item = proposals[decision["source_id"]].copy()
            item.label = decision["label"]
            selected.append(item)
    if not selected: raise ValueError("Accept at least one nonempty initial component")
    selected, mapping = stable_initial_ids(selected, config)
    source = FileVideoSource(config["video"], validate_first_frame=False)
    try:
        frame = source.read(0)
        reference = directory.parent/"initial_frame.png"
        if reference.exists():
            old = cv2.imread(str(reference))
            if old is None or not np.array_equal(old, frame.image): raise ValueError("Reviewed proposals refer to a different RGB frame")
        if any(c.mask.shape != frame.image.shape[:2] for c in selected): raise ValueError("Reviewed masks have incompatible geometry")
        save_predictions(output/"accepted_initialization", selected, semantic_union(selected, frame.image.shape[:2]))
        cv2.imwrite(str(output/"initial_frame.png"), frame.image)
        write_json(output/"accepted_review.json", {**review, "id_mapping": mapping, "review_file": str(path)})
    finally:
        source.close()
    return output/"accepted_initialization"


def reuse_identical_tracking(config, initialization, completed_run, output):
    completed_run, output = Path(completed_run).resolve(), Path(output).resolve()
    if completed_run == output: raise ValueError("Reuse output must differ from the original run directory")
    previous = read_json(completed_run/"summary.json")
    source = FileVideoSource(config["video"], validate_first_frame=False)
    try:
        if previous["context"]["source_sha256"] != file_hash(source.path): raise ValueError("Reuse source video differs")
        if previous["context"]["tracking"] != config["tracking"]: raise ValueError("Reuse tracking settings differ")
        if previous["context"]["device"] != config["device"]: raise ValueError("Reuse device request differs")
        if previous["tracking"].get("checkpoint"):
            from .sam2_tracking import resolve_checkpoint
            if Path(previous["tracking"]["checkpoint"]).resolve() != resolve_checkpoint(config).resolve():
                raise ValueError("Reuse checkpoint differs")
        if previous["processed_frames"] != source.frame_count: raise ValueError("Reuse candidate does not cover the full video")
        first = source.read(0)
        new, _ = load_initial_masks(initialization, first, config)
        old, _ = load_initial_masks(completed_run/"initial_tracking_masks", first, config)
        if len(new) != len(old) or any(a.component_id != b.component_id or a.label != b.label or not np.array_equal(a.mask, b.mask) for a, b in zip(new, old)):
            raise ValueError("Initialization is not bit-identical; tracking must be evaluated separately")
        output.mkdir(parents=True, exist_ok=True)
        shutil.copy2(completed_run/"tracking.mp4", output/"tracking.mp4")
        report = {**previous, "tracking_data_reused_from": str(completed_run), "initial_masks": str(initialization),
                  "new_tracking_inference_run": False, "initialization_bit_identical": True,
                  "current_run_tracking_seconds": 0.,
                  "rendering": {**previous["rendering"], "video": str(output/"tracking.mp4")},
                  "notice": "Automatic proposal filtering plus explicit review produced exactly the reviewed Run A masks. Reusing that tracking isolates recognition without a redundant video inference run."}
        write_json(output/"summary.json", report)
        return report
    finally:
        source.close()
