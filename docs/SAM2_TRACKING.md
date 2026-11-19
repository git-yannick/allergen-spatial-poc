# Continuous food-component tracking with SAM 2.1

**Current preferred continuous tracker.** This is the implementation/setup guide; [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) is the authoritative architecture overview. `tools.track_food` defaults to `sam2_video`, and `configs/lunch_sam2.yaml` explicitly selects it. The general app defaults and optical-flow benchmarks are retained for compatibility; they are not SAM 2 evaluation paths.

This mode recognizes/reviews food once, then uses Meta's official SAM 2 video predictor for all later masks. It does not run per-frame Grounding DINO or meal-state/sample-origin analysis. Optical flow remains a legacy baseline / explicit fallback. MealState and sample-origin analysis remain experimental secondary workflows; simulated sensing, logging and benchmarks remain supporting research infrastructure.

The recorded lunch validation and its limitations are in [the Run A report](../results/real_videos/lunch_IMG_2807/sam2_reviewed/REPORT.md), a local ignored artifact not supplied by a source checkout. The 863-frame Tiny run took 4,855.90 seconds at 0.1777 processing FPS, with MPS-to-CPU fallback. It substantially improves the main food masks in sampled comparisons, but misses the relocated broccoli piece near the end. Automatic warning counts are not coverage accuracy. The SAM implementation-stage validation recorded 92 passing tests; that is historical evidence, not a new full-suite result from the documentation cleanup. Run B's filtered plus previously reviewed initialization is bit-identical to Run A, so its video was reused without another full propagation pass.

## Current study preset and active timing

See [SAM2_OPTIMIZATION.md](SAM2_OPTIMIZATION.md) for the current measured 360×640 study preset, MPS memory improvements, CUDA/VOS configuration, `--benchmark` / `--start-frame` commands, diagnostic fields, and complete-mask correction. Native interactive review uses `configs/lunch_sam2_optimized.yaml`. The original recorded Run A output below is retained as a baseline; its old elapsed time is not a trustworthy hardware comparison.

## Run A: existing reviewed initialization

The original completed Run A is stored at `results/real_videos/lunch_IMG_2807/sam2_reviewed/`. To run its conservative config with the current adapter, use a separate output directory to preserve that baseline. For the faster current preset, use the optimization guide instead.

From the project directory with its virtual environment active:

```bash
python -m tools.track_food \
  --config configs/lunch_sam2.yaml \
  --initial-masks results/real_videos/lunch_IMG_2807/reviewed/initial_tracking_masks \
  --output results/real_videos/lunch_IMG_2807/sam2_reviewed_new
```

The configured source is the existing unannotated 540×960 working copy of `/Users/yannick/Desktop/IMG_2807.MOV`. It preserves all 863 original frames at 30 FPS. The original 2160×3840 MOV is unchanged. Existing reviewed masks are loaded directly; detection is not rerun. The old IDs are mapped once:

| Source reviewed ID | Stable tracking ID | Locked semantic label |
| --- | --- | --- |
| component_01 | component_01 | rice |
| component_04 | component_02 | broccoli |
| component_09 | component_03 | tofu |
| component_13 | component_04 | fried chicken |

`tofu with sauce` → `tofu` is an explicit initialization label alias in the new config. No frame-by-frame relabeling occurs. This run tests tracking conditional on the previously selected masks; it does not measure recognition quality.

Output:

```text
results/real_videos/lunch_IMG_2807/sam2_reviewed/
  tracking.mp4
  summary.json
  tracking_diagnostics.csv
  initial_frame.png
  initial_tracking_masks/index.json
  tracking_frames/manifest.json
  tracking_frames/<per-frame-cache-key>.npz
```

The summary records checkpoint, requested/effective device and fallback reason, source FPS/resolution, frame/component counts, wall processing time, average processing FPS, per-component TRACKING/UNCERTAIN/LOST counts, initialization mapping, and rendered video metadata. Confidence and these counts are diagnostics, not ground-truth accuracy. Repeating a matching completed command re-renders saved masks without loading models or rerunning tracking. `--force` explicitly recomputes. `--max-frames N` limits a future user-run check; the main reviewed validation uses the full clip.

## Installation and model selection

For a fresh environment, install `requirements-ml.txt` first (see [README setup](../README.md#quick-start)). Official SAM 2 video inference uses the same Tiny model family as the Transformers image segmenter, with Meta's original checkpoint serialization:

- Predictor source: [facebookresearch/sam2](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4), pinned commit `2b90b9f5ceec907a1c18123530e92e794ad901a4`.
- Tiny checkpoint: `sam2.1_hiera_tiny.pt`, [facebook/sam2.1-hiera-tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5), revision `de431c4043854a71d8101e17995dfe596bf101a5`.
- Hydra config: `configs/sam2.1/sam2.1_hiera_t.yaml`.

Install the optional official package without rebuilding/replacing the existing PyTorch stack:

```bash
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation -r requirements-sam2.txt
```

For first-time setup only, obtain Tiny's original checkpoint once:

```bash
python - <<'PY'
from huggingface_hub import hf_hub_download
print(hf_hub_download(
    "facebook/sam2.1-hiera-tiny", "sam2.1_hiera_tiny.pt",
    revision="de431c4043854a71d8101e17995dfe596bf101a5",
    cache_dir=".cache/huggingface"))
PY
```

Tracking itself resolves local checkpoints only; it never downloads other sizes automatically. `tracking.sam2.size` accepts `tiny`, `small`, `base_plus`, or `large`. Set `tracking.sam2.checkpoint` to an existing local `.pt`; relative paths resolve against the YAML file. `tracking.sam2.model_config` can override the official package's Hydra config name. Defaults select the corresponding official SAM 2.1 family config. Only Tiny was downloaded for this task; no Small/Base+/Large model search is performed.

## Device and memory behavior

Device selection uses available CUDA, MPS, then CPU, or the explicit `--device` override. The chosen backend/checkpoint/device is printed. Accelerator failure logs a warning and moves the same predictor/inference state to CPU, then resumes at the failing frame. IDs and previous video memory are retained. No silent switch to optical flow occurs. `tracking.fallback_backend: optical_flow` explicitly permits that separate legacy fallback; the default is null, so missing SAM dependencies/weights fail clearly.

This development Mac has 16 GB unified RAM. Eagerly materializing all 863 normalized 1024×1024 RGB frames would require over 10 GB before model/attention memory. A bounded two-frame CPU loader supplies the official predictor's list-like video-image input using the official PIL resize and normalization. Only loading is adapted during `init_state`; Meta's prompt, memory, mask decoder, and propagation logic remain unchanged. State tensors are offloaded to CPU by default.

The original adapter ran out of MPS memory at frame 16 during reviewed validation, triggering CPU continuation. The optimized query-batched/auto-precision preset now survives the controlled 120-frame MPS comparison; see the optimization guide for current measurements and full-clip scope. CPU inference is slow and is not a real-time playback path on this machine. The summary records the final device and fallback reason. CUDA-only small-hole filling is disabled; official dynamic-mask stability behavior remains enabled. The optional `clear_non_cond_mem_around_input` setting remains at its official false default because the pinned upstream implementation calls a missing helper when that option is enabled. Corrections still use the supported prompt/propagation API.

## Recognition/proposal selection and Run B

First-frame selection filters same-label near duplicates by mask IoU/containment. Ranking combines spatial coherence, bounding-box fill, area, and detector confidence. The confidence score is not the sole choice criterion. Contained broccoli floret duplicates are suppressed in favor of a coherent whole-portion mask. Suppressed alternatives remain available. Conflicting labels on the same region remain uncertain for explicit review; the filter cannot resolve tofu versus chicken from confidence alone.

Prepare a review state from cached original proposals without any model inference:

```bash
python -m tools.track_food \
  --config configs/lunch_sam2.yaml \
  --proposals results/real_videos/lunch_IMG_2807/raw/initial_proposals \
  --prepare-review \
  --output results/real_videos/lunch_IMG_2807/sam2_auto_review
```

This produces `filtered_review.jpg`, `proposal_selection.json`, `review.json` with `accepted: false`, and both raw/filtered proposal masks. The cached lunch case reduces **13 proposals to 7**, retains all four previously reviewed masks, and preserves three cross-label conflicts for review. Six contained broccoli proposals are suppressed. This improves initialization usability; it does not claim fully automatic recognition.

Interactive one-time review and tracking:

```bash
python -m tools.track_food \
  --config configs/lunch_sam2.yaml \
  --review \
  --proposals results/real_videos/lunch_IMG_2807/raw/initial_proposals \
  --output outputs/lunch_sam2_review
```

Omit `--proposals` only when intentionally requesting first-frame detection via the existing model/cache pipeline. Before A:

- TAB/click selects a component; D rejects it.
- L chooses a configured label; Y applies that label to the selected component.
- V restores suppressed alternatives for choosing a different duplicate.
- N/C/B use the existing polygon tools to create/replace/append masks; ENTER commits the polygon.
- A confirms the accepted set and assigns canonical stable IDs. Strong overlapping alternatives must be resolved before acceptance.

After A, duplicate proposals are no longer displayed as alternatives during playback; accepted IDs and labels are fixed. No Grounding DINO call is made on subsequent frames. SPACE/ENTER outside review do not create sampling events in this tracking-only mode. Q saves a trial and renders its visited contiguous frames as `tracking.mp4`, without another propagation pass.

Alternatively, edit the pending `review.json` decisions and explicitly set `accepted: true`, then run:

```bash
python -m tools.track_food \
  --config configs/lunch_sam2.yaml \
  --review-file results/real_videos/lunch_IMG_2807/sam2_auto_review/review.json \
  --output results/real_videos/lunch_IMG_2807/sam2_automatic
```

When this accepted review produces exactly the already reviewed masks, append `--reuse-tracking results/real_videos/lunch_IMG_2807/sam2_reviewed` to copy the completed Run A video instead of repeating expensive propagation. Source, tracking/device settings, checkpoint, and every initial mask/label/ID must agree; otherwise reuse fails explicitly. This keeps proposal-selection evaluation separate from tracking quality.

## Tracking diagnostics and recovery

The official [SAM2VideoPredictor](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/sam2/sam2_video_predictor.py) receives each accepted binary mask through `add_new_mask`, then supplies each frame's masks through `propagate_in_video`. Labels are read from the accepted registry, not detector outputs. Missing IDs yield empty/LOST output rather than recycled IDs or stale masks.

Lightweight checks flag weak foreground logits, very small/empty masks, abrupt area changes, large centroid jumps, strong object overlap, excessive frame coverage, and growth far beyond initialization. They only label diagnostics; they never warp, replace, or propagate a mask. LOST means effectively empty output; nonempty suspicious output is UNCERTAIN. Three consecutive plausible frames restore TRACKING by default, so uncertainty is not permanently sticky. High-confidence/nonempty output can still be wrong; these checks cannot detect every semantic drift.

## Correcting a track without resetting the video

In an active tracking UI:

1. Pause with P and select an existing ID with TAB.
2. Press I and click a positive food point, or K and click a negative point. Multiple clicks at the same frame/component accumulate.
3. Alternatively press E, replace/append its mask using C/B and polygon vertices, ENTER to commit, then A.
4. Resume with P.

Corrections call official `add_new_points_or_box` or `add_new_mask` on the existing inference state. Propagation restarts at the correction frame, not frame zero. Future cached outputs from that frame onward are invalidated, while earlier snapshots remain. Cached backwards viewing does not repeatedly reinitialize SAM. Adding/deleting objects or automatic semantic relabeling during tracking is deliberately disabled in this mode.

For an explicitly scheduled correction in a future batch run:

```yaml
corrections:
  - frame_index: 450
    component_id: component_02
    points: [[150, 500], [50, 100]]
    labels: [1, 0]
# Or use mask: /path/to/corrected_binary_mask.png instead of points/labels.
```

These coordinates are format examples, not reviewed correction locations. Pass `--corrections path/to/corrections.yaml`; paths are relative to that file. Batch correction specifications enter the cache fingerprint. The actual reviewed full-video validation has no researcher corrections. Correction plumbing, stable IDs, resume-from-frame behavior, and cache invalidation are unit tested with a lightweight predictor double. A separate real Tiny/CPU functional check on frames 0, 1, and 2 also passed: a mask round-trip and positive/negative click correction at frame 1 kept the same inference state/ID and continued to frame 2 (9.11 seconds total; `results/real_videos/lunch_IMG_2807/sam2_correction_api_check.json`). This confirms API operation, not the quality of correcting a genuinely drifting track. A new process does not restore SAM's internal video memory from the exported PNG/NPZ masks; reopening a completed recording for interactive correction currently requires repropagation.

## Optional legacy comparison

After the SAM video exists:

```bash
python -m tools.compare_tracking \
  --old results/real_videos/lunch_IMG_2807/reviewed/tracking.mp4 \
  --new results/real_videos/lunch_IMG_2807/sam2_reviewed/tracking.mp4 \
  --output results/real_videos/lunch_IMG_2807/tracking_comparison.mp4
```

This decodes existing movies only. Left is the old affine-flow output; right is SAM 2, with the same initial mask geometry and semantic roles. Old source IDs differ from the new canonical IDs as documented above. No old detection/tracking is rerun. The output is MP4/mp4v with matching source timing and is decoded before publication.

## Files and limits

Added: `src/sam2_tracking.py`, `src/tracking_backends.py`, `src/proposal_selection.py`, `src/sam2_timeline.py`, `src/continuous_tracking.py`, `src/tracking_review.py`, `tools/track_food.py`, `tools/compare_tracking.py`, `configs/lunch_sam2.yaml`, `requirements-sam2.txt`, `tests/test_sam2_tracking.py`, and this document.

Modified: `src/config.py` (backend/model/diagnostic options), `src/models.py` (optional tracking status), `src/app.py` (tracking backend/review/correction controls), `src/benchmarking/tracking_rendering.py` (SAM statuses/optional unscored header), and `README.md`.

The actual `src/tracking.py` flow algorithm, pretrained recognition implementation/checkpoint revisions, MealState comparison, sampling/sensor logic, and benchmark scoring remain unchanged. No training, fine-tuning, action/split inference, allergen logic, new dataset, or model-size sweep is introduced. There is no ground-truth video annotation, so no tracking accuracy/ID-switch score is reported. SAM memory can still drift or absorb an occluder; the exported video and a small set of representative frames are for human inspection, not a claim of perfect tracking.
