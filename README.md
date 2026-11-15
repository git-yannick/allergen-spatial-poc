# Repeated food sampling — offline research prototype

Continuous food-component tracking is available as a separate mode using the **official SAM 2.1 video predictor**. It recognizes/reviews the initial components once and keeps their labels/IDs fixed while SAM propagates masks. To reuse the four reviewed lunch masks directly:

```bash
python -m tools.track_food \
  --config configs/lunch_sam2.yaml \
  --initial-masks results/real_videos/lunch_IMG_2807/reviewed/initial_tracking_masks \
  --output results/real_videos/lunch_IMG_2807/sam2_reviewed
```

Output: `results/real_videos/lunch_IMG_2807/sam2_reviewed/tracking.mp4`, `summary.json`, per-frame masks, and `tracking_diagnostics.csv`. Matching completed runs reuse persisted tracking masks. The new validation CLI defaults to `sam2_video`; `--backend optical_flow` selects the retained legacy implementation. [SAM 2 setup, one-time proposal review, correction controls, model-size/device configuration, and comparison commands](docs/SAM2_TRACKING.md) are documented separately. This mode creates no sample events or sensor results and does not alter the event-based meal-state workflow below.

The full Tiny lunch run completed 863 frames at 540×960 in **4,855.90 seconds (0.1777 processing FPS)**, migrating from MPS to CPU after a memory failure. Main-food boundaries and occlusion handling improve visibly over optical flow. The small broccoli piece moved onto rice near the end is still missed, and automatic diagnostics do not reliably flag that partial loss. See the [actual validation report and comparison movie](results/real_videos/lunch_IMG_2807/sam2_reviewed/REPORT.md). **92 tests pass**; no tracking accuracy is claimed without ground truth.

This prototype records **explicit samples** from a prerecorded meal video or image sequence. Fresh semantic segmentation at selected BEFORE/AFTER endpoints supplies meal states; semantic/geometric matching and localized visual changes identify plausible sample origins. No custom model is trained.

**SPACE = preserve BEFORE · ENTER = freshly segment AFTER, compare states, infer origin, attach a simulated result.** Mouse clicks are optional historical fallback references. Optical flow remains available but does not define the authoritative AFTER state.

For endpoint validation without scanning a video:

```bash
python -m tools.test_meal_states --config configs/lunch_IMG_2807.yaml --events configs/lunch_events.yaml
```

The supplied YAML explicitly lists only 300→360 and 500→560. The validator analyzes those four frames, with no intermediate optical flow or nearby-frame search, and writes `results/meal_states/lunch_IMG_2807/event_001/` and `event_002/`. See [event architecture, uncertainty, outputs, and additional-pair commands](docs/MEAL_STATES.md).

Optionally render the existing meal states over the RGB video, without running segmentation, optical flow, alignment, or new sensor draws:

```bash
python -m tools.render_meal_state_video \
  --config configs/lunch_IMG_2807.yaml \
  --events configs/lunch_events.yaml
# Custom output, using the same existing results:
python -m tools.render_meal_state_video \
  --config configs/lunch_IMG_2807.yaml \
  --events configs/lunch_events.yaml \
  --output results/lunch_event_based.mp4
```

The default output is `results/meal_states/lunch_IMG_2807/event_based_tracking.mp4`, with provenance in `event_based_tracking.render.json`. Masks stay fixed in the saved snapshot coordinates and switch at AFTER confirmations. The movie includes semantic labels, state/sample numbers, saved simulated results, uncertainty, a sample timeline, and a 1.5-second changed-region highlight. In these existing results the first state is at frame 300, so earlier frames are background-only. The renderer decodes the video for composition; no additional frame is passed to an ML model. Use `--results-dir` for results saved elsewhere and `--highlight-seconds` to change the highlight duration.

Sensor results are simulated. RGB supplies spatial and semantic context only; it cannot determine allergen content or whether food is safe. A visual difference does not create a sample event or establish that food was newly exposed.

![Synthetic demo with a completed sample and its changed region](docs/demo-change.png)

## Install

Use Python 3.10–3.12; this implementation was tested with Python 3.12.4 on Apple Silicon macOS. Run commands from this project directory. Linux desktops and Windows should use the same commands, substituting `.venv\Scripts\activate` for activation on Windows; those platforms have not been tested here.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install 'pytest>=8,<10'
```

For pretrained semantic segmentation, also install:

```bash
python -m pip install -r requirements-ml.txt
```

Use `opencv-python`, which includes desktop windows. A headless-only OpenCV package cannot display the interface. A desktop session is required for the interactive application; the scripted demo and tests need no display. No application server, camera, presenter, ArUco marker, or other hardware is required.

Optionally install the package and console command with `python -m pip install -e .`; `food-sampling` then provides the same CLI as `python -m src.app`.

## Try it without model weights

```bash
python -m src.app --demo --config configs/demo.yaml
```

The synthetic video has three textured shapes named chicken, rice, and broccoli as **fixtures**, not model predictions. Chicken moves during frames 0–30; an occluder appears at 34–44; a piece is removed at frame 50. The application starts paused in mask review. Press **A**, then SPACE on a stable before frame. Play with P or step with the arrows; pause on a clean frame after 50 and press ENTER. Endpoint segmentation uses the fixture masks at the actual selected frames, not tracked masks.

For an automated integration run, this command explicitly scripts the same sample actions:

```bash
python -m src.app --demo --headless --config configs/demo.yaml
```

It creates three completed records: low change/UNKNOWN, a localized changed chicken origin, and no-change/UNKNOWN. Outputs include `change_preview.png`. The script runs only on synthetic input; real video never generates samples automatically. The legacy mode still exercises its explicit scripted mask correction.

To exercise actual MP4 decoding and image-sequence input:

```bash
python -m scripts.make_demo --images
python -m src.app --video data/demo/meal.mp4 --manual
# Or, with the same manually drawn masks:
python -m src.app --video data/demo/frames --manual
```

The generated shapes are not a meaningful recognition benchmark. `--manual` deliberately opens empty mask review; use N to draw each component.

## Use a real video

1. Place a constant-frame-rate overhead MP4 at `data/test_meal.mp4`, or specify another path with `--video`.
2. Edit `configs/example.yaml`, especially `food_labels`, sensor sequences, and output path. Labels describe expected **visible** components, such as `chicken`, `rice`, and `broccoli`; they are not ingredient assertions.
3. Run the application:

```bash
python -m src.app --config configs/example.yaml
# Equivalent CLI overrides (quote multiword labels):
python -m src.app --video /path/to/meal.mp4 --labels chicken rice broccoli
python -m src.app --video /path/to/frames --labels pasta 'green beans' omelette --device cpu
```

Configuration paths are relative to the config file. CLI paths are relative to the current working directory. An image directory is naturally sorted (`frame2` before `frame10`); `sequence_fps` supplies its timestamp rate. All frames must have identical dimensions. A single image can be used to inspect segmentation, but a sample comparison requires a later frame.

Inference can take seconds or minutes. The console prints the selected model/device and each candidate being detected. Review initial proposals, correct them as necessary, then press A to accept a MealState. Empty or overlapping endpoint segmentations require review and cannot establish confident origins.

The sampling workflow is:

1. Pause on a stable **before** frame. A click is optional and records a BEFORE-only fallback reference.
2. Press SPACE. This creates one pending sample and preserves the BEFORE MealState, segmenting the selected frame unless an exact accepted/fresh endpoint already exists. No sensor result is drawn yet.
3. Resume or step through the recorded manipulation. No additional events are inferred from motion.
4. Pause when the hand/tool is absent and the food is settled. Press ENTER to freshly segment AFTER, align and match states, localize change, infer a plausible origin or explicit uncertainty, and attach one simulated result. Advance at least one frame before confirming.

Only one sample can be pending at a time. ENTER always requests fresh AFTER segmentation; playback-mask edits are not substituted for that result. Historical meal states and regions are preserved. F explicitly applies a saved BEFORE click as a manual origin fallback for an uncertain completed event when that click has unique component membership. It never redraws a sensor result or projects the old location onto current food. Model failure leaves the event pending for retry.

## Controls

Focus the OpenCV window for keyboard input. Coordinates always refer to the original video image, regardless of display scaling; clicks on the side panel or letterboxing are ignored.

| Input | Action |
|---|---|
| Left click | Optional BEFORE debug/fallback position; during review select a mask |
| SPACE | Create an explicit sample and preserve its before state |
| ENTER | Confirm the clean after state; during review, commit a polygon or accept masks |
| P | Pause/resume after mask acceptance |
| Left/right arrows | Step backward/forward while paused |
| `,` / `.` | Portable alternatives to arrow keys |
| E | Pause and review/correct masks at the current frame |
| F | Explicit historical BEFORE-click fallback for the last uncertain completed event |
| TAB | Cycle selected components, including overlapping masks |
| O | Toggle mask/change overlays |
| `[` / `]` | Page through complete sample history, newest first |
| R | Save current trial, rewind, create a new trial, reset sensor sequences and history |
| Q / ESC | Save and exit; pending samples are retained as aborted |

Mask correction is independent of the ML model:

| Input in mask review | Action |
|---|---|
| L | Cycle the candidate label for a new component |
| N | Begin a new component polygon with that label |
| C | Replace the selected component mask with a polygon; preserve ID/label |
| B | Append a polygon to the selected mask; supports disconnected regions/splits under one ID |
| Left click while drawing | Add polygon vertex |
| Right click while drawing | Undo the last vertex |
| ENTER while drawing | Commit the polygon; remain in review |
| X | Cancel the current polygon |
| D | Reject/delete a current proposal; fresh detections have state-scoped IDs |
| A | Accept reviewed masks as an endpoint state and initialize optional tracking |

Use at least three vertices. Finish/cancel a polygon before accepting review. To change a wrongly inferred semantic label, reject it and draw a new component with the correct candidate label. This V1 uses explicit polygon replacement rather than SAM positive/negative-click refinement.

## Models and downloads

The backend uses the published [Grounding DINO Transformers implementation](https://huggingface.co/docs/transformers/v4.57.1/model_doc/grounding-dino) followed by [SAM 2 image segmentation](https://huggingface.co/docs/transformers/v4.57.1/model_doc/sam2). The exact API dependency is `transformers==4.57.1`, with `torch==2.9.0` and `torchvision==0.24.0`.

| Purpose | Checkpoint | Pinned revision |
|---|---|---|
| Text-guided detection | [IDEA-Research/grounding-dino-tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | `a2bb814dd30d776dcf7e30523b00659f4f141c71` |
| Box-prompted segmentation | [facebook/sam2.1-hiera-tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny) | `de431c4043854a71d8101e17995dfe596bf101a5` |

These model cards identify Apache-2.0 licensing and provide public downloads without an access token or acceptance step. First use requires internet access and roughly **0.8 GB** of model cache, in addition to Python dependencies. Models and processors are cached under `.cache/huggingface` (configurable). No secrets are embedded. Images are processed locally, not uploaded for inference. Set `model.local_files_only: true` or `HF_HUB_OFFLINE=1` after downloading to prevent network lookups.

SAM 3 was considered: its official [checkpoint page](https://huggingface.co/facebook/sam3) requires gated access. Grounding DINO Tiny + SAM 2.1 Tiny was selected as a practical, public, smaller modular alternative and was actually loaded and executed here. SAM 2 receives boxes; it does not invent semantic labels. One detector pass per candidate gives an explicit prompt-to-label association, followed by same-label box NMS. This can still produce incorrect classes and overlapping proposals; review is mandatory. Overlapping masks at a click produce UNKNOWN with an `ambiguous` association record, rather than a guessed label.

`facebook/sam2.1-hiera-tiny` contains a video-style configuration. The official `Sam2Model` image API can print a `sam2_video`/`sam2` configuration warning; that documented image API was tested successfully with these pinned weights. We use its image encoder/decoder only, and OpenCV supplies tracking.

At startup, auto device selection tries CUDA, then MPS, then CPU, using float32 and disabling Grounding DINO custom CUDA kernels. Unsupported accelerator inference retries on CPU and logs the fallback. You can force `--device cpu`. CPU inference is supported for offline work; real-time inference is not assumed. Model revisions, actual device, package versions, and fallback details are saved in `trial.json`.

If initial dependencies, weights, or inference fail, the application reports the error and opens **manual** polygon review. Event-based AFTER inference failure leaves the event pending; tracked masks are never substituted. `--manual` supplies no fresh detections, so use `meal_states.enabled: false` for the fully manual legacy comparison workflow. Synthetic fixture masks are never used on real video. Changing a checkpoint may require changing its revision; compatibility is not promised for arbitrary models. No training or fine-tuning is implemented.

For a model-only check with no sample events:

```bash
python -m src.app --video /path/to/meal.mp4 --labels chicken rice broccoli --segment-only
# A still image also works:
python -m scripts.check_models --image /path/to/meal.jpg --labels pasta 'green beans' omelette
```

## Meal states, tracking, and visual comparison

Event-based mode is the default (`meal_states.enabled: true`). A MealState stores its frame/time/RGB reference and component masks, bounding boxes, centroids, areas, confidence, and uncertainty. AFTER always comes from endpoint semantic segmentation. Small global motion is estimated with background ECC; semantic overlap, centroid distance, bounding-box IoU, and relative area produce conservative one-to-one, split, merge, ambiguous, or unmatched correspondences. RGB, per-label mask differences, and geometry changes produce the changed region. Multiple substantially changed BEFORE candidates remain AMBIGUOUS; no meaningful origin is UNKNOWN. Failed alignment and uncertain segmentation remain explicit. Full details are in [docs/MEAL_STATES.md](docs/MEAL_STATES.md).

Playback reads only requested frames by default, with masks displayed at stored endpoint frames. `meal_states.playback_tracking: true` enables the existing flow overlays during interactive playback; these never become authoritative AFTER masks. The separate temporal benchmark and `tools.test_video` retain their original tracking behavior.

The following flow/local-click comparison describes the **legacy mode**, selectable with `meal_states.enabled: false`, and the unchanged temporal benchmark:

Tracking preserves component IDs using component-local Lucas–Kanade optical flow, forward/backward consistency, RANSAC partial affine transforms, and an appearance residual. It runs on CPU and stores compressed mask snapshots on disk. Backward stepping restores snapshots; edits invalidate predictions from that checkpoint onward, then replay proceeds sequentially. No frames are deliberately skipped to meet a playback rate.

Low confidence marks a component UNCERTAIN and logs `tracking_uncertain`. That state remains flagged until the researcher reviews it. Masks can be corrected/reinitialized with E. This tracker propagates mask shape; it cannot reliably discover new boundaries after removal or splitting. Use C/B to correct those boundaries while keeping the semantic identity. Sample associations and original coordinates never change retroactively.

The comparison baseline estimates a conservative camera translation from background flow outside the sampled region, warps the before state into **after-frame coordinates**, and evaluates the union of the aligned before/current component masks plus a configurable margin. It blurs the images, thresholds the maximum absolute color-channel difference, removes tiny connected regions, and computes:

```text
change_score = retained changed pixels / evaluated pixels
change_detected = change_score >= threshold AND at least one changed pixel
```

Thresholds, blur size, margin, alignment limit, and minimum region area are configurable. The before/after mask symmetric difference is also logged. Missing background alignment leaves a raw difference with `comparison_valid: false`. Uncertain endpoint tracking also marks the comparison invalid for interpretation; scores/masks are still exported for inspection. The magenta overlay appears only on the after frame of the most recent completed sample, so it is not misleadingly projected onto another time.

UNKNOWN samples compare a local circle around the clicked position, explicitly logged as `region_type: local_circle`; this never assigns a component. The system does not infer cutting/scooping/removal classes. “VISUAL CHANGE DETECTED” is a neutral appearance statement.

## Simulated molecular results

`sensor_simulation.py` never receives images, masks, or change scores. Supported modes:

- `random`: seeded draws with configurable NEGATIVE/POSITIVE/INVALID probabilities that must sum to one.
- `predefined`: independent per-label sequences. Labels are case-insensitive; `'*'` is an optional shared fallback sequence for unspecified labels. Exhaustion returns `exhausted_result` (default INVALID), without wrapping or silently drawing a random value.

```yaml
sensor:
  mode: predefined
  sequences:
    chicken: [NEGATIVE, NEGATIVE, POSITIVE]
    rice: [NEGATIVE, NEGATIVE]
    '*': [INVALID]
  exhausted_result: INVALID
```

In event-based mode a result is drawn once after successful ENTER confirmation; pending/aborted events have `PENDING` rather than an invented reading. Only confidently inferred origins select a label-specific sequence; ambiguous, uncertain, and unknown results use the UNKNOWN/fallback sequence. The legacy mode draws on SPACE as before. Reset starts a new seeded simulator. Sensor configuration cannot change segmentation or comparison.

## Saved trials

Every launch allocates a new trial directory; reset creates another one instead of deleting previous work. Records are written immediately at sample start and completion, with atomic JSON/CSV replacement. Pending events have null change values, not false values. Normal exit retains incomplete events as `status: aborted` and captures a preview.

```text
outputs/
  trial_001/
    trial.json         # full config, model commits/device, versions, samples, mask revisions
    samples.csv        # one row per explicit event, including aborted events
    events.jsonl       # wall-clock actions, corrections, uncertainty, trial lifecycle
    preview.png        # final rendered interface
    frames/            # clean before/after source frames and initial frame
    masks/             # proposed/accepted/edited component masks, per-sample masks
    change_masks/      # binary PNG masks, in each sample's after-frame image coordinates
    meal_states/       # immutable endpoint RGB/mask references, geometry, segmentation provenance
    tracking_cache/    # per-frame compressed masks/IDs/confidence for deterministic seeking
```

The demo config places trials in `outputs/demo/`. `change_preview.png` is an additional scripted-demo artifact. JSON file references are relative to the trial directory. CSV contains the requested trial/sample/time/frame/position/component/result/change columns plus capture references, event status, after-frame index, association status, and comparison validity. `trial.json` contains all SampleEvent fields, ambiguous candidate IDs, comparison metadata, and all component correction snapshots.

Timestamps are source seconds (`frame_index / fps`), with zero-based frame numbers. Wall-clock events use UTC ISO timestamps separately. Event-based sample coordinates/origin regions belong only to the referenced historical BEFORE state. Markers appear only at that frame and are never copied onto later split pieces. Component IDs are scoped to a MealState. History paging includes completed and aborted events.

## Code and extension points

```text
src/
  app.py                 # orchestration, CLI, playback and keyboard routing
  video_source.py        # file/image-sequence source and synthetic source
  interfaces.py          # seven structural Protocol interfaces
  models.py              # Frame, FoodComponent, SampleEvent, ChangeResult
  segmentation.py        # real pretrained, manual, and explicit demo backends
  tracking.py            # CPU optical flow and deterministic disk timeline
  sampling.py            # explicit events, coordinate association, state capture
  sensor_simulation.py   # independent seeded/predefined result simulation
  change_detection.py    # aligned regional RGB difference
  data_logger.py         # trial artifacts and durable records
  mask_editor.py         # manual polygons and identity-preserving corrections
  ui.py                  # overlays and side panel rendering
  demo.py                # scripted synthetic integration exercise
```

The ports are `VideoSource`, `SamplePositionProvider`, `SampleTrigger`, `FoodSegmenter`, `FoodTracker`, `SensorSimulator`, and `ChangeDetector`. `ResearchApplication` accepts an injected source, segmenter, position provider, trigger, tracker, sensor factory, and change detector. Defaults use prerecorded input, mouse, and SPACE. Future ArUco, presenter, and overhead-camera adapters should implement those ports and feed the same event flow. A future buffered stream can report `frame_count=None` and `supports_seeking=False`; it must retain the previous/current frame for indexed tracking reads, or spool frames to disk to offer backward seeking. Those hardware adapters are deliberately not implemented in V1.

## Validation and limits

```bash
python -m pytest -q
python -m src.app --demo --headless --config configs/demo.yaml
python -m src.app --demo --config configs/demo.yaml --gui-smoke-frames 10
```

Tests do not load large models. They cover coordinate/overlap mapping, explicit event creation, sensor sequences/seeds, known synthetic change ratios, camera translation, logging, immutable associations, tracking identity/backward seeks, manual correction, UI event routing/reset, image sequences, MP4 decoding, and full demo exports. Actual model inference and a macOS desktop-window smoke were also exercised; see [VALIDATION.md](VALIDATION.md).

Known limits: food recognition can miss foods or assign the wrong candidate; uncertainty values are heuristics, not calibrated probabilities. Classical mask tracking can drift under hands, fast motion, homogeneous foods, deformation, or splits; a new boundary requires review. Manual ENTER confirms clean endpoints—the software does not verify that hands have disappeared. Lighting, shadows, component motion, uncorrected registration, and occlusion can produce visual differences. Alignment handles translation only. Video timestamps assume constant frame rate; convert variable-frame-rate recordings before a timing-sensitive study. Disk caches grow with visited frame count, and long/large recordings may play slower than their recorded rate. Trial reopening/recovery into an interactive session and crash-proof journaling are outside V1. A hard process kill leaves the latest durable records, potentially marked active/pending; use Q/ESC for a finalized trial.

No molecular sensing, hidden-ingredient recognition, safety decisions, sampling recommendations, 3D/depth, model training, hardware input, or deployment is implemented.

## Automated Dataset Testing

The existing application now has a separate headless preparation and benchmarking workflow. It reuses `GroundedSAM2Segmenter`, existing model configuration/device handling, and `OpticalFlowFoodTracker`; it does not replace the interactive application or generate molecular SampleEvents.

Install the optional benchmark stack:

```bash
python -m pip install -r requirements-benchmark.txt
```

The dataset stack is pinned to `datasets==4.0.0` and `pyarrow==21.0.0`. Model dependencies retain the existing pins. The Hugging Face API handles dataset files and class-map downloads; no per-image URL list or manual annotation is required.

Run the two main commands from the project directory:

```bash
python -m tools.prepare_test_data --dataset foodseg103 --num-cases 10
python -m tools.run_benchmark --dataset foodseg103 --headless
```

The actual source is the public [EduardoPacheco/FoodSeg103 distribution](https://huggingface.co/datasets/EduardoPacheco/FoodSeg103), pinned to revision `34e1208e14bc3595d544fc8c3f3c6673253fd9ef`, using its `validation` split. The distribution declares Apache-2.0 and supplies `image`, indexed `label`, `classes_on_image`, `id`, and `id2label.json`. The implementation derives classes from the actual mask pixels rather than trusting class-list metadata. Background 0 and ignore index 255 are excluded. Its original research is [A Large-Scale Benchmark for Food Image Segmentation](https://arxiv.org/abs/2105.05409).

Preparation uses a seeded permutation of the validation set and prefers examples with at least two visible annotated classes. It scans up to the configured limit, using simpler examples only if necessary. The validation split is materialized through the dataset API (rather than leaving a partially consumed remote stream), which avoids an observed native Arrow shutdown hang on the development Mac. Training data are not needed. Downloads use the configured `.cache/datasets` directory; prepared artifacts can be reused offline. Selection favors multi-class images and a small run is not an unbiased full-dataset estimate.

For each case, preparation writes:

```text
data/benchmarks/foodseg103/
  id2label.json
  manifest.json
  case_001/
    source.jpg
    ground_truth.png
    labels.json
    config.yaml
    input.mp4
    transformations.json
```

`labels.json` contains the automatically derived candidate labels. **These are oracle candidate lists:** class presence is supplied by the annotation, so this tests prompted localization/segmentation conditional on known candidates, not unrestricted ingredient discovery. The model receives only RGB pixels and this list. GT masks enter benchmark setup and the evaluator only; the runner opens them after prediction, and after an entire tracking trajectory for temporal evaluation. Unit tests check this order. GT masks never initialize the tracker or correct it during benchmarking.

Images larger than 768 pixels on their longest side are resized by default, with identical explicit geometry applied to the GT mask using nearest-neighbor interpolation. Original/prepared sizes and file hashes are recorded. `input.mp4` repeats the prepared image for five seconds at ten FPS. Odd dimensions are padded on the bottom/right for video codecs; padding is excluded from temporal evaluation. Generated application configs can also be opened manually with `python -m src.app --config data/benchmarks/foodseg103/case_001/config.yaml`.

The quick technical smoke test automatically prepares or loads two smaller public-dataset cases (384-pixel maximum dimension), loads the same real pretrained models, evaluates them, and writes comparisons:

```bash
python -m tools.run_benchmark --smoke
```

Smoke artifacts/results use `_smoke/` subdirectories and remain separate from the normal benchmark. If normal prepared cases exist, smoke preparation derives its small cases from those local public-dataset images; otherwise it obtains them through the same dataset loader. Matching prediction caches can be reused; use `python -m tools.run_benchmark --smoke --force` to explicitly exercise weight loading and fresh inference again. Empty model predictions are valid zero-score evaluations, not setup errors. Exit status is 0 for completed evaluations, 1 for case/frame failures, 2 for setup/configuration errors, and 130 for interruption. Smoke success verifies software operation; it does not require or imply a particular recognition score.

Useful options:

```bash
python -m tools.prepare_test_data --num-cases 10 --seed 42 --synthetic-videos
python -m tools.prepare_test_data --force-redownload
python -m tools.run_benchmark --limit 10 --device cpu --output results/
python -m tools.run_benchmark --force
python -m tools.run_benchmark --temporal --limit 2 --variants pan zoom rotation occlusion
```

`configs/benchmark.yaml` configures the dataset, selection, geometry, synthetic transforms, output/cache paths, and evaluation policy. Paths resolve relative to that YAML file; CLI `--output` resolves relative to the working directory. `inference.app_config` optionally points to an existing application YAML to reuse alternative model/threshold settings; model configuration is not copied into a second benchmark-only model implementation. Existing interactive configs remain unchanged. The benchmark is always headless; `--headless` is accepted for clarity.

**Static outputs and metrics.** Every case gets `prediction_overlay.png`, `ground_truth_overlay.png`, a three-panel source/GT/prediction `comparison.png`, `metrics.json`, `predicted_masks/`, and `logs.txt` under `results/foodseg103/case_###/`. The masks include original component instances and per-label semantic unions with an index JSON. Multiple instances sharing a label are unioned for scoring; instance records remain separate. Labels are matched by case/whitespace/underscore normalization only. There is no fuzzy semantic or spatial matching: `chicken` and `chicken duck` remain different.

For each semantic class, IoU is TP/(TP+FP+FN), Dice/F1 is 2TP/(2TP+FP+FN), precision is TP/(TP+FP), and recall is TP/(TP+FN). Main case means are macro averages over the union of present GT and predicted foreground classes, so unexpected predicted labels are penalized. GT-only mean IoU and micro pixel metrics are also saved. Background is excluded as a scored class, but predictions on background count as foreground false positives; ignored pixels are excluded. Overlapping predictions are evaluated as independent one-vs-rest class masks and their overlap count is reported. Different-resolution predictions are resized only when aspect ratios agree, with the operation recorded; incompatible geometry fails explicitly.

`num_predicted_classes` counts nonempty predicted class unions. Missed classes have no correctly labeled overlap; unexpected classes are predicted labels absent from visible GT. The aggregate detection count uses any correctly labeled overlap, while per-case output separately counts classes reaching IoU 0.5. These counts are not instance detection AP. Oracle prompts naturally constrain possible unexpected labels; pixel precision/IoU still expose spatial false positives.

`summary.csv` and `summary.json` retain every attempted case, including errors and empty predictions. Terminal output reports successful/failed counts, mean IoU/Dice, detected GT class occurrences, and missed labels. Means over successful evaluations and an additional failure-penalized IoU are distinguished; failed cases retain null metrics and error details. Summaries are saved after each case so interrupted runs retain completed work. Scores are never fabricated for missing/corrupt data.

**Prediction caching.** The cache records input-content hashes, ordered labels, model IDs/checkpoint revisions, model settings/config hashes, selected device, implementation hashes, relevant library versions, actual model/device metadata, and original inference time. Matching predictions can be reused without loading weights again; metrics are always recomputed against current GT. `--force` bypasses reuse. Checkpoints with unresolved revisions such as `main` disable prediction caching, avoiding silently stale weights. Corrupt cache entries are ignored and regenerated. Prepared inputs also have content checksums; `--force-redownload` rebuilds preparation and requests fresh dataset downloads. `execution_time_seconds` distinguishes cache lookup/current work from the saved original model-inference duration.

**Temporal stress tests.** `--synthetic-videos` additionally creates `static.mp4`, `pan.mp4`, `zoom.mp4`, `rotation.mp4`, and `occlusion.mp4`, with deterministic mild transformation metadata. Pan reaches 3% displacement, zoom reaches 1.06x, rotation reaches four degrees, and a neutral rectangle crosses the meal during the middle of the occlusion clip. Parameters are configurable. GT undergoes the same known geometry with nearest-neighbor transforms; occluded pixels are excluded from visible-mask scoring. Changing transform code/settings requires re-preparation, preventing silent image/annotation misalignment.

`--temporal` initializes the unchanged existing tracker from its own frame-zero model predictions, processes every frame sequentially, and evaluates at `frame_stride` intervals plus the final processed frame. `max_frames` limits how many source frames are processed. No annotations are used for initialization or correction. Reports include per-frame IoU, average temporal IoU, uncertainty, empty/lost masks, low-IoU possible drift, algorithm label/ID events, raw large-appearance differences, known synthetic occlusion, and disconnected GT regions. Disconnected semantic regions are not asserted to be instance splits. A temporal change-agreement diagnostic compares predicted and GT class-mask changes at fixed image coordinates; it is background-dominated and does not replace per-frame IoU or establish motion-compensated tracking accuracy. Representative low-IoU/uncertain frame comparisons are saved up to the configured limit. `temporal_summary.json/csv` are separate from static scores.

Neither FoodSeg103 nor the verified BenchSeg mask format establishes persistent instance IDs. Reports therefore set instance-ID accuracy/switch metrics to unavailable/null. Internal component IDs remaining constant is an algorithm diagnostic, not ground-truth identity accuracy.

**Annotated tracking videos.** Export human-viewable MP4s automatically with the temporal benchmark:

```bash
python -m tools.run_benchmark --temporal --limit 2 --render-videos
```

If motion variants have not been prepared yet, first run `python -m tools.prepare_test_data --synthetic-videos`. `--render-videos` implies temporal evaluation and enables prediction-mask persistence; it does not change the tracker, evaluation stride, thresholds, or metric calculations. The exported movie covers every processed frame, at the source FPS, up to the existing `max_frames` limit. Rendering is a separate pass after evaluation and does not modify `metrics.json`.

For each case, outputs are:

```text
results/foodseg103/case_001/temporal/
  static_tracking.mp4
  pan_tracking.mp4
  zoom_tracking.mp4
  rotation_tracking.mp4
  occlusion_tracking.mp4
  pan/
    metrics.json                 # existing benchmark metrics, unchanged by rendering
    tracking_render.json         # output path, codec, state/color and replay provenance
    tracking_frames/
      manifest.json
      <cache-key>.npz            # masks, IDs, labels, confidence/uncertainty for EVERY frame
```

Each movie shows the original frame with transparent tracked masks, directly labeled food names and stable component IDs, consistent colors by ID, the transformation, zero-based frame number/time, and a status legend. UNCERTAIN comes directly from the stored tracker/model flag. LOST means a component mask is empty or its ID is absent; a cross/label uses its last known location rather than inventing a new position. IoU is displayed only at frames that were actually scored; intervening frames explicitly say “not scored.” Header/status bands are added outside the original image so food is not cropped to fit the annotations.

Render existing results for one case without model inference or metric recomputation:

```bash
python -m tools.render_tracking --case case_001
# Optional selection or custom existing results/config:
python -m tools.render_tracking --case case_001 --variants pan occlusion
python -m tools.render_tracking --case case_001 --config configs/benchmark.yaml --output results/
```

The standalone renderer uses the recorded benchmark settings and existing source videos. Earlier benchmark caches store only scored-frame masks. On the first export, the renderer seeds the **unchanged existing OpenCV tracker** with its saved frame-zero prediction, replays missing frames, and checks IDs, labels, masks, confidence, and uncertainty against every available cached checkpoint. It never holds or interpolates a sparse mask across intervening frames. Complete per-frame masks are then persisted locally, so subsequent exports need neither replay nor model weights. If the global prediction cache is unavailable, saved predicted-mask PNGs can supply checkpoints; persisted full-frame archives also work independently of both. Missing initial predictions, mismatched replay checkpoints, changed source content, or incompatible mask geometry produce actionable errors instead of misleading videos.

MP4 export uses the existing OpenCV dependency with MPEG-4 Part 2 (`mp4v`), even frame dimensions, and source FPS. Writers are closed before publication and every exported frame is decoded to validate frame count, dimensions, and FPS. Native macOS QuickTime Player playback was also checked during implementation. No GUI or new video-encoding dependency is required. Rendering provenance is separate from benchmark scores; these movies visualize the existing results rather than improving tracking or establishing new accuracy claims.

**Real food-video adapter.** BenchSeg download accessibility, annotation code, and licensing availability were investigated. Its official dataset link required Microsoft authentication here, and accessible release pages did not establish dataset-use terms. A tested local adapter is provided, with exact placement, verified binary-foreground format, access limitation, and commands in [docs/BENCHSEG.md](docs/BENCHSEG.md). Actual BenchSeg videos were not downloaded/evaluated, and this does not block FoodSeg103. Use the `BenchmarkDataset` methods in `src/benchmarking/datasets.py` to add another verified release later. Preserve the separation between RGB/labels for inference and annotations for evaluation.

FoodSeg103 tests prompted semantic food recognition/localization and segmentation. Static repeats and synthetic transforms do **not** validate actual cutting, sampling behavior, food removal, real hand/tool occlusion, or molecular sensing. Those require real manipulation videos later. The goal is to locate engineering failures before that stage, not establish that the final system works perfectly. Benchmark results are not directly comparable with standard full FoodSeg103 leaderboards because of oracle labels, subset selection, resizing, and this model/metric policy.

**Test an unannotated personal recording.** The real-video driver processes every frame by default, reusing the same segmentation cache and unchanged optical-flow tracker:

```bash
python -m tools.test_video --video /path/to/meal.mp4 \
  --labels rice broccoli "tofu with sauce" "fried chicken" \
  --output results/real_videos/meal/raw
```

The lunch recording tested locally uses a 540×960 working copy of `IMG_2807.MOV`, retaining all 863 frames at 30 FPS. Its exact reusable commands are:

```bash
python -m tools.test_video --config configs/lunch_IMG_2807.yaml \
  --output results/real_videos/lunch_IMG_2807/raw
python -m tools.test_video --config configs/lunch_IMG_2807.yaml \
  --output results/real_videos/lunch_IMG_2807/reviewed \
  --reviewed-components component_01 component_04 component_09 component_13
```

Each output directory contains `tracking.mp4`, `summary.json`, `tracking_diagnostics.csv`, initial proposal/mask images, and disk-backed per-frame masks in `tracking_frames/`. Repeating the same command re-renders completed matching tracking data without loading model weights or rerunning tracking. `--force` recomputes; `--max-frames N` explicitly limits a run. The reviewed command rejects other proposals and acknowledges initial uncertainty, matching acceptance in the interactive application; it does not redraw masks or reset later uncertainty. Review IDs must come from inspecting that recording's own proposals, rather than copying IDs across recordings.

These recordings have no ground-truth annotation: the driver exports no IoU/accuracy scores and creates no molecular SampleEvents or allergen results. Confidence, uncertainty, persistent IDs, and nonempty masks are diagnostics rather than correctness guarantees. See the local findings and visual evidence in `results/real_videos/lunch_IMG_2807/REPORT.md`. To review masks and explicitly perform before/after sampling interactions in the application, use `python -m src.app --config configs/lunch_IMG_2807.yaml`.
