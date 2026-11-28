# Benchmarking and optical-flow baseline

These optional dataset/temporal benchmarks are separate from live-study setup. For a new researcher running the camera experiment, use [Getting started](GETTING_STARTED.md).

**Supporting validation tooling.** Static evaluation uses Grounding DINO plus SAM image masks. Temporal evaluation and `tools.test_video` use the legacy optical-flow baseline, even if an application config specifies SAM 2. They do not evaluate the preferred SAM 2 video predictor. For that workflow, see [SAM2_TRACKING.md](SAM2_TRACKING.md); architecture is documented in [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md).

Commands run from the repository root. Preparation can download datasets, and benchmark cache misses can run ML; standalone rendering does not run segmentation. This guide contains operating instructions, not a new validation report.

The repository has a separate headless preparation and benchmarking workflow. It reuses `GroundedSAM2Segmenter`, existing model configuration/device handling, and `OpticalFlowFoodTracker`; it does not replace the interactive application or generate molecular SampleEvents.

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

`--temporal` initializes the legacy optical-flow baseline tracker from its own frame-zero model predictions, processes every frame sequentially, and evaluates at `frame_stride` intervals plus the final processed frame. `max_frames` limits how many source frames are processed. No annotations are used for initialization or correction. Reports include per-frame IoU, average temporal IoU, uncertainty, empty/lost masks, low-IoU possible drift, algorithm label/ID events, raw large-appearance differences, known synthetic occlusion, and disconnected GT regions. Disconnected semantic regions are not asserted to be instance splits. A temporal change-agreement diagnostic compares predicted and GT class-mask changes at fixed image coordinates; it is background-dominated and does not replace per-frame IoU or establish motion-compensated tracking accuracy. Representative low-IoU/uncertain frame comparisons are saved up to the configured limit. `temporal_summary.json/csv` are separate from static scores.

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

The standalone renderer uses the recorded benchmark settings and existing source videos. Earlier benchmark caches store only scored-frame masks. On the first export, the renderer seeds the **legacy optical-flow baseline tracker** with its saved frame-zero prediction, replays missing frames, and checks IDs, labels, masks, confidence, and uncertainty against every available cached checkpoint. It never holds or interpolates a sparse mask across intervening frames. Complete per-frame masks are then persisted locally, so subsequent exports need neither replay nor model weights. If the global prediction cache is unavailable, saved predicted-mask PNGs can supply checkpoints; persisted full-frame archives also work independently of both. Missing initial predictions, mismatched replay checkpoints, changed source content, or incompatible mask geometry produce actionable errors instead of misleading videos.

MP4 export uses the existing OpenCV dependency with MPEG-4 Part 2 (`mp4v`), even frame dimensions, and source FPS. Writers are closed before publication and every exported frame is decoded to validate frame count, dimensions, and FPS. Native macOS QuickTime Player playback was also checked during implementation. No GUI or new video-encoding dependency is required. Rendering provenance is separate from benchmark scores; these movies visualize the existing results rather than improving tracking or establishing new accuracy claims.

**Real food-video adapter.** BenchSeg download accessibility, annotation code, and licensing availability were investigated. Its official dataset link required Microsoft authentication here, and accessible release pages did not establish dataset-use terms. A tested local adapter is provided, with exact placement, verified binary-foreground format, access limitation, and commands in [BENCHSEG.md](BENCHSEG.md). Actual BenchSeg videos were not downloaded/evaluated, and this does not block FoodSeg103. Use the `BenchmarkDataset` methods in `src/benchmarking/datasets.py` to add another verified release later. Preserve the separation between RGB/labels for inference and annotations for evaluation.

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
