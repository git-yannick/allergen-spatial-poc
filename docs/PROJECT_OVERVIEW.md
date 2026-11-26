# Project purpose

This is an offline HCI research prototype for repeated food-allergen sampling. Computer vision supplies visible food regions, semantic labels, and spatial context. Explicit researcher actions create samples; a separate simulator supplies molecular-sensor results. RGB does not determine allergen content or food safety.

This is the authoritative architecture overview for the inspected repository. Audit date: 2026-11-15. It describes implemented call paths, with the current research direction distinguished from older defaults. The audit used source inspection, import/reference searches, existing small reports, and AST parsing only. No models, videos, datasets, or runtime tests were run during that audit. See [CLEANUP_PLAN.md](CLEANUP_PLAN.md) for classification details and proposed maintenance work.

Live-camera update, 2026-11-24: the study application now has an optional `webcam` runtime with generic OpenCV capture, independent preview and the frozen CUTIE MPS candidate. Its built-in-camera software validation and setup instructions are in [LIVE_CAMERA_PIPELINE.md](LIVE_CAMERA_PIPELINE.md). The recorded-video and dry-run paths remain available.

# Current technical goal

Reliable semantic food-component recognition and continuous visual tracking:

**Known labels → initial proposals and masks → one-time researcher review → confirmed components → official SAM 2 video tracking → stable semantic IDs → corrections/diagnostics → annotated video.**

The preferred command is `python -m tools.track_food`. The measured headless study preset is [configs/lunch_sam2_study.yaml](../configs/lunch_sam2_study.yaml); native interactive review uses [configs/lunch_sam2_optimized.yaml](../configs/lunch_sam2_optimized.yaml). See [SAM2_OPTIMIZATION.md](SAM2_OPTIMIZATION.md) for active timing, resolution, diagnostics and correction validation. Its CLI defaults to `sam2_video`. However, [src/config.py](../src/config.py) still defaults to `optical_flow`, `tracking_only: false`, and `meal_states.enabled: true`. Running `src.app` or the installed `food-sampling` command without the SAM config therefore enters a different research workflow. No defaults were changed in this audit.

# High-level architecture

```text
Video/image sequence + known food labels + application YAML
                       |
 tools.track_food --review -> HeadlessInference (first-frame cache)
                       |       -> Grounding DINO boxes, one pass per label
                       |       -> Transformers SAM 2.1 image masks
                       v
 filter_proposals -> ResearchApplication / polygon editor -> explicit acceptance
                       |                                  |
                       |                         stable_initial_ids
                       |                                  |
                       +---- accepted initialization PNGs + index.json
                                                          |
             interactive timeline OR headless continuous_tracking
                                                          |
                      ConfiguredTracker -> official SAM2VideoTracker
                                                          |
                     persistent semantic IDs + per-frame masks
                                                          |
                         diagnostics / explicit corrections
                                                          |
                  cached frames -> annotated MP4 + JSON/CSV

Other retained branches:
  OpticalFlowFoodTracker -> legacy playback / real-video / temporal benchmark
  Explicit BEFORE/AFTER -> fresh endpoint segmentation -> MealState analysis
  Cached MealStates + RGB background -> held-snapshot event video
  FoodSeg103 / local BenchSeg -> benchmark runners -> metrics / comparisons
```

The code is a flat Python package named `src`, with CLI modules in `tools` and checkout utilities in `scripts`. There is no server or complex GUI. The desktop interface uses OpenCV.

Important existing structure, excluding generated-file detail:

```text
src/
  app.py, config.py, models.py, interfaces.py
  segmentation.py, proposal_selection.py, tracking_review.py
  tracking_backends.py, sam2_tracking.py, sam2_timeline.py
  continuous_tracking.py, tracking.py
  video_source.py, ui.py, mask_editor.py, data_logger.py
  sampling.py, sensor_simulation.py, change_detection.py, demo.py
  meal_sampling.py, meal_matching.py, meal_analysis.py
  meal_validation.py, meal_visualization.py, meal_video.py
  benchmarking/
    common.py, config.py, inference.py, datasets.py, preparation.py
    video.py, metrics.py, runner.py, temporal.py
    real_video.py, visualization.py, tracking_rendering.py
tools/              # tracking, review, validation, rendering, benchmark CLIs
scripts/            # check_models.py, make_demo.py
configs/            # examples, two lunch modes, explicit events, benchmark
tests/              # model-free unit/integration tests, including video fixtures
docs/               # architecture, SAM guide, research and validation records
data/README.md      # source documentation; other data subtrees contain inputs
.cache/             # downloaded weights/data and prediction caches
outputs/            # interactive trial records
results/            # validation/benchmark masks, movies, reports
```

# Main runtime workflow

1. **Read source and config.** `tools.track_food.main` loads YAML through `src.config.load_config`, applies its backend/device overrides, and opens `FileVideoSource`. Config file paths resolve relative to the YAML; CLI output paths resolve from the working directory.
2. **Obtain initial masks.** In `--review`, its `InitialSegmenter` adapter loads `--proposals` / `--initial-masks`, or invokes `HeadlessInference.predict` on frame zero. On a cache miss, `GroundedSAM2Segmenter` runs text-guided detection for each known label, label-specific box NMS, then box-prompted image segmentation. This stage does not analyze subsequent tracking frames.
3. **Filter and review.** `filter_proposals` ranks geometry/coherence/area/confidence and suppresses same-label near duplicates. Conflicting labels remain uncertain. `ResearchApplication` starts paused in review; `MaskEditor` supports rejection, replacement, and addition. Researcher acceptance is explicit. Headless `--prepare-review` exports a pending review JSON instead; `--review-file` requires explicitly accepted decisions.
4. **Establish identities.** `stable_initial_ids` normalizes configured aliases, checks accepted overlap/labels, and assigns `component_01`, etc., in configured semantic order. Accepted initialization is exported as PNG masks with `index.json`. Headless `load_initial_masks` also canonicalizes IDs/order, but treats the supplied masks as already reviewed; it does not repeat all review validation.
5. **Initialize official video tracking.** `ConfiguredTracker` selects `SAM2VideoTracker`. The tracker maps stable string IDs to official integer object IDs, initializes official predictor state once, and seeds masks with `add_new_mask`. Labels come from the accepted registry.
6. **Propagate and diagnose.** `propagate_in_video` supplies sequential masks. Output rows are associated by object ID, never by row position. `TrackingDiagnostics` produces `TRACKING`, `UNCERTAIN`, or `LOST`; missing IDs yield empty masks. Checks do not modify masks or generate new semantic predictions.
7. **Correct when needed.** The interactive `SAM2TrackingTimeline` supports cached backward viewing, mask changes, and positive/negative points on existing objects. It updates the same official state and invalidates future output snapshots. Headless runs accept scheduled corrections through `--corrections`. These are explicit researcher inputs, not automatic rediscovery.
8. **Persist and render.** Interactive runs save a `trial_###` with cached visited frames; the `tools.track_food --review` wrapper renders those frames when it exits. Headless `run_continuous_tracking` saves all processed masks, diagnostics, summary, and `tracking.mp4`. Completed matching headless caches can be rendered again without propagation. Cache misses can run the full tracker.

Interactive playback advances inference synchronously. Source FPS controls movie timing; it does not imply inference runs at that speed. `src.app` directly uses its segmenter rather than the tracking CLI's first-frame cache adapter, and does not perform that wrapper's automatic MP4 export on exit.

# Main modules

Statuses below describe responsibility in the preferred workflow. A retained experimental subsystem can still be imported by the shared app. Status is not permission to remove files. Mixed files are classified by their current indispensable role; older symbols are identified separately.

| Module | Responsibility | Status |
| --- | --- | --- |
| `tools/track_food.py` | Preferred CLI: review, reviewed initialization, tracking, corrections, reuse | CORE |
| `src/app.py` | Shared desktop controller; review, playback, sampling branches | CORE |
| `src/config.py`, `src/models.py` | Defaults/validation and frame/component/state/event records | CORE |
| `src/video_source.py` | Indexed video, still-image, image-sequence input; demo source | CORE |
| `src/segmentation.py` | Grounding DINO + image SAM; manual/demo alternatives | CORE |
| `src/proposal_selection.py`, `src/tracking_review.py` | Filtering, acceptance, initial IDs, identical-run reuse | CORE |
| `src/tracking_backends.py`, `src/sam2_tracking.py` | Backend selection, official SAM adapter, diagnostics | CORE |
| `src/sam2_timeline.py` | Interactive cached seeking and SAM corrections | CORE |
| `src/continuous_tracking.py` | Headless sequential tracking, short ranges, explicit correction and export | CORE |
| `src/tracking_source.py`, `src/tracking_performance.py` | Bounded range/resize view, original-coordinate prompts and active-time measurements | CORE |
| `src/tracking.py` | Shared `TrackingTimeline` serializer/base; also legacy optical flow | CORE |
| `src/ui.py`, `src/mask_editor.py`, `src/data_logger.py` | Desktop display, review polygons, durable trial artifacts | CORE |
| `src/benchmarking/inference.py`, `common.py` | Shared first-frame cache, hashes, JSON/image helpers | CORE |
| `src/benchmarking/real_video.py` | Shared `DiskTrackingFrames`; also legacy real-video runner | CORE |
| `src/benchmarking/visualization.py`, `tracking_rendering.py` | Shared prediction PNGs, colors, tracking MP4 exporter | CORE |
| `src/benchmarking/metrics.py` | Shared semantic-mask union; benchmark metric implementation | CORE |
| `src/benchmarking/config.py`, `datasets.py`, `preparation.py`, `video.py`, `runner.py`, `temporal.py` | Dataset/config adapters, synthetic preparation, static and optical-flow temporal evaluation | SUPPORTING |
| `tools/prepare_test_data.py`, `run_benchmark.py`, `render_tracking.py` | Dataset/benchmark tooling and cached temporal rendering | SUPPORTING |
| `tools/compare_tracking.py` | Side-by-side comparison of existing annotated movies | SUPPORTING |
| `scripts/check_models.py`, `scripts/make_demo.py`, `src/demo.py` | Model smoke inspection and deterministic demo fixtures | SUPPORTING |
| `tools/test_video.py` | Earlier optical-flow real-video validation CLI | LEGACY BUT USEFUL |
| `src/sampling.py`, `src/change_detection.py` | Explicit events and older position/RGB comparison; base classes reused by MealState mode | EXPERIMENTAL |
| `src/sensor_simulation.py` | Configurable simulated sensing for the secondary sampling experiments | SUPPORTING |
| `src/meal_sampling.py`, `meal_matching.py`, `meal_analysis.py` | Endpoint state lifecycle, conservative correspondence and sample-origin heuristics | EXPERIMENTAL |
| `src/meal_validation.py`, `meal_visualization.py`, `meal_video.py` | Explicit-pair validation, saved-state exports, held-snapshot movie | EXPERIMENTAL |
| `tools/test_meal_states.py`, `render_meal_state_video.py` | Endpoint research CLIs | EXPERIMENTAL |
| `src/interfaces.py` | Seven structural protocols, no static importers or active type-check configuration found | UNCLEAR |
| `configs/lunch_sam2.yaml`, `lunch_sam2_optimized.yaml`, `lunch_sam2_study.yaml`, `lunch_sam2_corrections.yaml` | Conservative/native/study SAM presets and explicit local correction example | CORE |
| `configs/benchmark.yaml`, `demo.yaml` | Supporting benchmark/demo settings | SUPPORTING |
| `configs/lunch_IMG_2807.yaml`, `lunch_events.yaml` | Lunch endpoint experiment, not superseded by SAM tracking | EXPERIMENTAL |
| `configs/example.yaml` | Earlier general sampling example; inherits current MealState defaults | LEGACY BUT USEFUL |
| `tests/`, `pyproject.toml`, `requirements*.txt`, `.gitignore`, `data/README.md` | Validation, packaging/dependencies, artifact policy and input instructions | SUPPORTING |
| `docs/SAM2_TRACKING.md`, `docs/MEAL_STATES.md`, `docs/BENCHMARKS.md`, `docs/BENCHSEG.md`, architecture/cleanup docs, README | Current scoped guides and concise navigation; secondary workflows are labeled | SUPPORTING |
| `VALIDATION.md`, `docs/BENCHMARK_VALIDATION.md`, `docs/TRACKING_VIDEO_VALIDATION.md`, `docs/demo-change.png` | Explicitly marked historical validation records and referenced demo asset | LEGACY BUT USEFUL |
| `AGENT_HANDOFF.md` | Initial handoff retained with a prominent historical header; not current architecture | LEGACY BUT USEFUL |
| `.venv/`, `.pytest_cache/`, `__pycache__/`, `.cache/`, generated data/output/result subtrees | Environment, downloaded inputs, caches, masks, movies, reports | GENERATED |

Documentation/help cleanup on 2026-11-15 clarified the preferred workflow and marked historical reports in place. Runtime defaults and config values remain unchanged. Benchmark operating details previously in README are preserved in [BENCHMARKS.md](BENCHMARKS.md).

The `benchmarking` directory is already a runtime dependency. In particular, deleting its legacy real-video module would also remove the current SAM runner's frame store. The `metrics → datasets` import also brings benchmark label normalization into ordinary initialization exports.

# Tracking backends

| Implementation | What it does and where it runs | Current role |
| --- | --- | --- |
| Official SAM 2 video predictor, `src/sam2_tracking.py` | Prompted multi-object video memory and mask propagation; `tools.track_food`, SAM-configured desktop app | Preferred continuous backend going forward; CLI default, not global app default |
| `OpticalFlowFoodTracker`, `src/tracking.py` | Component-local Lucas–Kanade flow, robust partial-affine mask warp, heuristic appearance confidence | Retained CPU baseline, explicit fallback, old app mode, `tools.test_video`, synthetic/BenchSeg temporal runner |
| `MealStateAnalyzer` + `meal_matching.py` | Fresh segmentation at explicit endpoints, ECC alignment, semantic/geometric matching, split/merge/ambiguity evidence | Separate experimental endpoint analysis; state-local IDs, not persistent video tracks |
| `meal_video.py` | Holds the last confirmed segmentation fixed in image coordinates until the next confirmed AFTER state | Visualization only; not a tracking backend |

SAM's two-frame CPU input loader changes loading/preprocessing, not propagation. Accelerator failure during initialization/propagation can migrate the same predictor state to CPU. Falling back to optical flow requires explicit `tracking.fallback_backend: optical_flow`; its default is null. The correction method is a separate path and does not wrap every prompt operation in the propagation fallback handler.

Optical-flow uncertainty is sticky until review/reinitialization; SAM diagnostics can recover after consecutive plausible frames (default three). Their confidence fields have different meanings. The temporal benchmark constructs optical flow directly, even if an app config names SAM; its scores are not SAM tracking scores.

# ML models

| Role | Default model/checkpoint | Loader and requirement |
| --- | --- | --- |
| DETECTION | `IDEA-Research/grounding-dino-tiny`, revision `a2bb814dd30d776dcf7e30523b00659f4f141c71` | Transformers `AutoModelForZeroShotObjectDetection` in `GroundedSAM2Segmenter`; needed for uncached automatic initialization/endpoints |
| IMAGE SEGMENTATION | `facebook/sam2.1-hiera-tiny`, revision `de431c4043854a71d8101e17995dfe596bf101a5` | Transformers `Sam2Model` / `Sam2Processor`, box prompts; separate image inference API |
| VIDEO TRACKING | Official SAM 2.1 Tiny `sam2.1_hiera_tiny.pt`, official config `configs/sam2.1/sam2.1_hiera_t.yaml` | Meta `build_sam2_video_predictor` in `SAM2VideoTracker`; required for uncached SAM propagation |

The official package is pinned in `requirements-sam2.txt` to commit `2b90b9f5ceec907a1c18123530e92e794ad901a4`. The image and video implementations use the same Tiny family but different APIs and checkpoint serialization. Transformers image weights alone do not satisfy the official video predictor.

Video configuration supports `tiny`, `small`, `base_plus`, and `large` with their corresponding official SAM 2.1 configs/checkpoint filenames, plus explicit local checkpoint/model-config overrides. Only Tiny has recorded local validation. Other sizes are supported configuration paths, not validated comparisons or automatically downloaded models.

Weights live under `.cache/huggingface/`. Initial recognition permits downloads unless `model.local_files_only` is true; both lunch configs set it true. The video checkpoint resolver always uses existing local files/Hugging Face cache. Tiny's implicit video revision comes from `model.segmenter_revision`; other sizes use a local cached default revision unless a checkpoint path is supplied. This image/video config coupling merits clarification later.

Recognition uses float32. Video precision is configurable; the study preset uses CUDA bfloat16/float16 or MPS float16 autocast, with float32 on CPU. Both paths select available CUDA → MPS → CPU for `auto`. Unavailable explicitly requested accelerators select CPU with a warning. Recognition retries inference failures on CPU; video propagation has its own state-preserving CPU migration. These are independent model instances. Saved masks/movie rendering and manual/demo modes do not need new pretrained inference. `HeadlessInference` currently checks the torch/device stack even before a prediction cache hit; loading cached proposals through `--proposals` avoids that prediction path.

# User interaction

`tools.track_food --review` opens an OpenCV window paused at initialization. TAB or clicking selects a component; L cycles candidate labels; Y assigns the selected candidate label before tracking. D rejects, V restores suppressed alternatives, and N draws a new initial component. C replaces an existing mask and B appends a polygon. Click vertices, right-click to undo, ENTER to commit, X to cancel. A accepts initialization.

After acceptance, P plays/pauses, arrow keys or comma/period step, O toggles overlays, E opens mask correction, and I/K accept a positive/negative correction click. Correct existing IDs with C/B then A. Tracking-only mode fixes the object registry: adding/deleting/relabeling objects after initialization is blocked, and SPACE/ENTER do not create samples. Q/ESC saves/closes; the tracking CLI then exports visited frames.

Headless review is also supported: `--prepare-review --proposals <dir>` writes `review.json` with `accepted: false`; accepted decisions can be consumed with `--review-file`. A pending review is not approval. `--initial-masks` instead takes already confirmed masks. `--reuse-tracking <run-dir>` verifies an identical source/settings/initialization and copies its movie/report; it is not an independent recognition/tracking evaluation and does not copy the per-frame mask archive.

# Other subsystems

- **Explicit sampling and simulated sensor:** `SampleController` handles pending/completed/aborted events. `ConfigurableSensorSimulator` supplies seeded random or predefined per-label results. No real molecular sensor or automatic sample-event detector is implemented.
- **MealState research:** `MealStateSampleController` captures fresh BEFORE/AFTER states only at researcher-selected endpoints, reusing an accepted state only for the exact same frame. `MealStateAnalyzer` combines bounded alignment, semantic/geometry changes, and conservative correspondence. Origin can be `INFERRED`, `UNCERTAIN`, `AMBIGUOUS`, or `UNKNOWN`. Historical sample associations are retained; component IDs are local to each state.
- **Event visualization:** `render_meal_state_video` reuses saved states/results; only RGB is decoded for the background. No intermediate segmentation, optical flow, alignment, or new sensor draw occurs. It switches on confirmed AFTER states and briefly highlights saved changes. Camera/object motion can misalign the held masks. The existing lunch results start at frame 300, leaving earlier frames background-only.
- **FoodSeg103:** preparation selects reproducible cases and derives candidate labels from annotations. Static evaluation measures prompted semantic localization/masks, not unrestricted ingredient recognition. Predictions precede GT access in the runner; GT masks do not initialize/correct tracking.
- **Temporal evaluation:** deterministic static/pan/zoom/rotation/occlusion variants exercise optical flow. All frames are tracked, selected frames scored. Optional rendering persists full masks, with verified optical-flow replay available for old sparse caches. This is synthetic stress testing, not actual manipulation or SAM accuracy validation.
- **BenchSeg:** a local binary-foreground sequence adapter exists. The guide records access/format limits; fixture tests are not a completed real-dataset evaluation.
- **Logging:** interactive `TrialLogger` writes atomic JSON/CSV snapshots, JSONL events, source frames, reviewed masks, MealStates, and timeline caches. Headless validation uses its own summary/CSV/frame-store records. There is no persisted official SAM inference-state resume.
- **Demo:** generated textured shapes, scripted events, and fixture masks test mechanics. They do not establish food-recognition quality. The optional study [live-camera adapter](LIVE_CAMERA_PIPELINE.md) is now implemented separately; mounted external-camera validation remains pending.

# Main commands

Run from the repository root with the project environment active (`source .venv/bin/activate` if it exists). Commands below are usage references; none were executed during this audit. The SAM setup is documented in [SAM2_TRACKING.md](SAM2_TRACKING.md).

Preferred interactive initialization, tracking, correction, and export:

```bash
python -m tools.track_food --config configs/lunch_sam2_optimized.yaml \
  --review --output outputs/lunch_sam2_review
```

Output: `outputs/lunch_sam2_review/trial_###/tracking.mp4` plus accepted initialization, trial log, and visited-frame cache. Add `--proposals results/real_videos/lunch_IMG_2807/raw/initial_proposals` to reuse the existing first-frame proposals. These local artifacts are absent from a clean source checkout unless provided separately.

Headless SAM tracking and automatic video export from existing reviewed masks:

```bash
python -m tools.track_food --config configs/lunch_sam2_study.yaml \
  --initial-masks results/real_videos/lunch_IMG_2807/reviewed/initial_tracking_masks \
  --benchmark --start-frame 0 \
  --output results/real_videos/lunch_IMG_2807/sam2_short_lowres
```

Output: `<output>/tracking.mp4`, `summary.json`, `tracking_diagnostics.csv`, `tracking_frames/`, and initial-mask exports. Repeating this exact command re-renders only if its complete cache matches; otherwise it runs tracking. `--force` recomputes. There is no separate fail-on-cache-miss SAM render-only command.

General desktop research app and synthetic demo:

```bash
python -m src.app --config configs/lunch_sam2.yaml
python -m src.app --demo --config configs/demo.yaml
```

The installed `food-sampling` command is an alias for `src.app:main`. For the preferred app plus automatic MP4 export, use `tools.track_food --review` above. For endpoint sampling, use `src.app --config configs/lunch_IMG_2807.yaml` instead.

Dataset preparation, benchmark, and rendering of existing benchmark results:

```bash
python -m tools.prepare_test_data --config configs/benchmark.yaml --synthetic-videos
python -m tools.run_benchmark --temporal --limit 2 --render-videos
python -m tools.render_tracking --case case_001
```

Preparation may download data; benchmarking may run ML. Temporal movies: `results/foodseg103/case_001/temporal/{static,pan,zoom,rotation,occlusion}_tracking.mp4`. The standalone renderer never segments; with sparse historical caches it may replay optical flow and verify saved checkpoints. These commands do not evaluate SAM video tracking.

Other meaningful entry points and their scope:

| Entry point | Purpose / important dependencies | Role |
| --- | --- | --- |
| `python -m tools.compare_tracking --old <mp4> --new <mp4> --output <mp4>` | OpenCV/NumPy composition of existing movies; no inference | SUPPORTING validation |
| `python -m tools.test_video --config configs/lunch_IMG_2807.yaml --output <dir>` | Cached Grounding DINO/image SAM initialization plus hardcoded optical flow; optional reviewed IDs | LEGACY BUT USEFUL validation; not SAM validation |
| `python -m tools.test_meal_states --config configs/lunch_IMG_2807.yaml --events configs/lunch_events.yaml` | Cached or fresh segmentation of explicit pairs; alignment/change/origin analysis | EXPERIMENTAL validation |
| `python -m tools.render_meal_state_video --config configs/lunch_IMG_2807.yaml --events configs/lunch_events.yaml --output results/lunch_event_based.mp4` | Existing endpoint exports plus OpenCV background composition | EXPERIMENTAL visualization; no new ML |
| `python -m scripts.check_models --image <image> --labels rice broccoli tofu` | Direct real-model segmentation smoke and trial preview; no prediction-cache wrapper | SUPPORTING development, may load/download models |
| `python -m scripts.make_demo --images` | OpenCV/NumPy synthetic MP4/image fixtures in `data/demo/` | SUPPORTING development |

Normal development testing (not run for this audit because parts encode/decode video):

```bash
python -m pytest -q
python -m pytest tests/test_sam2_tracking.py -q
```

The second command is focused but still contains movie/cache integration tests. SAM adapter tests use a fake predictor; passing them is not a real-checkpoint quality measurement.

# Data flow

| Stage / implementation | Input | Output → next consumer |
| --- | --- | --- |
| `load_config`, `FileVideoSource.read` | YAML, known labels, source path | OpenCV BGR `Frame` in native or resized tracking-view geometry, index and source seconds → recognition/UI/tracker |
| `HeadlessInference.predict` / `GroundedSAM2Segmenter.segment` | First frame + label list; weights or prediction cache | `FoodComponent` proposals with boolean masks, labels, confidence → filtering/review |
| `filter_proposals`, `MaskEditor`, `accept_components` / `accept_review` | Proposed masks + explicit decisions | Confirmed masks and canonical semantic IDs; PNG + index JSON → tracking initialization |
| `SAM2VideoTracker.initialize` | Accepted components, source geometry | Official inference state, string-to-integer ID map → sequential propagation |
| `SAM2VideoTracker.update` + `TrackingDiagnostics.evaluate` | Next frame index, official logits/object IDs | Boolean per-ID masks + status/reason/confidence → UI, frame store, diagnostics |
| `SAM2TrackingTimeline.correct_points` / tracker `correct` | Existing component ID and explicit points or replacement mask | Updated official state; future output cache invalidation → continued propagation |
| `TrackingTimeline` / `DiskTrackingFrames` | Per-frame components | Packed-mask NPZ snapshots and metadata → cached viewing/rendering |
| `render_tracking_video` | Exact mask snapshot for every rendered frame + original frames; optional existing scored-frame IoU | Stable-color labeled `mp4v` MP4 + rendering metadata → human inspection |
| `run_static` / `temporal_case` | Completed predictions + separately loaded GT | Semantic IoU/Dice/precision/recall and diagnostics → JSON/CSV/comparisons |
| `MealStateSampleController` / `MealStateAnalyzer` | Explicit endpoints + fresh segmentation + simulated result | Immutable states/events, candidate origins, saved changes → logs/event exports |
| `render_meal_state_video` | Saved states/events + original background | Held-snapshot `event_based_tracking.mp4` and render JSON → human inspection |

Unresized sources use native image pixels, x right/y down. Headless range/resize runs share one input/mask transform; CLI corrections remain in original-image pixels and are scaled consistently. Range caches use local indices, while movie/CSV labels preserve original source frame numbers and timestamps. Interactive review retains native geometry. Disconnected mask regions may share one semantic component identity. Runtime arrays use BGR; ML adapters convert to RGB. Initial detector confidence, SAM foreground-logit confidence, optical-flow confidence, and sample-origin support are distinct heuristics.

# Current limitations

- Known-label recognition is prompted and requires review; same-label filtering cannot resolve every cross-label error. There is no general ingredient discovery or automatic semantic relabeling during tracking.
- Stable IDs preserve identity assignments, not guaranteed mask correctness or coverage of every separated piece. The historical lunch baseline missed a small broccoli piece on rice while reporting `TRACKING`. The current optimized run improves failure visibility and retains both broccoli regions after an explicit complete-mask correction; see the optimization guide for measured scope.
- The historical lunch SAM validation has 863 frames and four IDs, but no GT tracking accuracy. Its report records 4,855.90 seconds / approximately 0.1777 processing FPS, including MPS-to-CPU continuation. The exported movie's 30 FPS is source playback timing. These are historical measurements, not rerun results from this audit.
- The historical “automatic” comparison reuses identical reviewed initialization/tracking; it is not independent end-to-end recognition evidence. The current optimized full run uses reviewed masks and one explicit complete broccoli-mask correction at frame 820; it is assisted tracking, not an autonomous recognition test.
- Corrections preserve existing IDs; adding new objects mid-track is blocked. Model state is not saved for cross-process continuation. Output-mask caches support replay, not restoration of SAM memory.
- SAM integration adapts a pinned upstream loader and includes a scoped MPS query-batching adapter. Native-MPS attention equivalence and short whole-mask correction were checked; actual CUDA compilation and other checkpoint sizes remain unvalidated. See the optimization guide for current full-clip evidence.
- Headless cache identity now includes the resolved checkpoint bytes, tracking implementation files, package versions, frame range/resolution and correction/mask fingerprints. Interactive and headless cache schemas still differ; interactive serialization reconstructs tracking status from mask/uncertainty. Cached masks do not restore official SAM memory.
- Literal defaults, CLI overrides, hardcoded optical-flow validators, and movie names can conceal which algorithm ran. `--backend` in `tools.track_food` overrides YAML even when the flag is omitted. The general app imports experimental sampling modules even in tracking-only use.
- Held MealState masks do not follow camera/object movement. Endpoint change/origin evidence cannot reliably distinguish all removal, occlusion, lighting, segmentation, and rearrangement effects. Existing supplied lunch pairs are both recorded as ambiguous.
- FoodSeg103 candidates are annotation-derived oracle labels; synthetic trajectories are transformed still images. Benchmark scores do not measure unconstrained recognition, persistent real-world instance identity, molecular sensing, or current SAM tracking accuracy.
- Existing documentation records 22, 39, 44, and 92 passing tests at different stages. This audit statically parsed 77 Python files, without executing tests or validating media. Historical performance/test statements retain their original scope.

# Development priorities

1. Prioritize continuous tracking reliability, especially disconnected/moved pieces, partial loss, semantic drift, occlusion, and useful uncertainty reporting.
2. Keep initialization review, semantic IDs, and explicit correction reliable and understandable; judge output visually as well as through diagnostics. Do not treat ID stability or nonempty masks as accuracy.
3. Keep backend selection, cached-output provenance, and the distinction between source FPS and inference speed explicit. Use [CLEANUP_PLAN.md](CLEANUP_PLAN.md) to clarify the current system before undertaking structural cleanup.

These priorities follow the current tracking direction. Retained sampling and MealState experiments, plus supporting simulated sensing and benchmarks, are not a request to expand their scope or replace the architecture.
