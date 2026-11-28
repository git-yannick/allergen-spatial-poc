# Food-tracking research prototype

An offline HCI research prototype for repeated food-allergen sampling. The current goal is reliable recognition and continuous tracking of visible food components. Sensor results are simulated; RGB cannot determine allergen content or food safety.

## Current vision pipeline

Known food labels → Grounding DINO detection → SAM image masks → one-time researcher review → **official SAM 2 video tracking** → stable semantic component IDs → annotated MP4.

SAM 2 is the preferred continuous tracker and the default in `tools.track_food`. Optical flow remains a **legacy baseline / explicit fallback**. MealState, before/after change analysis, and sample-origin inference are **experimental secondary subsystems**. Benchmarks, synthetic tests, validation tools, simulated sensing, and logging support the research.

## Quick start

Run from this repository with Python 3.10–3.12 (previously validated with Python 3.12 on Apple Silicon macOS):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-ml.txt
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation -r requirements-sam2.txt
```

A desktop session and `opencv-python` are needed for the interactive window. Follow [SAM 2 setup and checkpoint selection](docs/SAM2_TRACKING.md#installation-and-model-selection) to obtain the official video checkpoint before tracking; Transformers image weights alone are insufficient.

Use the native-resolution MPS-safe lunch preset for interactive review when its local video and weights are available:

```bash
python -m tools.track_food --config configs/lunch_sam2_optimized.yaml \
  --review --output outputs/lunch_sam2_review
```

Review the first-frame proposals and press **A** to accept. **P** plays/pauses, **E** opens mask correction, **I/K** supply positive/negative correction clicks, and **Q** saves/exits. The wrapper exports visited frames to `outputs/lunch_sam2_review/trial_###/tracking.mp4`, alongside the trial record, accepted masks, and tracking cache. See the [full review and correction controls](docs/SAM2_TRACKING.md#correcting-a-track-without-resetting-the-video).

The lunch video, model weights, and reviewed results are local artifacts excluded from Git. For another recording, copy `configs/lunch_sam2_optimized.yaml`, set `video` and `food_labels`, and point it at your local model cache. YAML paths resolve relative to the config; CLI output paths resolve from the working directory. Lunch config uses `model.local_files_only: true`; first-time recognition setup requires cached weights or explicitly enabling their download in your copied config.

For a short active-time measurement using the faster study preset and already reviewed masks (macOS):

```bash
caffeinate -i python -m tools.track_food --config configs/lunch_sam2_study.yaml \
  --initial-masks results/real_videos/lunch_IMG_2807/reviewed/initial_tracking_masks \
  --benchmark --start-frame 0 \
  --output results/real_videos/lunch_IMG_2807/sam2_short_lowres
```

Outputs include `tracking.mp4`, `summary.json`, `tracking_diagnostics.csv`, and per-frame masks in `tracking_frames/`. A matching complete cache avoids another tracking pass; a cache miss runs tracking. `--benchmark` defaults to 120 frames. The [optimization guide](docs/SAM2_OPTIMIZATION.md) covers measured timings, CUDA options, later ranges, full-video export and whole-mask correction for disconnected food regions.

The general `src.app` / installed `food-sampling` entry point retains older defaults (`optical_flow`, MealStates enabled) for compatibility. Use `tools.track_food` with the SAM config for the preferred workflow. Temporal benchmarks also retain optical flow.

For the optional explicit sampling pipeline, run the model-free six-case demo:

```bash
.venv/bin/python -m tools.demo_sampling --output outputs/sampling_demo
```

Inspect `outputs/sampling_demo/trial_###/demo_summary.json` and `sampling/sample_###/debug.png`. The [sampling guide](docs/SAMPLING_PIPELINE.md) covers the lunch SAM command with `--review --sampling`, SPACE/ENTER endpoint capture, researcher confirmation, simulated results and event logs. Sampling analysis reuses tracked masks without additional segmentation.

## Pilot experiment

Run the participant/researcher interface with the same sampling and logging pipeline:

```bash
.venv/bin/python -m tools.run_experiment --config configs/study_pilot.yaml \
  --participant P001 --mode dry-run
```

The terminal prints separate local browser links. A shows chronological sensor results; B adds local spatial sample history. Participants choose when to finish, make an Eat / Do not eat decision, and enter confidence. Session data is saved under `results/study/P001/session_<id>/`. Use `--headless-demo` for a complete model-free A/B validation or `--mode live` for the existing tracked-video runtime. See [experiment setup, controls, restart and CSV export](docs/EXPERIMENT_SUITE.md).

For the guided webcam experiment (food regions and condition are editable in the researcher page):

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m tools.run_experiment \
  --config configs/study_live_meal.yaml --mode webcam --record-camera
```

Enter the participant ID, choose A/B, define the food-region labels/count and simulated contamination, then choose planned measurement errors or false-negative/false-positive probabilities. Detect/review the masks and start tracking. Both participant views can be opened/copied from the researcher page; they share one session and sample history. B shows named food regions in distinct colors. Samples finish automatically; the researcher can correct earlier samples without pausing the participant. See the [operator workflow](docs/RESEARCHER_WORKFLOW.md).

Sample association now uses synchronized tracked RGB/masks and distinguishes food identity from an uncertain precise location. The [sample-association validation](docs/SAMPLE_ASSOCIATION_VALIDATION.md) includes reproducible offline replay commands, the latest meal comparison and controls from another recording; it reuses cached predictions without model inference.

The researcher can optionally enable **Show possible surface changes**. B then adds neutral hatching for persistent local appearance changes, with a side legend explaining food colors, green/red/yellow sample markers and hatching. The feature starts off and provides no testing recommendation. See [surface visualization and validation](docs/SURFACE_CHANGE_VISUALIZATION.md).

## Documentation

- [Project overview — authoritative architecture](docs/PROJECT_OVERVIEW.md)
- [Live camera pipeline — generic webcam, asynchronous CUTIE, setup and sampling](docs/LIVE_CAMERA_PIPELINE.md)
- [Researcher workflow — guided automatic food initialization, participant link and trial controls](docs/RESEARCHER_WORKFLOW.md)
- [Participant UI — shared A/B layout, sampling controls and screenshots](docs/PARTICIPANT_UI.md)
- [Sample association — current detector, cached replay, real-meal results and limits](docs/SAMPLE_ASSOCIATION_VALIDATION.md)
- [Surface visualization — optional researcher toggle, image legend and evidence logs](docs/SURFACE_CHANGE_VISUALIZATION.md)
- [Next sample-association improvements — rice/spinach/kimchi evidence and ordered evaluation plan](docs/SAMPLE_ASSOCIATION_IMPROVEMENT_PLAN.md)
- [SAM 2 — current tracking implementation, setup, review, and corrections](docs/SAM2_TRACKING.md)
- [Tracking optimization — measured study preset and short-run commands](docs/SAM2_OPTIMIZATION.md)
- [Lightweight tracking comparison — MPS, MLX and MobileSAM measurements on M1](docs/LIGHTWEIGHT_TRACKING_COMPARISON.md)
- [Apple video backends — SAM2, EdgeTAM MPS/CoreML gate and EfficientTAM ONNX](docs/APPLE_VIDEO_TRACKING_COMPARISON.md)
- [Experimental CUTIE B_10 plus internal resolution — measurements and inactive setup recommendation](docs/CUTIE_ROI_RESOLUTION_COMPARISON.md)
- [CUTIE held-out meal validation — 3/5/6 objects, quality review and exported videos](docs/CUTIE_CROSS_VIDEO_VALIDATION.md)
- [Explicit sampling — tracked endpoint changes, researcher review and event logs](docs/SAMPLING_PIPELINE.md)
- [Experiment suite — conditions, sessions, participant flow and pilot commands](docs/EXPERIMENT_SUITE.md)
- [Cleanup plan — technical debt and postponed consolidation](docs/CLEANUP_PLAN.md)
- [Benchmarks — supporting FoodSeg103 and legacy optical-flow validation](docs/BENCHMARKS.md)
- [MealState — experimental endpoint analysis and held-snapshot visualization](docs/MEAL_STATES.md)
- [BenchSeg — local benchmark adapter](docs/BENCHSEG.md)
- [Input data and synthetic fixtures](data/README.md)

Older handoffs and validation reports are explicitly marked historical. Their test counts and performance measurements apply to their recorded prototype stage.

## Status

The preferred SAM 2 path supports reviewed initialization, stable IDs, explicit corrections, diagnostics, cached masks, and MP4 export. Tracking remains imperfect: the historical baseline missed a relocated broccoli piece. A complete-mask correction can preserve both regions; one positive click may select only the piece. Automatic diagnostics do not guarantee coverage of every region. Stable IDs do not establish mask accuracy. Inference is offline and can be much slower than the video's playback FPS; no real-time or ground-truth lunch accuracy claim is made.

Normal development tests use `python -m pytest -q` after installing `python -m pip install 'pytest>=8,<10'`. The full suite is model-free but includes synthetic video encoding/decoding; use selected unit tests when media processing is out of scope.
