> **Historical research record.** Measurements and implementation statements below describe that recorded stage, not current installation instructions. Use [Getting started](../GETTING_STARTED.md) and [Project overview](../PROJECT_OVERVIEW.md) for the live CUTIE study. Referenced local results are not included in Git.

> **HISTORICAL — initial prototype handoff (2026-11-08).** This document records the earlier optical-flow/sampling architecture, pre-Git status, and validation at that stage. Its paths, defaults, and test counts are historical. Current architecture: [PROJECT_OVERVIEW.md](../PROJECT_OVERVIEW.md). The historical recorded-video path is documented in [SAM2_TRACKING.md](../SAM2_TRACKING.md).

**Agent handoff — repeated food sampling research prototype**

Prepared on 2026-11-08. This report describes the implementation and validation completed in this session. It does not claim that a participant study or a real-video accuracy evaluation has been completed.

**Project location and status**

The implemented project is `/path/to/allergen-spatial-poc`.

The similarly named `/path/to/earlier-prototype` is an older, separate project. It was inspected and one of its existing meal photographs was used read-only to check pretrained inference. Its source code and data were not modified or copied into the new project.

The new directory was initially empty. It now contains a working Python/OpenCV desktop prototype, configurations, documentation, synthetic input generation, model-free tests, and generated trial artifacts. Its `.venv` has the base dependencies, pretrained-model dependencies, pytest, and an editable package installation. Public model weights are cached locally. There is no `.git` directory in the new project; no commit, PR, or deployment was created. No application process was intentionally left running.

Read `README.md` for operating instructions and `VALIDATION.md` for the validation record. The original request was supplied separately and is not needed to install the current study.

**Research objective and rules to preserve**

The application supports repeated, explicitly triggered samples from visible meal components using prerecorded MP4 video or an image sequence, a mouse, and keyboard input.

- WHEN: SPACE creates a sample event.
- WHERE: the current mouse-selected position, in native source-image pixels.
- WHICH COMPONENT: the reviewed semantic component mask containing that coordinate, propagated through the video.
- WHAT CHANGED: a comparison between a preserved before state and a later, researcher-confirmed clean after state.

Sensor results are simulated NEGATIVE, POSITIVE, or INVALID values. No custom ML training or fine-tuning, molecular sensing, allergen recognition from RGB, hidden-ingredient recognition, safety decisions, or sampling recommendations were implemented. Visible appearance change must never create a sample automatically or be described as evidence of allergen content or newly exposed food.

**Implemented behavior**

1. Open prerecorded video, a naturally sorted image directory, or a synthetic video. A still image is also supported for segmentation inspection.
2. Run pretrained text-guided detection and mask segmentation using researcher-supplied candidate labels.
3. Start paused in mask review, displaying semantic labels, transparent masks, and internal IDs.
4. Reject detections, draw new masks, replace masks, or append disconnected regions under an existing identity using a polygon editor.
5. Accept masks and track components through successive frames, retaining IDs and flagging uncertain tracking.
6. Click a sample location and press SPACE to create one pending SampleEvent, draw a simulated result once, and immediately save its before frame/mask and event record.
7. Play or step through the recorded manipulation; ENTER on a later clean frame saves the after state and computes visual change. Same-frame confirmation is rejected, and only one sample can be pending.
8. Display sample history, original-coordinate markers, latest sensor result, and latest visual-change result. Repeated samples at identical coordinates share a marker label listing their sample numbers.
9. Save JSON, CSV, source frames, component masks, change masks, correction/uncertainty events, and compressed tracking snapshots.
10. Reset into a new trial without deleting previous trials; save incomplete events as aborted on normal exit.

A coordinate outside every mask is UNKNOWN. A coordinate inside multiple masks is also UNKNOWN with `association_status: ambiguous` and candidate IDs recorded. There is no nearest-component fallback. Later movement, corrections, or label changes do not rewrite a sample's original position or component association.

**Model selection and environment**

The actual pretrained backend is Grounding DINO Tiny followed by SAM 2.1 Tiny, using official Transformers APIs:

| Purpose | Checkpoint | Pinned revision |
|---|---|---|
| Text-guided detection | `IDEA-Research/grounding-dino-tiny` | `a2bb814dd30d776dcf7e30523b00659f4f141c71` |
| Box-prompted segmentation | `facebook/sam2.1-hiera-tiny` | `de431c4043854a71d8101e17995dfe596bf101a5` |

Detection runs once per candidate label, followed by same-label box NMS. SAM receives those boxes and returns binary masks. This preserves a direct prompt-to-label association but can still generate incorrect classifications and overlapping proposals. Recognition was not established as reliable.

The modular approach was selected because SAM 3's checkpoint requires gated access. The selected public checkpoints downloaded without authentication; their model cards identify Apache-2.0 licensing. Official references are linked in `README.md`. The model cache is approximately 807 MB under `.cache/huggingface`.

Tested environment: Apple Silicon macOS, Python 3.12.4, OpenCV 4.14.0.94, NumPy 2.5.4, PyTorch 2.9.0, torchvision 0.24.0, Transformers 4.57.1. Exact ML dependency pins are in `requirements-ml.txt`; base dependencies are in `requirements.txt` and `pyproject.toml`.

Auto selection tries CUDA, MPS, then CPU. Inference uses float32; Grounding DINO custom kernels are disabled. Unsupported accelerator inference retries on CPU and records the fallback. Both full CPU and MPS inference were exercised. Tracking/change detection always use OpenCV on CPU.

The SAM checkpoint contains a video-style configuration, so the documented `Sam2Model` image API prints a `sam2_video`/`sam2` warning. Actual image inference succeeded with the pinned checkpoint. SAM video tracking is not being used.

If pretrained setup or inference fails, the app reports the exception and opens manual polygon review. It never silently applies synthetic fixture masks to real input. `--manual` intentionally selects empty manual review. `--demo` explicitly uses synthetic frames and fixture masks without loading ML.

**Architecture and files**

| File | Responsibility |
|---|---|
| `src/app.py` | CLI, orchestration, playback, input routing, review, reset, shutdown |
| `src/interfaces.py` | VideoSource, SamplePositionProvider, SampleTrigger, FoodSegmenter, FoodTracker, SensorSimulator, ChangeDetector Protocols |
| `src/models.py` | Frame, FoodComponent, SampleEvent, ChangeResult dataclasses |
| `src/video_source.py` | File/image-sequence input, random-access decoding, synthetic source |
| `src/segmentation.py` | Pretrained Grounded SAM 2, manual, and synthetic backends |
| `src/tracking.py` | Optical-flow tracker and disk-backed tracking timeline |
| `src/sampling.py` | Position/trigger adapters, mask association, pending/completed/aborted events, captures |
| `src/sensor_simulation.py` | Independent seeded random draws and predefined per-label sequences |
| `src/change_detection.py` | Background translation alignment and regional RGB difference |
| `src/mask_editor.py` | Polygon creation/replacement/appending/rejection with ID preservation |
| `src/ui.py` | Video/side-panel rendering and display-to-native coordinate conversion |
| `src/data_logger.py` | Trial allocation, JSON/CSV snapshots, artifacts, event log |
| `src/demo.py` | Explicit scripted synthetic experiment |
| `scripts/make_demo.py` | Generate an actual synthetic MP4 and optional image sequence |
| `scripts/check_models.py` | Real checkpoint/inference inspection with no sample events |
| `configs/example.yaml` | Documented real-input configuration |
| `configs/demo.yaml` | Synthetic demo with deterministic sensor results |

`ResearchApplication` accepts injected source, segmenter, position provider, trigger, tracker, sensor factory, and change detector. No ArUco, camera, or presenter adapter exists yet. The source contract permits `frame_count=None` and `supports_seeking=False`; a synthetic stub tests that contract. A future live adapter must buffer previous/current frames or spool them to disk for indexed reads. Live capture, reset, buffering, and timing remain unvalidated; the current reset operation reads frame zero.

Tracking uses component-local Lucas–Kanade flow, forward/backward checks, a RANSAC partial affine transform, and an appearance residual. It propagates masks rather than discovering new boundaries. Disk snapshots provide deterministic backward stepping; correcting a checkpoint invalidates predictions from that point onward. Uncertainty stays flagged until researcher acceptance. Pressing A accepts all current masks and clears their uncertainty flags, logging previous uncertainty; it does not resolve spatial overlaps automatically.

Change detection estimates background translation outside the sampled region and aligns the before frame into after-frame coordinates. It compares the union of before/current component masks plus margin, blurs images, thresholds the maximum absolute color-channel difference, removes small connected regions, and reports changed pixels divided by evaluated pixels. All thresholds are configurable. Missing alignment or uncertain endpoint tracking marks the comparison invalid for interpretation while retaining the raw score/mask. UNKNOWN samples use an explicitly logged local circle. Saved change masks use the after frame's native coordinate system; their overlay appears only at that frame.

**Run commands**

Use the existing environment from the project directory:

```bash
cd /path/to/allergen-spatial-poc

# Interactive synthetic experiment; no model load or download
.venv/bin/python -m src.app --demo --config configs/demo.yaml

# Scripted synthetic integration run; generates completed sample records
.venv/bin/python -m src.app --demo --headless --config configs/demo.yaml

# Model-free automated tests
.venv/bin/python -m pytest -q

# Real meal video, pretrained backend
.venv/bin/python -m src.app --video /path/to/meal.mp4 --labels chicken rice broccoli

# Same workflow with manually drawn initial masks
.venv/bin/python -m src.app --video /path/to/meal.mp4 --manual

# Export pretrained initial proposals without creating samples
.venv/bin/python -m src.app --video /path/to/meal.mp4 --labels chicken rice broccoli --segment-only

# Generate prerecorded synthetic files
.venv/bin/python -m scripts.make_demo --images

# Brief native-window smoke; needs a desktop session
.venv/bin/python -m src.app --demo --config configs/demo.yaml --gui-smoke-frames 10
```

The example real-video path is a placeholder; no participant recording was supplied. `data/demo/meal.mp4` and `data/demo/frames/` were generated and exist. Configuration paths resolve relative to the config file; CLI paths resolve relative to the working directory. The installed console entry point is `.venv/bin/food-sampling`.

For cached-model runs without network lookups, prefix the command with `HF_HUB_OFFLINE=1` or configure `model.local_files_only: true`. If recreating the environment, install `requirements.txt`, `requirements-ml.txt`, and pytest as documented in the README.

**Controls**

The app starts in review: A accepts masks. Outside review, click sets position; SPACE captures a sample/before state; P toggles playback; arrows or comma/period step while paused; ENTER captures the later clean after state. E reopens mask review, including while a sample is pending. O toggles overlays, brackets page sample history, R creates a new trial, and Q/ESC saves and exits.

In review, TAB selects components, L cycles the label for a new component, N starts a new polygon, C replaces the selected mask, B appends a region, and D rejects a component. Left clicks add vertices; right click undoes a vertex; ENTER commits a polygon; X cancels. A accepts the current masks and reinitializes tracking. Replacing/appending preserves the selected ID; changing a semantic label requires rejection and a new labeled component.

**Logging and artifacts**

Each run gets a new `trial_###` directory containing `trial.json`, `samples.csv`, `events.jsonl`, `preview.png`, `frames/`, `masks/`, `change_masks/`, and `tracking_cache/`. Pending/completed/aborted events remain distinct; pending change values are null. JSON/CSV snapshots are replaced atomically at event transitions. JSON stores full SampleEvents, config, actual model/device/commits, package versions, component-mask revisions, and comparison metadata. CSV includes the required experiment columns plus status, capture references, and validity information.

Frame numbers are zero-based; source timestamps are `frame_index / fps`. Wall-clock event timestamps are separate UTC ISO values. Markers retain original image coordinates while semantic associations persist independently. Reset creates a new trial and a fresh seeded simulator, preserving previous output directories.

Useful verified artifacts from this implementation session:

- `outputs/demo/trial_005/`: final scripted demo with three completed samples and inspected exports.
- `outputs/demo/trial_005/change_preview.png`: completed visual-change example.
- `docs/archive/demo-change.png`: copy of that synthetic preview, referenced by the README.
- `outputs/pretrained_final/trial_001/`: final integrated app's real pretrained inference on MPS.
- `outputs/trial_002/`: earlier CPU pretrained proposal check.

Trial numbering will increase on future runs. An earlier sandbox-terminated GUI attempt may remain marked active under `outputs/demo/trial_002`; this is an interrupted validation artifact, not participant data.

**Validation evidence and its limits**

The final automated run passed **22 tests** in approximately 2.3 seconds. Tests cover coordinate association/ambiguity, explicit event creation, sensor sequences/seeds, exact synthetic change ratios, camera-translation alignment, independent before capture, logging, identity-preserving tracking, backward seeks/cache invalidation, polygon correction, immutable sample associations, UI routing/reset, image-sequence ordering, MP4 encoding/decoding, an unbounded-source stub, and complete scripted exports. They do not load large models. `pip check`, editable installation/CLI help, documentation link checks, and artifact readability checks also succeeded.

The deterministic scripted experiment produced:

| Sample | Association | Simulated result | Visual change | Score |
|---|---|---|---|---|
| 1 | chicken / component_01 | NEGATIVE | false | approximately 0.050 |
| 2 | chicken / component_01 | POSITIVE | true | approximately 0.185 |
| 3 | UNKNOWN | INVALID | false | 0.000 |

Crucially, the second sample's after mask is explicitly corrected using synthetic fixture data. That action is labeled in the log. This validates pipeline behavior and does not measure automatic tracking accuracy.

Real-model checks used `/path/to/earlier-prototype/data/sample_images/meal.png`, containing pasta, green beans, and an omelette. The CPU check with those visible candidates produced eight proposals, including wrong/overlapping classifications. The integrated MPS check also completed detector and SAM inference without CPU fallback. An earlier MPS check using absent labels chicken/rice/broccoli returned zero proposals. None of these checks establishes food-segmentation accuracy on arbitrary meals.

The native OpenCV window displayed and shut down successfully outside the macOS execution sandbox. Inside that sandbox, its initial launch was terminated before a window opened. This is a display-environment constraint; headless tests/demo ran successfully there. Automated handler tests cover input routing, but a human usability test has not been performed. CUDA and Windows/Linux desktop operation have not been tested.

**Known limitations and sensible continuation**

The requested V1 implementation is present; there is no unfinished coding phase that must be resumed automatically. The next useful step is empirical validation on a representative overhead manipulation recording with a researcher operating the app.

- Recognition can miss foods or assign the wrong class; review remains necessary. There is no established quantitative recognition benchmark.
- Classical tracking can drift under hands, fast movement, homogeneous appearance, deformation, removal, or splits. New boundaries need manual correction; uncertainty is heuristic rather than calibrated.
- ENTER is an operator assertion that the after frame is clean. Automatic hand/occlusion settlement detection was not implemented.
- RGB differences can reflect motion, illumination, shadows, or registration errors. Alignment handles translation only, and scores do not establish molecular changes.
- Timestamps assume constant frame rate; variable-frame-rate studies need preprocessing or improved timing support.
- Playback can be slower than recorded speed; tracking cache size grows with visited frames.
- Trial reopening into an interactive session and crash recovery are outside V1. A hard kill can leave active/pending state; normal Q/ESC finalizes records.
- Hardware interfaces are extension points, not completed hardware support. Input dispatch is currently key-driven and would need validation for a stateful/non-keyboard trigger adapter.

If the user requests further development, first run the existing tests and demo, then evaluate an actual meal video. Measure recognition mistakes and tracking uncertainty before selecting improvements. Preserve explicit sampling, UNKNOWN/ambiguity behavior, immutable sample associations, simulated-sensor isolation, output provenance, and the absence of RGB allergen/safety claims. Do not replace the implementation with a web application or add custom training/hardware unless the user requests that scope.
