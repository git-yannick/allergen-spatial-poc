# Live camera pipeline

`webcam` mode connects a generic OpenCV/UVC camera to the existing study session, sampling controller and sensor simulator. `dry-run` and `live` (recorded video with its existing SAM2 runtime) retain their behavior. The participant keeps the established Condition A/B presentation. No food recognizer or intermediate-frame segmenter is added.

## Commands

For a new machine, use [Getting started](GETTING_STARTED.md): `./scripts/setup_study.sh` installs the pinned environment and assets, and `./scripts/start_study.sh` runs an offline preflight before opening the guided live study. The [original CUTIE comparison](archive/CUTIE_TRACKING_COMPARISON.md) is historical measurement evidence, not the installation guide.

The lower-level diagnostic commands below run from the repository root after setup:

```bash
# Discovery and capture diagnostics; no ML.
.venv/bin/python -m tools.camera_test
.venv/bin/python -m tools.camera_test --camera-index 0 --display

# Actual study application; separate researcher/participant links are printed.
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m tools.run_experiment \
  --config configs/study_pilot.yaml --participant P001 --mode webcam \
  --camera-config configs/live_camera.yaml --camera-index 0

# Standalone development preview, using the same camera runtime.
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m tools.live_camera_test \
  --camera-index 0 --tracker cutie
```

The browser setup form also offers `webcam`. Without an override it uses `configs/live_camera.yaml`. A study scenario may set `camera_config` relative to the study YAML. CLI camera overrides are saved for new sessions; resume uses the saved session configuration. Grant macOS Camera access to the launching application if prompted.

For an unattended **software-only** check, synthetic rectangles are explicitly named `test_region_1` through `test_region_4`. They are not reviewed meal masks or a quality evaluation:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 .venv/bin/python -m tools.live_camera_test \
  --camera-index 0 --tracker cutie --headless --fixture-masks --duration 12 \
  --exercise-sampling --exercise-correction --record-camera
```

The development window supports F / TAB / C / B / ENTER / A for setup, E for correction, SPACE / ENTER / Y for sampling, and Q to exit. `--labels rice broccoli tofu 'fried chicken'` supplies semantic names. ENTER commits a polygon during review and captures AFTER during tracking.

## Architecture and frame sources

`FileVideoSource` / `TrackingSource` retain recorded-video seeking. `CameraSource` is non-seekable and provides `start`, `latest`, `buffer.wait_after`, `metadata`, `reopen`, and `close`. It exposes nominal FPS, actual native/view dimensions and capture timestamps; it has no artificial frame count. `create_runtime` selects the adapter without changing experiment/session logic.

```mermaid
flowchart LR
  Capture[OpenCV capture thread] --> Latest[One latest immutable RGB slot]
  Latest --> Preview[Independent preview thread]
  Preview --> Browser[Authenticated JPEG requests]
  Latest --> Worker[Single CUTIE worker]
  Worker --> Masks[Latest completed mask state]
  Masks --> Preview
  Latest --> Sampling[Existing BEFORE / AFTER controller]
  Masks --> Sampling
```

The capture thread exclusively opens, reads and releases `VideoCapture`. The tracking thread exclusively owns CUTIE, including initialization, correction and cleanup. The preview thread produces JPEGs at up to 30 FPS. HTTP handlers serve cached images. Neither inference nor sampling analysis holds the HTTP/image lock. Browser image refresh runs separately from study-state polling, and camera-only updates do not rebuild the participant page.

There is one camera slot, one latest tracking result and at most one explicit setup/correction command. Camera inference candidates are never queued. After frame 100, the worker selects the newest available frame, for example 107, and discards intermediate candidates. CUTIE receives consecutive **model step ordinals**; camera IDs and capture times remain attached separately. The memory-update cadence retains its original meaning in model steps.

## Frozen CUTIE candidate

- Official CUTIE-small-mega, source `ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a` and the pinned checkpoint hash in `configs/live_camera.yaml`.
- One multi-object `InferenceCore`, MPS mixed float16/float32 with the existing precision scopes, fixed ROI, `max_internal_size=288`.
- Accepted memory: `mem_every=5`, stagger 5, long-term enabled, max/min frames 10/5, 128 prototypes, 10,000 tokens plus 2,000 buffer, top-k 30. No tuning.
- Launch with `PYTORCH_ENABLE_MPS_FALLBACK=0`. Changed upstream source/checkpoint or another fallback setting is rejected.

The existing inference implementation is reused. Small adapter hooks permit a reviewed channel count and the official full-mask `force_permanent=True` commit. The original four-object benchmark helper/default behavior remains intact. The shared adapter retains its existing MPS completion and CPU-mask conversion; no new synchronization is added to the application. Preview never calls Torch.

## Researcher setup and permanent corrections

For the complete operator procedure, control dependencies and troubleshooting, see [Researcher workflow](RESEARCHER_WORKFLOW.md). The same startup guide is available directly above the researcher controls.

1. Prepare the trial, open the camera and position the meal. The participant sees the existing waiting screen until Begin trial.
2. Click **F · Freeze setup / correction**. Researcher editing uses an exact frozen RGB frame while capture continues.
3. Optionally click **Define fixed workspace**, then its top-left and bottom-right corners, or use a configured workspace/final ROI.
4. Click **Detect Food Components** to propose regions for the scenario foods on this frozen frame. Review each colored region. Edit/Redetect only incorrect regions, or Draw manually for a missing food. **Remove area** subtracts an outlined polygon from the selected food: surround an extra region or incorrect boundary with at least three points, then **Save removal**. Other foods and semantic IDs remain unchanged. Cancelling preserves the committed mask; removing its last region leaves a missing mask that must be drawn/redetected before initialization. Expert TAB/C/B/S/ENTER/X controls remain available. Every initial food needs a nonempty reviewed mask.
5. Accept All records food review. The guided local-area mode then requires a clean/contaminated choice, selection of the contaminated subregion (optional smaller area) and Confirm ground truth. Start Tracking / A initializes CUTIE asynchronously only after confirmation. Older whole-food templates retain their direct acceptance path. Wait for Tracking active, open the participant view using the visible link, then Begin Trial.

Grounding DINO and SAM 2 run only on an explicit initial Detect/Redetect request, using the existing model settings and frozen full-view frame. They do not run during continuous tracking or sampling. Optional saved masks use the existing `index.json` format plus `initial_frame.png` **inside the mask directory**. The RGB must exactly match the frozen full-view image, with matching semantic IDs, labels and geometry. Old masks cannot silently initialize a different live meal. The researcher still accepts loaded masks. The frozen image can also be manually annotated externally before loading.

E / Freeze during tracking requests a correction. An in-flight step finishes before its completed RGB/mask pair freezes; this wait is asynchronous and does not rewind camera IDs. C/B/S edits and A commit the complete known-ID stack with `force_permanent=True`, retaining first-frame permanent memory. An unchanged lost object's channel may remain empty during a correction. IDs, labels, ROI and memory settings remain fixed. Live corrections use polygons; point prompts requiring another segmenter are not added. Subtraction is model-free, logs `mask_corrected` with `operation: subtract`, saves the resulting masks, invalidates the changed food's approval, and follows the existing ground-truth reconfirmation rules.

## Camera configuration and fixed ROI

`configs/live_camera.yaml` requests 1920×1080 at 30 FPS, camera index 0, and an aspect-preserving full view with a 640-pixel longest edge, matching the existing `TrackingSource` convention. Requested and actual native dimensions/FPS are logged separately. Optional `autofocus`, `exposure`, `auto_white_balance`, and `white_balance` use OpenCV properties. Unsupported controls are nonfatal; `set()` success and reported values do not prove hardware applied them.

All masks, clicks, sample locations, history markers and evidence images use **full tracking-view pixels**, before ROI cropping. The native capture can be larger. `workspace_xywh` applies the exact existing B_10 policy: add 10% per side, clip to the image, and expand vertical edges to stride 16. The implementation is shared in `src/tracking_roi.py`; held-out validation now imports it. The original `[0,96,360,368]` workspace still yields `[0,48,360,464]` in a 360×640 view; it is not a default for landscape webcams.

Alternatively configure an already reviewed `roi: {enabled: true, x: ..., y: ..., width: ..., height: ...}`. Without either setting, the full view is the initial workspace. Coordinates are integer xywh with half-open bounds. All initial masks must fit. `FixedTrackingROI` handles cropping and exact mask/point translation; official CUTIE restores its internal resize before masks return to the full canvas. ROI locks after first acceptance for the entire trial. The resolved trial config and reviews store its coordinates. Prepare a new trial to change it; no dynamic ROI is implemented.

## Sampling, timestamps and freshness

Before tracking starts, **New frame & detect again** restarts initial detection/assignment on a strictly newer camera frame. It clears old automatic/manual masks, mask approvals, pending drawings and ground-truth confirmation/bindings. Food labels, condition and sensor-error settings remain those of this session. An in-flight frozen-frame detection is allowed to finish, but its result is rejected by reference revision; the cached detector then processes only the latest requested reference. There is one detector worker, with no overlapping ML calls. Repeated requests coalesce rather than processing obsolete intermediate frames. Unhealthy cameras or a request without a newer frame leave the current review intact.

Initial reference RGBs are preserved at `live_camera/setup/references/reference_###/initial_frame.png`. The canonical `live_camera/setup/initial_frame.png` points to the current reference; proposal rounds retain their own reference RGB. JSONL records `food_initialization_reference`, `food_detection_restarted` and `food_detection_result_discarded` with revisions/frame IDs. Masks and allergen assignments require fresh review after every restart. This action is for initial setup; it does not rewrite captured sample evidence or replace active tracking initialization.

SPACE / BEFORE and ENTER / AFTER use the existing `TrackedSamplingController`, classical detector, sensor simulator and sample schema. Analysis captures the latest completed tracking result's **own RGB and masks**, with matching source ID/time. The latest camera frame is recorded separately as button-time metadata; it is not combined with older masks for analysis. `analysis_frame` and `analysis_rgb_mask_synchronized` make this explicit. Finish Sample requires a result newer than BEFORE; resume tracking first if paused. Participant preview remains live.

Freshness uses the mask source's capture age. `stale_seconds` defaults to 1.0. `TRACKING FRESH` / `TRACKING STALE`, source age and latency appear only in researcher diagnostics. A stale endpoint keeps the explicit event but blocks automatic food association, yielding an uncertain/unassigned result in automatic mode. Later predictions never replace captured evidence. Assisted review corrects uncertain assignments before simulation; historical corrections use their recorded BEFORE/AFTER source.

Guided researcher location clicks use the frozen BEFORE view so removed pieces remain selectable, while participant preview stays live. Automatic proposals use AFTER evidence, except removed pixels with an existing verified identity registration, which can retain their BEFORE owner; see the linked policy. Distinct completed tracking RGB/mask pairs feed the bounded persistence window. Skipped camera IDs are expected at the lower tracking rate and do not erase these real observations. Backward/nonmonotonic observations reset it; observations older than 1.5 seconds are excluded. No missing frames/predictions are invented. Single-endpoint comparisons explicitly retain that limitation. The live-meal template automatically releases qualified assignments and requires Looks correct only for an uncertainty card. Food/location edits remain pending until confirmation, and sensor simulation runs afterwards. Legacy modes remain in Advanced. See [guided sample review](GUIDED_SAMPLE_REVIEW.md).

The [participant presentation](PARTICIPANT_UI.md) shows no spatial area in A. B shows the RGB feed with distinct stable colors, food names and completed sample markers where location is available. In assisted trials an uncertain source stays in neutral Processing until researcher assignment; no CV-caused INVALID result is released. Legacy completion modes retain their previous uncertain-result behavior. Internal capture/tracking/logging stay active in both conditions. Contamination truth, ROI and technical diagnostics remain researcher-only. See [sample-association validation](SAMPLE_ASSOCIATION_VALIDATION.md) for the detector changes and replay commands.

The optional [surface visualization](SURFACE_CHANGE_VISUALIZATION.md) adds neutral, descriptive hatching and a side legend. A separate bounded CPU worker observes existing synchronized tracking frames at most twice per second. It adds no ML inference, optical flow, sensor calls or testing recommendation. The researcher switch starts off, records its trial setting, and establishes a fresh stable reference when enabled. RGB/mask checks suppress stale/occluded display locations; mask/sample review views retain their own captured evidence.

Camera IDs increase across reopen. `Frame.timestamp` is elapsed monotonic capture time rather than index / nominal FPS. Packets also carry monotonic and Unix wall capture timestamps. OpenCV supplies read-completion time, not hardware exposure time. Every tracking result records source ID/time, operation, inference start/end and publication times. Latency is publication minus source capture; age is current time minus source capture.

## Logs and optional recording

Existing trial/sample/CSV schemas and exports remain intact. Existing timestamp/coordinate description fields explain live semantics. Additional files under `results/study/<participant>/<session>/trials/trial_###/live_camera/` are:

```text
config.json                         # resolved trial setup including fixed ROI
metadata.json                       # camera controls, capture/tracking FPS and latency summaries
tracker.json                        # actual config, MPS devices, memory/correction metadata
tracking_timing.csv                 # scalar row per result, no raw video
setup/initial_frame.png
setup/review.json                   # frame identity, ROI, labels, accepted mask hashes
correction_###/initial_frame.png
correction_###/review.json
samples/sample_###_before.json      # selected camera frame and associated mask source
samples/sample_###_after.json
samples/sample_###_*_tracking_rgb.png
```

Original `sampling/sample_###/` and `masks/` evidence paths remain. Diagnostics save three frames and a JSON report to `results/camera_test/camera_<index>/`. Standalone checks save `results/live_camera_test/trial_###/live_camera_test.json`. Generated data remains ignored by Git.

Raw recording defaults to **false**. Enable `record_camera: true` or study CLI `--record-camera`; `--no-record-camera` overrides it. A separate writer incrementally writes `live_camera/recording/camera_raw.mp4` with `mp4v` and `camera_timestamps.csv`. It records the raw full tracking view, not native-resolution RGB. No video accumulates in RAM. Slow disk drops recording frames without blocking capture/ML; errors appear in diagnostics. MP4 uses nominal constant FPS; the CSV preserves real capture timing and gaps.

## Failures and limits

Temporary failed reads retry. Repeated failure or an old camera frame disables new endpoint captures and gives a clear researcher error, preserving samples and in-progress BEFORE evidence. **Reopen camera** explicitly closes/reopens with source IDs/timeline retained. Verify pose/ROI, then P resumes or E corrects. Geometry changes require a new trial. Reopen never silently resets permanent memory. Resuming an interrupted study retains the original retry-in-a-new-trial behavior.

A driver stuck inside native `read()` can require restarting the process. Bounded shutdown reports this rather than releasing a capture concurrently from another thread. No complex hot-plug system is included.

Overlays may lag by a tracking step; rapid manipulation can reduce quality. Preview FPS measures encoded frame production, not browser paint rate. Software tests establish neither final mounted-camera perspective/quality nor hardware exposure latency or 30-FPS segmentation.

## Recorded validation evidence

The following measurements describe their recorded integration stages. Later participant UI behavior, including visible food labels in B, is specified in [Participant interface](PARTICIPANT_UI.md). Use the current test commands in [Development](../CONTRIBUTING.md) to check a checkout.

```bash
.venv/bin/python -m pytest -q
```

Mock-based tests cover camera lifecycle/failures, unsupported controls, latest buffering, skipped candidates, timestamps, worker shutdown, exact ROI mapping, stale endpoint warnings, full-coordinate sampling/sensor flow, fixed ROI, nonblocking correction freeze, independent preview, participant separation and a slow recording writer. Existing dry-run and recorded-video tests remain.

The 2026-11-30 **Remove area** update passed **466 regression tests**, including Chrome, followed by one final browser check of exclusive click modes. Tests remove an extra disconnected region, trim a connected region, preserve overlapping other-food masks/IDs, retain empty food definitions, reject non-overlapping removal, preserve cancelled drafts, save resulting mask evidence and require fresh review/truth before initialization. The Chrome fixture removes a false rice region and completes tracking setup and sampling with no extra detector calls. These are model-free geometry/workflow checks, not a new physical-camera or recognition-quality evaluation.

Initial camera-integration suite: **213 tests passed**. The later [sample-association update](SAMPLE_ASSOCIATION_VALIDATION.md) passed **312 tests**, including optional browser checks. Six deterministic frames (24 component masks) from the accepted B_288 primary sequence were also compared pixel-for-pixel against existing cached predictions during the initial camera integration: all masks and the upstream runtime configuration matched exactly. The result is saved in `results/live_camera_validation/mask_equivalence.json`; no other model was run.

The built-in FaceTime HD camera was identified with macOS system diagnostics. Sustained capture ran through AVFoundation at approximately 30 FPS, with actual 1280×720 capture and a 640×360 view despite the 1920×1080 request. A standalone 12-second active test passed sampling, permanent correction, recording and clean shutdown (28.58 preview FPS, 4.51 tracking FPS). An early run hit a temporary camera stall; failures preserved data and closed cleanly, and subsequent sustained runs completed without dropped reads.

The actual study path was also tested over authenticated local HTTP and isolated headless Chrome. Both researcher and participant pages rendered; participant content excluded semantic/debug data. A fixture trial completed BEFORE/AFTER, confirmation, a permanent correction, decision, confidence and CSV export. The final run produced 24.85 preview FPS independently of 3.91 effective tracking FPS. Propagation source-to-result latency averaged 271 ms, p95 448 ms; camera IDs stayed monotonic through correction. There were no camera read failures, preview errors or shutdown failures. These are software-fixture measurements, not meal-quality results or a replacement performance benchmark. Detailed artifacts are in `results/live_camera_study/CAMERA_SOFTWARE_TEST/session_646f7e828fe6/`.

The optional MP4 decoded all 409 frames through macOS AVFoundation, matching 409 timestamp rows. Runtime metadata verified MPS parameters/outputs, a 512×288 internal tensor, all four known IDs and permanent tokens increasing from 576 to 1152 after correction while retaining initial memory.

## Mounted external-camera validation

1. Discover/select the UVC index and check actual dimensions/FPS, permissions and supported controls.
2. Mount the camera and check meal perspective, lighting, focus, exposure and stable framing.
3. Freeze/review all real semantic masks and the movement workspace/B_10 ROI; confirm movement stays inside it.
4. Check smooth preview, mask quality, latency and stale warnings during manipulation.
5. Exercise real BEFORE/AFTER association, permanent correction, simulated results and both existing A/B presentations; review full-view evidence coordinates.
6. Check disconnect/reopen, clean shutdown and an optional MP4/timestamp CSV before study collection.

## Local allergen areas

The guided webcam form defaults to [moving subregion ground truth](MOVING_GROUND_TRUTH.md). One semantic mask may include several disconnected pieces; Add region appends to that same ID. After food review the researcher selects a disconnected food region and optionally marks a smaller normalized area and confirms them before tracking. Only researcher preview images draw those areas. The same final sample point is queried before the existing sensor error plan; missing/unreliable points stay unresolved. Later corrections reuse the original measurement/draw. Mask-only identities carry the areas through modest movement; splits/merges, loss or substantial deformation require explicit review. Each sample stores captured BEFORE/AFTER truth; its final source is explicit for later overrides. Surface-change observations remain independent.
