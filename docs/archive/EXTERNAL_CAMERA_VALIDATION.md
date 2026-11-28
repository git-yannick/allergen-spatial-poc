> **Historical research record.** Measurements and implementation statements below describe that recorded stage, not current installation instructions. Use [Getting started](../GETTING_STARTED.md) and [Project overview](../PROJECT_OVERVIEW.md) for the live CUTIE study. Referenced local results are not included in Git.

# External USB camera validation

Validated on 2026-11-27 on the current MacBook, using OpenCV 4.14.0 and the existing camera/study runtime.

**Result: EXTERNAL CAMERA READY FOR MOUNTED FOOD VALIDATION.** This validates capture, preview, source integration, recording and shutdown. Food tracking quality, segmentation, sample detection and final study-camera setup were not tested. No masks were invented, no ROI was defined and no model was loaded.

## Camera identification

The external device is **AVerMedia PW310P**, currently **OpenCV camera index 0**, backend **AVFOUNDATION**. It was identified by native AVFoundation device enumeration and USB identity, rather than assuming index 1.

| Property | Result |
| --- | --- |
| Device | AVerMedia PW310P |
| Device type | External UVC camera |
| Native model ID | UVC Camera VendorID_1994 ProductID_12555 |
| USB identity | Vendor 0x07ca / product 0x310b |
| Unique ID observed | `0x110000007ca310b` |
| Current OpenCV index | **0** |
| Backend | **AVFOUNDATION** |
| Requested capture | 1920×1080, 30 FPS |
| Actual native capture | **1920×1080** |
| Device-reported nominal FPS | 30.00003 |
| Existing full tracking-view size | **640×360**, aspect ratio preserved |

The initial 0–3 probe opened indices 0, 1 and 2 successfully; index 3 was out of range. At that point, 0 was the PW310P, 1 the iPhone Continuity input and 2 the FaceTime HD camera. The FaceTime input returned 1280×720 at approximately 30 FPS with zero read failures. Continuity availability changed during discovery: the later native snapshot contained only the PW310P at 0 and FaceTime HD at 1. The external camera remained at 0 throughout.

Native video/muxed device enumeration was sorted by unique ID to match the [OpenCV AVFoundation index selection](https://github.com/opencv/opencv/blob/4.x/modules/videoio/src/cap_avfoundation_mac.mm). Consequently, camera indices should be rediscovered when connected devices change. The existing `camera.index: 0` happened to select the external camera on this run; the configuration file was not edited.

The native device advertises a 1920×1080 mode at approximately 30 FPS. The requested mode negotiated successfully; no unsupported mode or image-control setting was forced.

## Stability

The external camera ran continuously for **45.015 seconds** using the existing `CameraSource`. A normal raw preview window was visible and updated throughout. A separate existing `CameraRecorder` wrote only the first approximately 15 seconds.

| Measurement | Result |
| --- | --- |
| Frames received in measurement interval | **1,349** |
| Frames including startup | 1,355 |
| Average capture FPS | **29.968** |
| Frame interval minimum / maximum | 4.26 / 75.34 ms |
| Frame interval p50 / p95 / p99 | 33.03 / 35.24 / 64.95 ms |
| Intervals over 50 ms | 18 |
| Unexpected stalls over 250 ms | **0** |
| Frame-read failures | **0** |
| Unexpected external-camera disconnects | **0** |
| Raw window preview FPS | **29.98** |
| Clean close/release | **PASS** |

The occasional 50–75 ms delivery gaps were followed by short intervals; average throughput stayed near 30 FPS. Hardware sensor/USB frame-drop counts are not observable through this OpenCV interface. Zero read failures therefore does not establish that every sensor exposure was delivered.

Process CPU usage averaged 51.96% of one core during capture, window preview and the short recording. This is process CPU, not whole-machine utilization or a USB-driver profile. No capture stall or responsiveness problem was observed.

## Preview

**PASS for preview opening, continuous updates, aspect ratio, valid frames and shutdown.** Both the existing OpenCV diagnostic preview and the actual study researcher browser preview worked.

The feed is native 16:9 landscape, resized to the existing 640×360 view without stretching. First/middle/late captured and recorded frames were inspected and showed no obvious frame corruption.

**Orientation note:** the current scene is visibly sideways/tilted in the loose camera placement. No rotation or mirroring correction was added. Physical orientation must be made upright when mounting the camera, before food validation. This is an outstanding placement check, not evidence of a capture/runtime incompatibility.

The researcher preview screenshot is `results/external_camera_validation/researcher_preview.png`. The existing participant screen remained in PREPARING with the configured Condition A; it correctly showed no camera. No initialization was fabricated to bypass the study's begin-trial gate.

## Camera controls

Controls were inspected read-only. No autofocus, focus, exposure, white-balance, brightness or contrast values were changed.

| Control | OpenCV readback | Availability through current backend |
| --- | --- | --- |
| Autofocus | 0 | Not exposed as an actionable camera control |
| Focus | 0 | Not exposed |
| Exposure | 0 | Not exposed |
| Auto exposure | 0 | Not exposed |
| White-balance temperature / auto white balance | 0 / 0 | Not exposed |
| Brightness | 0 | Not exposed |
| Contrast | 0 | Not exposed |

These zero values are not evidence that the corresponding hardware feature is off. The [OpenCV macOS AVFoundation implementation](https://github.com/opencv/opencv/blob/4.x/modules/videoio/src/cap_avfoundation_mac.mm) exposes capture dimensions/FPS but returns its default value for these unsupported property queries. Native AVFoundation additionally advertises continuous/locked focus and exposure modes for this device; those hardware capabilities are distinct from controls accessible through the current OpenCV wrapper. Native white-balance mode queries did not advertise support. No complex controls or alternative capture backend were added.

## Live pipeline

**PASS for external-source compatibility and responsive preview.** The unmodified study configuration and `webcam` runtime were used with a diagnostic output directory. The application stayed in preparation, without defining a workspace/ROI, accepting masks, starting a trial or creating a sample.

| Check | Result |
| --- | --- |
| External frames reach existing CameraRuntime | PASS, 1920×1080 → 640×360 |
| Latest-frame buffer | PASS; after a 250 ms consumer pause the source advanced 8 IDs and exposed the latest single slot |
| CUTIE worker thread | Started, alive and idle; no error |
| Inference/model initialization | Deliberately skipped: no reviewed food masks |
| Encoded preview production | **26.66 FPS** |
| Researcher browser image refreshes | **29.66/s**, including repeated cached images requested by independent refresh/poll loops |
| Capture during 15.003 s pipeline measurement | 450 frames, approximately 30 FPS |
| Test-client JPEG responses | 326, all decoded successfully at 640×360 |
| Local frame-response p50 / p95 | 0.96 / 1.44 ms |
| Latest-buffer source age mean / p95 | 18.32 / 32.77 ms |
| Researcher diagnostics/revisions update | PASS |
| Reopen through existing camera action | PASS |
| Camera IDs/source timestamps after reopen | Monotonic |
| Mode after reopen | 1920×1080, reported 30.00003 FPS |
| Camera, preview and worker shutdown | PASS; all threads stopped |

Actual distinct encoded preview production and browser image-refresh completions are different measurements. The browser can retrieve the same encoded frame more than once. Participant preview FPS was not measured because the unchanged configured A/preparation state intentionally hides it.

Process CPU usage was 35.14% of one core during the pipeline check, including encoding and the diagnostic HTTP/JPEG client. Camera capture and the UI stayed responsive. Latest-buffer age and local HTTP response time are software measurements; OpenCV does not expose the camera's hardware exposure timestamp, so absolute sensor/USB-to-display latency was not determined.

CUTIE was not initialized and processed zero frames. The worker's 0 FPS / TRACKING STALE diagnostics are expected before reviewed initialization. No Torch/model import occurred. This result does not validate semantic tracking, food masks, sampling quality or tracking accuracy; those remain for the mounted-food pilot.

The explicit reopen action completed and was followed by a two-second successful capture check. It was a planned close/reopen, not an unexpected disconnect. Original source IDs and elapsed timestamps continued monotonically.

## Recording

**PASS.** The existing recorder generated `results/external_camera_validation/recording/camera_raw.mp4`:

- 15.067 seconds, 452 frames, 640×360 at 30 FPS.
- `mp4v` in an MP4 container, approximately 2.52 MB.
- All 452 frames decoded through macOS AVFoundation with valid dimensions/type.
- 452 matching timestamp CSV rows; capture timestamps strictly increased.
- One camera frame was skipped by the recorder's intentional latest-frame policy; the capture source had zero read failures. No recording backlog was accumulated.
- First/middle/late frames showed no obvious corruption. MP4 timing is nominal constant FPS; the CSV preserves actual capture timing/gaps.

No full-resolution or long-duration camera recording was retained.

## Problems found

1. Physical placement currently produces a sideways scene. Orient the camera correctly during mounting; software orientation and configuration were left unchanged.
2. OpenCV/AVFoundation does not expose the requested image-control knobs. This was nonfatal; the successfully negotiated capture mode was used without food-specific tuning.
3. Short delivery jitter and one recorder-only skipped frame were observed as reported above. No repeated frame-read failures, unexpected disconnects, long stalls or software compatibility failure occurred.
4. Continuity-camera availability changed the built-in camera's index during discovery. Native identity, rather than an assumed index, was used to identify the external camera.

The FaceTime camera still opened successfully during discovery, and existing camera/live regression tests passed. No production changes were introduced that could change its capture behavior.

## Code changes

**NONE.** Camera/tracker, ROI, study/participant/researcher UI, sampling/sensor, logging and production configuration files are unchanged. This report and ignored measurement artifacts were added. Temporary diagnostic scripts reused existing CameraSource, CameraRecorder, CameraRuntime and StudyHost; they did not replace production logic.

## Commands, tests and artifacts

Existing camera discovery command used:

```bash
.venv/bin/python -m tools.camera_test --max-index 3 --duration 2 \
  --startup-timeout 6 --output results/external_camera_validation/discovery
```

The 45-second interval/window/recording measurement and idle-worker browser check used temporary scripts with the existing classes. A basic repeat of the external capture check is:

```bash
.venv/bin/python -m tools.camera_test --camera-index 0 --duration 45 --display \
  --output results/external_camera_validation/recheck
```

Relevant existing regression tests:

```bash
.venv/bin/python -m pytest tests/test_live_camera.py \
  tests/test_participant_spatial_context.py tests/test_experiment.py -q
```

**56 tests passed.** The tests use mocks; physical-camera measurements are documented separately above.

Machine-readable evidence under `results/external_camera_validation/` includes `device_mapping.json`, per-index discovery reports, `capture_stability.json`, `live_pipeline_validation.json`, `recording_validation.json`, `scope_verification.json`, diagnostic frames and the short MP4/timestamp CSV. Generated camera data remains ignored by Git.

## Next step

Mount the camera, place the meal, define the study ROI, and run the first real-food pilot.
