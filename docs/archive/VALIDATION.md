> **Historical research record.** Measurements and implementation statements below describe that recorded stage, not current installation instructions. Use [Getting started](../GETTING_STARTED.md) and [Project overview](../PROJECT_OVERVIEW.md) for the live CUTIE study. Referenced local results are not included in Git.

# Validation record

> **HISTORICAL — original prototype validation (2026-11-08).** This record covers earlier sampling/optical-flow behavior and its original test suite, not the current SAM 2 architecture or a new test run. See [PROJECT_OVERVIEW.md](../PROJECT_OVERVIEW.md) and [SAM2_TRACKING.md](../SAM2_TRACKING.md) for current guidance.

Validated on 2026-11-08 using Python 3.12.4, Apple Silicon macOS, OpenCV 4.14.0.94, NumPy 2.5.4, PyTorch 2.9.0, torchvision 0.24.0, and Transformers 4.57.1. `pip check` reported no broken requirements.

The prototype was built through the requested phases, with runnable checks at each step:

| Phase | Check |
|---|---|
| 1: structure/viewer | Synthetic frame source, random access to last frame, rendered video/side panel |
| 2: explicit samples/logging | Coordinate hit/UNKNOWN/ambiguity tests, SPACE-style event creation, pending state, before-frame export, JSON/CSV persistence |
| 3: simulated sensor | Independent per-label sequences, exhaustion to INVALID, seeded random results, invalid configuration rejection |
| 4: pretrained segmentation | Synthetic backend contract/NMS tests, then real checkpoint load and inference on CPU and MPS |
| 5: component tracking | Textured component translation retains ID; uncertainty and deterministic backward seek; correction invalidates future predictions |
| 6: before/after | Exact 0.25 synthetic changed-pixel ratio, noise suppression, unchanged image, background translation, independent before snapshot, full sample export |
| 7: overlays/history/UI | Event routing for sample, confirmation, frame stepping, reset; native-coordinate mapping; rendered previews |
| 8: correction | Polygon replacement/appending/rejection, ID retention, no reuse after deletion, pending-sample association preserved through correction |

The 22-test automated suite also writes and decodes a real MP4 file, checks natural image-sequence ordering, executes a complete scripted experiment, and checks the unbounded buffered-source contract with a synthetic stub. It does not download or load ML weights.

The scripted run with `configs/demo.yaml` exported:

| Sample | Association | Simulated result | Visual change | Score |
|---|---|---|---|---|
| 1 | chicken / component_01 | NEGATIVE | false | approximately 0.050 |
| 2 | chicken / component_01 | POSITIVE | true | approximately 0.185 |
| 3 | UNKNOWN | INVALID | false | 0.000 |

The second sample's after mask is explicitly corrected using synthetic fixture data. The log labels that correction; these scores demonstrate pipeline behavior and are not an estimate of tracking/recognition accuracy. CPU flow results may vary slightly by OpenCV build. JSON, CSV, before/after frames, component masks, change masks, correction events, preview, and disk tracking snapshots were inspected.

`scripts.make_demo --images` generated a 100-frame, 20 fps MP4 and a matching image sequence. File decoding was exercised at frames 0, 50, 10, and 99, including a backward seek.

Both pretrained checkpoints downloaded successfully (approximately 807 MB total cache). An existing local meal photograph in the separate `allergen_vision_poc` workspace was used read-only. An MPS run with absent candidate labels (`chicken`, `rice`, `broccoli`) returned zero proposals. A CPU run with visible candidates (`pasta`, `green beans`, `omelette`) produced eight proposals. The final integrated app also completed detector and SAM mask inference on MPS using those visible candidates, with no CPU fallback. Some proposals were incorrect and overlapped other labels: this is a documented reason to review/reject or replace masks, not evidence of reliable food classification. No real photograph, dataset, or annotation from that older project was copied into this source tree. Actual checkpoint commit IDs were recorded in the generated trial JSON and then pinned in the default configuration.

The first GUI launch inside the macOS execution sandbox was terminated by the environment before a window could open. The same OpenCV application was then launched outside the sandbox, displayed for ten event-loop iterations, saved its preview, and exited with status 0. This verifies native-window creation and shutdown; automated handler tests exercise keyboard/mouse routing. A human usability trial with a participant and a real manipulation video has not been conducted. CUDA and Windows/Linux desktop behavior have not been tested on this machine.

The subsequent automated dataset extension has **39 passing tests** and completed a real ten-case FoodSeg103 run, a fresh two-case smoke run, two cases across five synthetic tracking variants, full prediction-cache reuse, and repeat checks of the original sampling demo/native UI. See [docs/archive/BENCHMARK_VALIDATION.md](BENCHMARK_VALIDATION.md) for exact commands, empirical scores, dependency compatibility, and the explicitly limited BenchSeg adapter validation.

The tracking-video visualization extension has **44 passing tests** and exports all ten annotated MP4s for the two-case temporal run. Every output passed native macOS AVFoundation playability checks; representative QuickTime playback was verified. Core tracking/scoring source hashes and all saved temporal metric values remained unchanged. See [docs/archive/TRACKING_VIDEO_VALIDATION.md](TRACKING_VIDEO_VALIDATION.md) for paths and validation details.
