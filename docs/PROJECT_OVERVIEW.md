# Current project architecture

This page describes the browser-based live study. Setup and daily operation start in [Getting started](GETTING_STARTED.md) and [Researcher workflow](RESEARCHER_WORKFLOW.md). Historical architecture audits and backend comparisons are in the [archive](archive/README.md).

## Live study path

```text
Camera → latest RGB frame → independent browser preview
             │
             ├─ Frozen setup frame → Grounding DINO + SAM2 proposals
             │                         → researcher review / manual polygons
             │                         → accepted semantic masks + confirmed hidden local truth
             │
             └─ CUTIE-Small MPS worker → latest synchronized RGB/masks
                                          ├─ BEFORE/AFTER sample association
                                          ├─ participant B food overlays
                                          └─ optional CPU surface-change analysis

Explicit sample → food association → configured sensor simulation
                                    → shared result history and event logs
                                    → optional later researcher correction
```

CUTIE is the current webcam tracker. One network/InferenceCore tracks the reviewed objects together using the pinned small checkpoint, existing mixed-precision scopes, fixed setup ROI and maximum internal size 288. Corrections reuse the existing permanent-memory mechanism. Inference runs in one worker; stale camera candidates are not queued. Camera capture, preview and recording remain independent of model throughput. No additional segmentation runs on intermediate frames or sample endpoints.

Automatic initialization is a separate, explicit frozen-frame operation. Labels/count come from the researcher. Proposals are not accepted without review; polygons and disconnected mask parts can be edited manually. `configs/food_initialization.yaml` points to local recognition caches without requiring a private recording.

## Conditions and study behavior

A exposes results and chronological sample history. B adds RGB video, stable distinct food masks/names, local sample markers and a legend. Both use one sampling controller and sensor history. Internal tracking/logging continue in A. Target-allergen and simulation notices are omitted from participant views; researcher settings and durable trial data retain simulation parameters. No named target allergen is assigned in the current form; the legacy schema records unspecified.

The live template automatically accepts qualified food/location/piece assignments. Only uncertain cases open the compact researcher card; Looks correct, Change food and Change location resolve the source before result release. The click fallback uses captured BEFORE evidence for removed pieces. Sensor simulation and the planned FP/FN plan run after final assignment. Historical corrections replay the same measurement/draw. See [guided review](GUIDED_SAMPLE_REVIEW.md).

The guided webcam setup defaults to researcher-selected moving food subregions after food review. Disconnected pieces remain one semantic food/channel. A valid sample point queries the matching selected BEFORE/AFTER subregion/truth snapshot before the existing FP/FN plan; uncertain positions remain unresolved. Uncertain identities require explicit review; historical sample corrections reuse their captured geometry. Neither IDs nor areas reach participant images/payloads. See [Moving ground truth](MOVING_GROUND_TRUTH.md).

Optional surface visualization is off by default. A bounded CPU worker uses existing tracking RGB/masks to mark persistent local appearance changes with neutral hatching. It does not change CUTIE, sampling or sensor results and makes no testing recommendation. See [surface behavior and limits](SURFACE_CHANGE_VISUALIZATION.md).

## Repository ownership

| Path | Responsibility |
| --- | --- |
| `scripts/setup_study.sh`, `tools/setup_study.py` | Fresh-machine dependencies, pinned model assets and offline preflight |
| `scripts/start_study.sh`, `tools/run_experiment.py` | Daily launch and study CLI |
| `src/experiment.py` | Session/trial lifecycle, decisions, confidence, saved state and export |
| `src/experiment_server.py` | Local HTTP server, access tokens and serialized researcher/participant actions |
| `src/experiment_ui.html` | Plain HTML, CSS and JavaScript for both browser roles; no build step |
| `src/experiment_presentation.py` | Participant/researcher state boundaries and image overlays |
| `src/researcher_setup.py`, `src/food_initialization.py`, `src/mask_editor.py` | Editable meal setup and frozen-frame mask review |
| `src/camera_source.py`, `src/camera_recording.py` | Generic camera capture, bounded frame storage and optional raw MP4 |
| `src/camera_runtime.py`, `src/live_tracking.py`, `src/live_cutie.py` | Camera study adapter, worker, frozen CUTIE settings and corrections |
| `src/cutie_tracking_experiment.py` | Shared official CUTIE inference implementation reused by live mode and experiments |
| `src/tracked_sampling.py`, `src/tracked_change.py`, `src/completed_sample_review.py` | Synchronized endpoint evidence, association and later correction |
| `src/sample_assignment.py` | Automatic-acceptance policy, uncertainty card, staged edits and captured BEFORE fallback |
| `src/subregion_ground_truth.py` | Mask-only subregion identities, attached truth, confidence gates and immutable sample snapshots |
| `src/local_ground_truth.py` | Shared truth validation/audit fields and retained fixed-area mode |
| `src/sensor_simulation.py`, `src/data_logger.py` | Reproducible sensor behavior and trial/sample evidence |
| `src/surface_changes.py` | Optional latest-only CPU appearance-change visualization |
| `configs/` | Camera defaults, study templates and specialized research configurations |
| `tests/` | Model-free regression tests; optional browser checks |
| `benchmarks/`, specialized `tools/` | Optional profiling, comparisons, recorded-video and dataset workflows |

## Configuration and data

`configs/study_live_meal.yaml` supplies the guided live template. `configs/live_camera.yaml` supplies camera defaults and exact CUTIE pins. `configs/food_initialization.yaml` supplies frozen-frame recognizer defaults; model IDs/revisions are centralized in `src/config.py`. Paths in YAML resolve relative to that YAML file. CLI output paths resolve from the working directory.

Runtime data goes to `results/study/<participant>/session_<id>/`, including trial settings, reviewed masks, events, samples and optional camera recordings. `.cache/` contains downloaded source/models. These and `.venv/` are ignored by Git. Source control contains code, configuration, tests and documentation, not private footage or participant data. Archive reports may refer to local evidence that is intentionally absent from a clone.

## Retained research workflows

`--mode dry-run` uses a synthetic fixture; `--mode webcam` is the live CUTIE study; `--mode live` retains recorded-video SAM2 playback. `tools.track_food` and [SAM2 tracking](SAM2_TRACKING.md) are specialized recorded-video tools. The older `food-sampling` / `src.app` entry point retains legacy defaults and is not the study launcher.

SAM2, optical-flow baselines, MealState tools and benchmark adapters remain for reproducibility. Some utilities named `meal_*` and `benchmarking` are also imported by the current live application. Their names do not establish that they are unused; they were not removed as cleanup. Optional backend dependencies live under `benchmarks/requirements/` and are not installed for the live study.

Tracking accuracy, sample association and real cutting behavior remain research limitations. Stable IDs are not evidence of accurate masks; the interface does not determine allergen content or food safety.
