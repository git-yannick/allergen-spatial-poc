# Food sampling study

A local HCI research application for repeated food-allergen sampling. Researchers define the meal, review initial masks, and run either **A: sensor results only** or **B: camera, food masks and spatial sample history**.

The current live application uses **CUTIE-Small on Apple Silicon / PyTorch MPS**. Grounding DINO and SAM2 propose masks on the frozen initialization image; continuous tracking and sample analysis reuse the accepted masks. Sensor results use researcher-defined food-subregion contamination and error settings; legacy whole-food truth remains available. Neither study interface assigns a named target allergen; the participant interface omits the simulation notice.

## Start here

Live tracking requires **an Apple Silicon Mac, native Python 3.12, Git, and a camera**. The validated machine is an M1 MacBook with 16 GB unified memory. A webcam or UVC USB camera works through OpenCV. Use a browser and a second display for the participant. Other hardware is not validated for live tracking.

```bash
git clone https://github.com/git-yannick/allergen-spatial-poc.git
cd allergen-spatial-poc
./scripts/setup_study.sh
./scripts/start_study.sh
```

Setup installs pinned live dependencies and downloads the exact CUTIE source/checkpoint and frozen-frame recognition models into `.cache/`. Matching files are reused; mismatched CUTIE files are preserved and reported. Internet access is needed for the first setup. No private lunch recording, dataset, API key, Node.js or frontend build is needed. Setup does not open the camera or start a study.

The start command checks the installation, disables MPS CPU fallback, opens the researcher interface and enables camera recording. In the researcher page:

1. Enter the participant ID, choose condition A/B, and define the food labels and sensor-error behavior.
2. Start the session, prepare masks, detect food components, and review or draw every food region.
3. Accept all food regions. **Normal** (default) allows a clean or contaminated meal with correct readings. Optional **False Positive** uses a clean meal; **False Negative** requires selecting the contaminated food region. Select **Confirm ground truth**.
4. Start tracking, open the assigned participant link, and select **Begin Trial**.
5. Clear sample assignments release results automatically. Only uncertain samples open a review card: use **Change food** or **Change location** when needed, then **Looks correct**. The participant waits in neutral Processing during review.
6. Complete the decision/confidence flow, then stop the server with **Ctrl+C** to finalize recordings.

Read [Getting started](docs/GETTING_STARTED.md) for prerequisites and troubleshooting, then use the [Researcher workflow](docs/RESEARCHER_WORKFLOW.md) during the experiment. No YAML editing is needed for a different meal. Multiple disconnected pieces share one semantic food ID. Private subregion IDs let contamination move with its selected food region. Ambiguous identity or substantial shape changes require researcher review. An uncertain sample position stays unresolved until corrected. See [Moving ground truth](docs/MOVING_GROUND_TRUTH.md).

During initial food detection/assignment, **New frame & detect again** starts over on a newer camera image. Review the new masks and allergen locations before starting tracking; previous approvals are cleared.

## Try the interface without a camera or models

```bash
./scripts/setup_study.sh --demo
./scripts/start_study.sh --demo
```

This uses synthetic shapes and no ML inference. It exercises the study UI, sampling, decisions and exports; it does not assess food recognition or tracking. Demo food labels stay tied to its four fixture regions. See [Getting started](docs/GETTING_STARTED.md#model-free-demo).

## Daily commands and saved data

```bash
# Offline environment/model check; no camera or server.
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m tools.setup_study --check

# Choose another camera, or disable recording.
./scripts/start_study.sh --camera-index 1
./scripts/start_study.sh --no-record-camera

# A separate port if another process uses the default 8765.
./scripts/start_study.sh --port 8766
```

Session files are written to `results/study/<participant>/session_<id>/`. Raw camera video and capture timestamps are inside each trial's `live_camera/recording/` directory. The researcher UI and CLI export CSVs; see [Experiment suite](docs/EXPERIMENT_SUITE.md#export). Results, recordings, caches, virtual environments and model weights are ignored by Git. Keep study data backed up separately.

## Documentation map

| Read | Purpose |
| --- | --- |
| [Getting started](docs/GETTING_STARTED.md) | Fresh-machine installation, checks, launch and troubleshooting |
| [Researcher workflow](docs/RESEARCHER_WORKFLOW.md) | Guided preparation and trial operation |
| [Participant interface](docs/PARTICIPANT_UI.md) | Exact A/B content, sample flow and corrections |
| [Project overview](docs/PROJECT_OVERVIEW.md) | Current architecture and repository map |
| [Live camera pipeline](docs/LIVE_CAMERA_PIPELINE.md) | Camera, CUTIE, timing, recording and failure behavior |
| [Experiment suite](docs/EXPERIMENT_SUITE.md) | Sessions, advanced configuration, resume and CSV export |
| [Guided sample review](docs/GUIDED_SAMPLE_REVIEW.md) | Automatic acceptance, uncertainty fallback, source evidence and intervention logs |
| [Moving ground truth](docs/MOVING_GROUND_TRUTH.md) | Stable food-subregion IDs, attached contamination, warnings and historical overrides |
| [Sample association](docs/SAMPLE_ASSOCIATION_VALIDATION.md) | Current detector, replay evidence and limits |
| [Surface visualization](docs/SURFACE_CHANGE_VISUALIZATION.md) | Optional neutral hatching, side legend and validation |
| [Development](CONTRIBUTING.md) | Tests, dependency ownership and documentation conventions |
| [Research archive](docs/archive/README.md) | Historical model comparisons, audits and validation reports |

`src/` contains Python services and the plain HTML/CSS/JavaScript browser interface; `tools/` contains CLI entry points; `configs/` contains editable defaults; `tests/` contains software tests. `benchmarks/` and the specialized SAM2/MealState tools remain available for research reproduction and are outside the normal live-study setup.

## Current limits

Initial masks require visual review. Tracking can lag or lose regions during occlusion and fast manipulation. Sample association is heuristic and can remain unassigned or identify a food without a precise point. The optional, default-off surface-change overlay is an appearance cue; real cutting validation remains open. RGB does not establish allergen content or food safety. The older recorded-video mode uses SAM2 and requires separate assets; its setup is in [SAM2 tracking](docs/SAM2_TRACKING.md).
