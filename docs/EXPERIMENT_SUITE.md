# Experiment suite

The browser application studies repeated local sampling and stopping strategies. The current live path is **webcam + CUTIE-Small**, configured through the guided researcher interface. Read [Getting started](GETTING_STARTED.md) for installation and [Researcher workflow](RESEARCHER_WORKFLOW.md) for operation.

## Research manipulation

Both conditions use the same tracking, sampling controller and configured sensor simulation. The participant display is the manipulation:

| Content | A: sensor results only | B: camera and spatial history |
| --- | --- | --- |
| Title, sampling controls, latest result and chronological history | Shown | Same |
| RGB camera image | Hidden | Shown |
| Distinct food masks, names and food legend | Hidden | Shown |
| Numbered local result markers, when location is available | Hidden | Shown |
| Optional neutral surface-change hatching | Hidden | Shown when researcher enables it |
| Target-allergen heading and simulation notice | Hidden | Hidden |
| Contamination truth, error plan, ROI/IDs, coordinates and diagnostics | Hidden | Hidden |
| Final decision correctness and confidence calibration feedback | Hidden | Hidden |

Food colors identify foods; green/red/yellow numbered markers describe individual sample results. They do not recolor a whole food as safe/unsafe. The interface provides no coverage score, sample target, stopping recommendation or retesting instruction. See [Participant interface](PARTICIPANT_UI.md) for exact content.

## Start and configure

```bash
./scripts/start_study.sh
```

The server binds to `127.0.0.1:8765`, prints token-bearing local links and opens the researcher page. It does not expose a network server. Use another display attached to the same computer for the participant and avoid screen mirroring. Researcher API access requires its separate token; the fixed A-view token cannot fetch camera frames or B's spatial data.

In the guided setup, define participant ID, A/B assignment, food labels/count and sensor mode: **Normal** (default), optional **False Positive**, or optional **False Negative**. These settings are saved with the session. No named target allergen is assigned; simulated contamination remains a researcher setting. The researcher may also enable the default-off surface visualization. Prepare/review every food mask and Accept All. Normal allows a clean meal or a selected contaminated food region and returns correct readings. False Positive sets a clean meal automatically; False Negative requires selecting the contaminated food subregion. Confirm ground truth, then start tracking, open the assigned participant link and Begin Trial. Ground truth follows its selected region and requires explicit review when uncertain; see [Moving ground truth](MOVING_GROUND_TRUTH.md). Advanced retains whole-food contamination.

The normal live template is `configs/study_live_meal.yaml`; `configs/live_camera.yaml` owns camera/CUTIE defaults and `configs/food_initialization.yaml` owns frozen-frame recognizer settings. A new meal needs UI input rather than YAML edits. For CLI options, run `.venv/bin/python -m tools.run_experiment --help`. Pass `--port 8766`, `--camera-index 1`, `--no-record-camera` or `--no-browser` through the start script as needed.

## Participant and sample flow

1. Participant waits during setup; Begin Trial starts study timing.
2. Take Sample captures synchronized BEFORE RGB/masks. Finish Sample captures a later clean AFTER tracking state.
3. Processing runs the existing association method. Qualified assignments complete automatically; uncertain cases open the researcher card before truth evaluation and sensor simulation.
4. If assignment fails or is incorrect, Change food or Change location repairs it first. The BEFORE-image click fallback supports removed pieces. The participant sees neutral Processing; a CV failure is not emitted as a study sensor error. Planned FP/FN errors still apply to final truth.
5. Participant chooses Finish Trial with no prescribed sample count; any active sample must first finish or be cancelled.
6. Participant answers Eat / Do not eat and enters explicit confidence from 0–100%, without a preselected value.
7. Trial complete shows no correctness feedback. Advanced configured sessions can continue to the next trial.

Assignments and corrections use captured source evidence, not later predictions. Automatic proposals use AFTER; Change location uses BEFORE so removed pieces remain selectable. Historical corrections reuse the original measurement/draw and selected source. Participant B points are not projected through subsequent movement. See [guided sample review](GUIDED_SAMPLE_REVIEW.md) and [historical overrides](PARTICIPANT_UI.md#optional-researcher-override).

## Advanced configurations and retained modes

`configs/study_pilot.yaml` is the older scripted A/B fixture with manual sample confirmation. It remains useful for software/protocol checks; its fixed input labels are not the guided live meal. Advanced controls retain manual accept/reject/cancel and configured multi-trial orders. `participant_orders` may override YAML `order` for a participant. A CLI order override requires `--scenario`:

```bash
.venv/bin/python -m tools.run_experiment --config configs/study_pilot.yaml \
  --participant P003 --mode dry-run --scenario meal_01 --order B,A
```

Modes are distinct: `dry-run` is synthetic and model-free; `webcam` is current live CUTIE; `live` is recorded-video SAM2 and needs separate recording/checkpoint/reviewed masks. The latter is documented in [SAM2 tracking](SAM2_TRACKING.md). The installed legacy `food-sampling` command is not the study launcher.

## Sensor modes

| Mode | Counting and result |
| --- | --- |
| Normal (default) | All readings follow ground truth: clean samples NEGATIVE, contaminated samples POSITIVE. No forced errors. |
| False Positive | Clean meal. The first completed reading is POSITIVE; every later reading is NEGATIVE. This is one error across the trial, not one per food. |
| False Negative | The first contaminated reading is NEGATIVE; later contaminated readings are POSITIVE, and clean readings remain NEGATIVE. Earlier clean samples do not consume the one FN. |

The form has these three choices, without probabilities, measurement-number inputs, seed controls or extra checkboxes. Normal retains free clean/contaminated setup and uses the existing `correct` plan. In FN, mark the contaminated region after reviewing masks; clean rice areas do not consume the first contaminated reading. Counters restart each trial. Cancellation/unresolved locations consume no error. Corrections keep the original measurement and saved count snapshot; corrected attribution affects future readings without rewriting unrelated published results. Historical scheduled/probabilistic/per-food plans remain supported by explicit configurations and old records, outside the normal form. See [sample audit details](GUIDED_SAMPLE_REVIEW.md#audit-fields-and-sensor-behavior).

## Logging, restart and export

```text
results/study/<participant>/session_<id>/
  session.json
  events.jsonl
  trials/trial_###/
    trial.json
    events.jsonl
    samples.csv
    sampling/sample_###/...
    masks/...
    live_camera/...
```

`session.json` records participant/session, mode, order, notes, resolved config/hash/snapshot, Git revision and code fingerprint. Trial data records actual condition, food/allergen settings, phase, timings, samples, decisions, confidence and researcher corrections. Existing SampleEvent IDs, semantic labels, source frames/timestamps, positions, uncertainty and captured evidence are preserved. Logs are saved during the session, not only on exit.

Sampling duration ends at Finish Trial; total duration ends at confidence submission. Completed trials store decision, configured truth, correctness, confidence and researcher-only Brier score. Cancelled sample attempts remain explicit and do not count as completed samples. Raw camera recording is optional and documented in [Live camera pipeline](LIVE_CAMERA_PIPELINE.md#logs-and-optional-recording).

Stop with Ctrl+C to finalize capture/MP4. Resume saved data after a restart:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m tools.run_experiment \
  --resume results/study/P001/session_<id>/session.json
```

Completed trials remain complete. An unfinished attempt is preserved as INTERRUPTED and retried in a new trial directory. In-flight tracker memory is not reconstructed. A lock prevents two processes from writing the same session. Closing a browser tab does not stop the server.

## Export

```bash
.venv/bin/python -m tools.export_study \
  --input results/study --output results/study_exports
```

`trials.csv` has one row per completed trial, including identifiers, scenario/condition, mode, sample count, durations, decision/truth/correctness, confidence and Brier score. `samples.csv` includes completed, cancelled and interrupted records with explicit status/phase, source/study times, component/label, coordinates, result and correction status. Additional audit columns preserve automatic/final food and point, automatic/final subregion IDs, attached ground-truth region/membership and tracking status, true/final sensor state and assignment sources. See [Moving ground truth](MOVING_GROUND_TRUTH.md#privacy-surface-cues-and-logs). Join by participant/session/trial ID. Filter `status == completed` and, when appropriate, `trial_phase == COMPLETE`. Raw JSON/JSONL and PNG evidence remain the source of truth; export does not modify them.

## Validation and limits

The model-free suite exercises session lifecycle, A/B separation, automatic/manual completion, correction/RNG replay, uncertainty, persistence, cancellation, export and injected live adapters. Optional Chrome checks exercise the actual browser UI. See [Development](../CONTRIBUTING.md) for commands.

Software checks are not real-food accuracy measurements. [Sample-association validation](SAMPLE_ASSOCIATION_VALIDATION.md) and [surface visualization](SURFACE_CHANGE_VISUALIZATION.md) describe current evidence and open work. Dated tracking/hardware comparisons are in [the archive](archive/README.md). Keep researcher-only pages and logs off the participant display, and back up session data separately from Git.
