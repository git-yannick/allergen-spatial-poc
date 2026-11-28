# Pilot experiment suite

The suite investigates how people develop repeated local sampling and stopping strategies, and how visible spatial sampling history affects those strategies. It adds session/trial orchestration and a participant display around the existing tracking and explicit sampling pipeline. It does not change SAM, change detection or sensor simulation.

## Research manipulation

Both conditions record the same spatial SampleEvent information and use the same scenario-specific sensor logic. The participant display is the manipulation:

| | A: results only | B: results plus spatial history |
| --- | --- | --- |
| Study title | Yes | Same |
| Target-allergen heading and simulation notice | Hidden | Hidden |
| Live meal image and neutral tracked region masks | Hidden | Shown |
| Latest result, chronological sample number/result history | Yes | Same |
| Local numbered result markers | Hidden | Shown |
| Component names, ROI/IDs, numeric coordinates, change scores, researcher warnings | Hidden | Hidden |
| Ground truth, correctness, confidence calibration feedback, next result | Hidden | Hidden |

The shared [participant UI](PARTICIPANT_UI.md) uses green/red/yellow result accents with icons and text. B adds visible spatial context: live meal video, neutral blue-gray food-region masks and confirmed numbered sample markers; both conditions have the same sensor history without thumbnails. A shows no image or spatial area while its internal tracking/logging continue unchanged. There are no coverage maps, whole-component safety colors, sampled percentages or sampling/stopping recommendations. A negative latest result reads No Allergen Detected, while its history label remains Negative. The participant may finish with zero samples or keep sampling beyond the configured result sequence.

## Start an interactive pilot

From the repository root, with the existing dependencies installed:

```bash
.venv/bin/python -m tools.run_experiment \
  --config configs/study_pilot.yaml --participant P001 --mode dry-run
```

The server binds to `127.0.0.1:8765`, prints separate researcher and participant URLs with access tokens, and opens the researcher page. Open the complete participant URL on the participant display. Keep the researcher page on a researcher-only display. Avoid screen mirroring. Tokens are generated for each server launch and carried in the URL fragment; researcher API access requires the researcher token. Condition A cannot fetch historical sample thumbnails or researcher data with its participant token.

Omit `--participant` to use the setup form. It accepts participant ID, mode, scenario, condition order, output directory and session notes. Session IDs are generated automatically; `--session-id` can set an explicit ID. IDs contain letters, numbers, underscores and hyphens. Existing session directories are never overwritten.

The form's default “Configured scenarios” preserves the scenario order in YAML. Selecting a scenario applies it to the assigned conditions. An order override such as `B,A` requires a selected scenario. CLI equivalent:

```bash
.venv/bin/python -m tools.run_experiment --config configs/study_pilot.yaml \
  --participant P003 --mode dry-run --scenario meal_01 --order B,A
```

Use `--port 8766` for a different local port, `--no-browser` to open the printed links yourself, and `--output results/my_pilot` to override the CLI participant session's output root. No external service, OpenAI API, Tk installation or new Python dependency is required.

## Participant and trial flow

1. The participant waits while the researcher prepares the trial.
2. Researcher selects **Begin trial**. Study timing starts here, after preparation/inference.
3. Participant sees the latest result, chronological history and **Take Sample** / **Finish Trial** controls. Target-allergen and simulation notices are hidden in both participant views. B additionally shows live meal video, tracked masks and spatial history; A has a compact sensor-only layout.
4. **Take Sample** (or researcher SPACE) freezes BEFORE. The participant button changes to **Finish Sample**, which invokes the existing AFTER action, also available through researcher ENTER.
5. After AFTER capture the participant sees neutral **Processing...** while the researcher confirms/corrects. The existing sampler draws one simulated result only on confirmation. History updates; B alone adds local final-position markers to the meal image.
6. Participant selects **Finish Trial** when they choose. A pending sample must first be confirmed or cancelled. There is no suggested sample count or stopping threshold.
7. Participant answers **Would you eat this meal?** with **Eat** or **Do not eat**.
8. Participant enters an explicit confidence from **0–100%**, then submits. The input has no preselected confidence.
9. The suite writes and reads back the completed trial checkpoint, then shows **Trial complete. Please wait.** No correctness feedback appears.
10. Researcher advances with **Next / retry cancelled trial**. After all configured trials the session is complete; the final neutral completion screen remains visible.

Shared wording starts in `src/experiment.py:WORDING`, with participant-only control/result copy in `src/experiment_ui.html`; study YAML can override wording. The current participant layout and controls are documented in [PARTICIPANT_UI.md](PARTICIPANT_UI.md). UI state transitions are `PREPARING → SAMPLING → DECISION → CONFIDENCE → COMPLETE`. Cancellation is a separate terminal attempt; retry uses a new trial directory at the same configured order index.

## Researcher controls

The researcher page shows participant/session, scenario, condition, trial phase, sample number, next simulated result, tracking status, sampling state, ambiguity warnings and debug evidence. These fields are not sent to the participant API.

| Control | Action |
| --- | --- |
| Begin trial | Start participant trial after input/masks are ready |
| SPACE / BEFORE button | Explicit sample START |
| ENTER / AFTER button | Explicit clean AFTER; analyze using existing tracked sampler |
| Y / Confirm | Accept association and draw one simulated result |
| N / Reject | Reject event; no result draw |
| ESC / Cancel sample | Cancel pending event; no result draw |
| M or Manual association, then click food | Propose component/location from the captured AFTER mask; Y confirms |
| Note field | Timestamped researcher text marker in the raw event log |
| Cancel trial | End current attempt, preserve its data |
| Next / retry cancelled trial | Advance completed trial or retry cancelled attempt in a new directory |

Tracking preparation/correction reuses the existing research application: **A** accepts masks, **P** plays/pauses, **.** steps, **TAB** selects a component, **E** opens mask editing, **C/B** replace/append a polygon, **ENTER** closes the polygon, and **I/K** select positive/negative correction clicks. While mask review is active, keyboard events go to that editor. The study sampling controls are separate. Manual sample association selects a food in frozen AFTER; it does not alter SAM masks.

Errors stay on the researcher page. Long tracking work runs on a single background worker, while HTTP serves the last published participant/researcher views. This avoids assuming playback-rate tracking and keeps the browser available during slow inference. Queued actions execute in order; request wall-clock times and handled study times are logged, so operator latency can be inspected.

## Scenarios and order

`configs/study_pilot.yaml` is a configurable fixture, not a finalized scientific protocol. Its example peanut scenario and correct decision are simulated study labels, not measured allergen content.

```yaml
version: 1
output_dir: ../results/study
order:
  - {scenario_id: meal_01, condition: A}
  - {scenario_id: meal_01, condition: B}
participant_orders:
  P002:
    - {scenario_id: meal_01, condition: B}
    - {scenario_id: meal_01, condition: A}
scenarios:
  meal_01:
    target_allergen: peanut
    components: [rice, broccoli, tofu, fried chicken]
    sensor_sequence: [NEGATIVE, NEGATIVE, INVALID, NEGATIVE, POSITIVE]
    exhausted_result: INVALID
    ground_truth_decision: DO_NOT_EAT
    dry_run_positions: [[222, 172], [75, 172], [70, 60], [220, 60]]
    tracking_config: lunch_sam2_study.yaml
    initial_masks: ../results/real_videos/lunch_IMG_2807/reviewed/initial_tracking_masks
```

Paths in YAML resolve relative to that YAML. Each trial creates a fresh existing `ConfigurableSensorSimulator` with one wildcard sequence, so the next chronological reading is independent of component choice and identical across conditions. Cancellation/rejection does not advance it. After sequence exhaustion the existing `exhausted_result` is returned indefinitely; no sample limit is imposed. Explicit `sensor_mode: random` and `seed` use the existing seeded random simulator instead. The full scenario and mode are recorded per trial.

## Dry-run mode

Dry-run uses synthetic meal RGB/masks and configured positions with the real `TrackedSamplingController`, detector, SampleEvent, sensor and logger. Controlled internal appearance changes exercise analysis. A displays no image while retaining the same internal frames/masks and spatial assignments. B displays the static meal fixture with neutral masks and confirmed sample markers; synthetic change patches do not become unintended visual cues. A custom static image can be supplied with `image`, `dry_run_boxes` (`[x0,y0,x1,y1]`, one per component) and `dry_run_positions`. These fixtures are not model predictions. Positions cycle to support additional samples.

For a complete scripted session without browser, camera or ML:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m tools.run_experiment \
  --config configs/study_pilot.yaml --participant PTEST001 --mode dry-run --headless-demo
```

It completes three scripted samples per configured trial, submits a decision and 75% confidence, verifies condition visibility and identical paired result sequences, exports CSV, and writes `dry_run_validation.json`. `--demo-samples` changes only this test script's length. It is not a study stopping rule. Every launch creates a distinct session directory. `participant_sampling.png` in each trial captures the participant meal view.

## Live vision mode

```bash
.venv/bin/python -m tools.run_experiment \
  --config configs/study_pilot.yaml --participant P001 --mode live
```

This connects to the existing SAM video pipeline using each scenario's `tracking_config`, reviewed `initial_masks`, shared TrialLogger and existing researcher application. Press A to accept initialization, then Begin trial. P advances the configured recording; SPACE freezes BEFORE while tracking continues, ENTER captures a later clean AFTER, and Y accepts. Saved masks avoid initial segmentation when available. Without `initial_masks`, the existing initial segmentation/review behavior is used. No AFTER segmentation or new ML model is added.

“Live” here means the existing tracked-video runtime. Generic camera capture is available separately through `--mode webcam`, documented in [LIVE_CAMERA_PIPELINE.md](LIVE_CAMERA_PIPELINE.md). The lunch video/checkpoint/reviewed masks are local artifacts excluded from Git. A finite recording must have a later frame available for an AFTER capture. Slow MPS inference is unchanged.

B's participant markers use only finalized, researcher-confirmed SampleEvent coordinates and original sample IDs. They remain at their stored full-frame points, independent of subsequent tracking/bbox changes. Unassigned samples remain in chronological history without a fabricated marker. Historical evidence endpoints are retained for compatibility, but the participant page displays no thumbnails. A is sensor-only; B adds the live image, neutral tracked regions and confirmed spatial history. Internal processing and logging remain the same.

## Logging, restart and export

```text
results/study/P001/session_<id>/
  session.json
  events.jsonl
  trials/trial_001/
    trial.json
    events.jsonl
    samples.csv
    sampling/sample_001/{before.png,after.png,region_000.png,debug.png,...}
    masks/...
    tracking_cache/...         # live mode
  trials/trial_002/...
```

Existing TrialLogger conventions are preserved. `session.json` records participant/session ID, creation time, configured condition/scenario order, notes, config path/hash/snapshot, Git revision, source-code fingerprint and mode. `trial.json` adds an `experiment` record containing scenario/condition/allergen, study phase, start/stop times, duration, per-attempt sample timings, decision and confidence. Its existing `samples` list retains full SampleEvent identity, semantic label, source frames/times, coordinates, region references, research corrections and simulated results in both conditions. Trial `events.jsonl` records study actions, request timestamps, researcher notes and the existing sampler's detailed lifecycle. Logs are saved after meaningful actions, not just at session end.

Study elapsed seconds are separate from video-source seconds. Sampling duration ends at Finish sampling; total trial duration ends at confidence submission. Both durations and the confidence submission time are recorded. These raw fields support sample counts/intervals, time to first sample, stopping point, component sequences/repeats/distinct counts, spatial distributions, results and corrections. Cancelled sample attempts stay explicit and are excluded from completed sample counts.

Completed trials store `final_decision`, configured `ground_truth_decision`, `decision_correct` (0/1), `confidence_percent`, normalized `confidence` and researcher-only `brier_score = (confidence - decision_correct)^2`. These values never appear in participant state.

Reopen saved data after a restart:

```bash
.venv/bin/python -m tools.run_experiment \
  --resume results/study/P001/session_<id>/session.json
```

Completed trials remain complete. An unfinished attempt is preserved and marked INTERRUPTED; the researcher retries that configured order entry in a new trial directory. In-flight manipulation/SAM memory is not resumed. A file lock prevents two running processes from writing the same session. Previously saved samples, decisions and evidence remain available for export.

```bash
.venv/bin/python -m tools.export_study \
  --input results/study --output results/study_exports
```

`trials.csv` has one row per completed trial, including identifiers, scenario, condition, target, mode, sample count, sampling/total durations, final decision/truth/correctness, confidence and Brier score. `samples.csv` has one row per sample record, including cancelled/interrupted attempts with explicit sample `status` and `trial_phase`, identifiers, condition, source/study times, component/label, coordinates, result and correction status. Join by participant/session/trial ID and filter `status == completed` for accepted samples and `trial_phase == COMPLETE` when analyzing only completed trials. Raw JSON/JSONL and PNG evidence remain the source of truth; CSV export does not alter them.

## Validation and limitations

Automated tests exercise session creation, paired visibility/result equality, sampled locations, stopping, confidence/calibration fields, cancellation, persistence/reopening, CSV export, HTTP access separation, a model-free complete A/B session and the live adapter with an injected fake tracker. Existing vision tests remain unchanged. The browser participant and researcher pages are also checked with isolated headless Chrome on synthetic data.

Dry-run validates software/protocol flow, not real-food sample-location accuracy. The example scenarios/wording/order need the researcher's protocol decisions before participant data collection. The recorded-video adapter remains unchanged. The optional [webcam/CUTIE runtime](LIVE_CAMERA_PIPELINE.md) adds generic live capture and independent preview; its mounted external-camera validation remains pending. Existing tracking/alignment/occlusion limitations remain; researcher inspection/correction is required. Stored historical points are not moved through later food deformation or camera motion, and coincident points can overlap. Restart preserves data and retries unfinished attempts rather than reconstructing video tracker memory. Keep researcher-only pages/logs off the participant display.
