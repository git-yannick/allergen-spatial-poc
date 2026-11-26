# Participant interface

The study uses one shared participant page for `dry-run`, `live` (recorded video), and `webcam`. Condition A presents sensor results only. Condition B presents the same sensor interface plus visible spatial context: live meal video, neutral tracked food regions and confirmed spatial sampling history. The page does not expose the condition name. Researcher controls, tracking, camera capture, sampling analysis, sensor simulation, condition assignment, logs, final decision and confidence collection retain their existing behavior.

## Start the application

```bash
# Model-free pilot with the normal session and sampling controller.
.venv/bin/python -m tools.run_experiment \
  --config configs/study_pilot.yaml --participant P001 --mode dry-run

# Existing recorded-video mode; researcher controls playback as before.
.venv/bin/python -m tools.run_experiment \
  --config configs/study_pilot.yaml --participant P001 --mode live

# Existing asynchronous webcam/CUTIE runtime.
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m tools.run_experiment \
  --config configs/study_pilot.yaml --participant P001 --mode webcam \
  --camera-config configs/live_camera.yaml --camera-index 0
```

Open the complete participant URL printed in the terminal on the participant display, and the researcher URL on a separate display. Researcher preparation and Begin trial are unchanged. See [experiment setup](EXPERIMENT_SUITE.md) and [camera setup](LIVE_CAMERA_PIPELINE.md).

## Participant-visible layout

The vertical layout fits 1280×800 and 1440×900 laptop viewports:

1. Title and target allergen. B additionally shows the live meal image with neutral current masks and confirmed sample markers; A has no image element, image placeholder or participant frame requests. The B image retains its aspect ratio and uses the existing independent preview.
2. One **Take Sample / Finish Sample** button with neutral instructions.
3. **Latest Sensor Result**, including an icon, result text and the confirmed Sample N.
4. Scrollable **Sampling History**, showing only chronological sample IDs and sensor results.
5. **Finish Trial**, followed by the existing simulated-sensor notice.

There are no history thumbnails, component names, ROI boxes, tracking IDs, diagnostics, change-detection regions, safety regions or sampling/stopping recommendations. Only B shows tracked region boundaries, using a neutral appearance independent of sensor results. Result colors are green for Negative, red for Positive and yellow for an actual enabled Invalid result. Icons and text carry the same meaning, so color is not the sole cue. There is no legend and no extra result category. Invalid is not displayed preemptively; it appears only if a finalized event actually contains `INVALID`.

Before the first confirmed event the latest card reads **Not Sampled Yet**. A negative result reads **No Allergen Detected**, positive **Allergen Detected**, and invalid **Result Uncertain**, each with Sample N. History retains the established short Negative / Positive / Invalid terminology and contains no semantic or spatial descriptions.

## Conditions A and B

One shared participant renderer inserts an optional spatial area for B. The sensor controls, wording, typography, result card, history, Finish Trial button and their spacing/sizing remain identical. A omits the spatial area entirely and vertically centers the compact sensor stack, without replacement graphics or a blank camera slot.

**A: sensor results only.** No participant-facing camera, masks, outlines, markers or other spatial visualization is rendered. Camera capture, CUTIE updates, BEFORE/AFTER analysis, component assignment, researcher confirmation and spatial logging continue unchanged internally. Positions and automatic/final assignments remain in the same existing logs.

**B: sensor results plus visible spatial context and spatial sampling history.** The existing live RGB feed shows current full-view tracked masks, then confirmed numbered sample markers on top. This manipulation provides the image, region structure and sample locations, rather than only previous sample points. No semantic component names or tracking diagnostics appear.

All component regions use the same low-saturation blue-gray outline with a dark neutral under-stroke for contrast and a subtle 7% neutral fill. Fill is applied once to the union of current masks. Appearance never depends on component label/ID, confidence, Positive/Negative/Invalid results or which areas were sampled. Green/red/yellow remain sensor-result colors in cards, history and local markers. No whole component is categorized as safe, dangerous, sampled or needing a sample.

Each marker belongs to a researcher-confirmed completed SampleEvent with a valid stored `x,y`. Its number is the original `sample_id`, matching history; cancelled IDs are not renumbered. Markers use the final stored location after any researcher override. Automatic detections and provisional locations never appear, including during Processing.

Markers remain at their stored full-frame coordinates. They are not projected through later component masks or bbox changes, and tracking uncertainty does not move or hide them. This is historical point evidence, not a claim that a whole food or surrounding area has a sensor result. Moving food/camera can leave a historical point over different current imagery; this UI deliberately does not invent a new sample location. An event with no final position remains in history without a fabricated marker. Coincident stored points can overlap visually.

`participant_markers()` is the current participant renderer's source. The older projected `current_markers()` helper remains available to existing analysis/demo callers; it does not drive the shared participant page. Historical evidence endpoints remain compatible, but the page displays no thumbnails. The A/B manipulation is the presence or absence of the entire participant-visible spatial context.

## Sampling state machine

| Existing controller state | Participant button | Behavior |
| --- | --- | --- |
| No active sample | Take Sample | Calls the existing `sample_start` / BEFORE capture |
| `SAMPLING_STARTED` | Finish Sample | Calls the existing `sample_complete` / AFTER capture |
| Capture request queued/running | Processing... | Disables new sample actions immediately |
| `ANALYZING` / `AWAITING_REVIEW` | Processing... | Keeps prior confirmed results visible; no provisional information |
| Researcher accepts, rejects or cancels | Take Sample | Uses the resulting existing controller state; only accepted events add results |

Finish Sample uses the same AFTER action as researcher ENTER. The participant action allowlist now permits that capture action, while confirmation, rejection, manual override, mask editing and camera setup remain researcher-only. No sampling logic is duplicated. The server exposes a neutral pending-action flag so a slow capture cannot briefly re-enable the button, and rejects duplicate capture requests while one is pending.

The researcher still reviews/corrects the AFTER association and explicitly confirms before the existing simulator draws a result. The participant sees only **Processing... / Please wait.** and receives no indication that a researcher corrected anything. On acceptance, the latest result, chronological history and B marker update together from the final event. Rejected/cancelled samples do not appear as sensor results.

In recorded-video mode, the researcher must still play/advance to a later clean AFTER frame using the existing controls. The UI does not change playback, camera or tracker behavior.

## History, stopping and separation

All completed, researcher-confirmed sample IDs/results remain in the list; long history scrolls without a collapsed menu. Scroll position is retained while reviewing older results, and the list follows newly appended results if already at the bottom. The latest card derives from the same history. Finalization and location logging use the existing SampleEvent model and log schemas.

**Finish Trial** invokes the existing finish-sampling action. It works with zero confirmed samples and has no minimum, target or cap. An in-progress sample must be resolved first, as required by the existing controller. The existing Eat / Do not eat decision and explicit 0–100% confidence input then run unchanged, with no preselected confidence or correctness feedback.

Sampling progress is intentionally absent: no region counts, denominator, percentage, progress bar, coverage score or remaining-area indicator. Such a target could bias participants' independent stopping decisions. Chronological sample IDs identify evidence and do not imply how many samples should be taken.

Participant API history contains only `sample_id` and `result`. It excludes food/component names, automatic or final component assignment, ground truth, FP/FN metadata, researcher notes/overrides, tracking freshness/latency/FPS and camera errors. Researcher rendering and controls remain separate. Both conditions run the same internal camera/tracking/sampling/logging path. A hides all participant-visible spatial information; B displays neutral mask geometry and confirmed point history. Neither rendering branch changes SampleEvents or internal assignments.

## Validation and screenshots

```bash
.venv/bin/python -m pytest -q

# Installed Chrome/Chromium is used only by this optional validation command.
# Default: generated demo image, no physical camera or model.
.venv/bin/python -m tools.validate_participant_ui

# Reuse existing RGB and tracking-frame-zero masks; no inference.
.venv/bin/python -m tools.validate_participant_ui \
  --meal-image results/cutie_cross_video/IMG_3032/setup/initial_frame.png \
  --tracking-results results/cutie_cross_video/IMG_3032/full-pipeline/rep_01/pipeline \
  --output results/participant_spatial_context
```

`--chrome <executable>` selects an installed browser and `--output <directory>` changes the artifact location. No new frontend framework, browser package, model or camera dependency is introduced. Test-specific sensor sequences and generated masks are confined to the software fixture. With `--tracking-results`, existing frame-zero tracking masks (reviewed initialization) replace the rectangular fixture masks; no segmentation or model inference runs. In either case, production study scenarios and simulator probabilities are untouched.

The latest representative 1280×800 screenshots are saved under `results/participant_spatial_context/` (the generic command defaults to `results/participant_ui/`):

- `condition_a_before.png`
- `condition_a_two_samples.png`
- `condition_b_before.png`
- `condition_b_positive.png`
- `condition_b_positive_negative.png`

The same five states at 1440×900 are in `results/participant_spatial_context/1440x900/`. `validation.json` records browser/button, scroll, privacy, stopping and image-comparison checks. Generated screenshots and software-test sessions remain ignored by Git.

The browser check operates the actual participant buttons and existing AFTER/researcher-confirmation pipeline. It verifies no provisional result, 40-row scrolling, zero-sample stopping, unchanged decision/confidence controls, and an enabled Invalid result. It checks that A has neither camera DOM/placeholder nor participant frame requests, while B has the spatial area. For matching events, it compares identical sensor text, exact computed styles, dimensions and normalized sensor-stack interior pixels across A/B. Raster comparison excludes the outer two-pixel edge and bounds residual text/edge antialiasing to less than 0.1% of interior pixels and less than 0.02 mean channel levels; it does not require the full screenshots to match, because spatial context and layout now deliberately differ. It also checks both laptop sizes for overflow and checks rendered participant content for forbidden diagnostics/progress.

Automated Python tests exercise both conditions, identical internal location logging, marker IDs and fixed final coordinates, manual correction, cancellation/unlocated events, source-independent view state, both capture actions, duplicate-request handling and participant/researcher authorization. Existing tracking, webcam and recorded-video tests remain in the full suite. Additional tests verify neutral masks independent of labels/status, sensor-colored markers drawn above masks, no provisional geometry, and active camera tracking and spatial logging in A. Screenshots use fixture events, existing meal RGB and cached region masks; they do not evaluate segmentation accuracy or actual allergen content.

The latest browser report is `results/participant_spatial_context/validation.json`. Source-scope verification accompanies it and checks that tracker/camera, sampling/sensor, logging, study logic, production configurations and researcher rendering are unchanged by this presentation update. This is a software/visual validation; a complete researcher-operated pilot remains the next study check.

Validation on 2026-11-26: **238 tests passed**, including both webcam preview branches and active tracking/spatial logging in A. All browser checks passed at 1280×800 and 1440×900. The five requested states were visually inspected: A has no spatial area; B has clear neutral food-region masks with numbered markers above them. Matching sensor text, computed styles and dimensions were identical across conditions. No new model inference was run.
