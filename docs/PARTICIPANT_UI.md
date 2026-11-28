# Participant interface

One participant page serves recorded video, practice input and the live webcam study. A shows sensor results only. B adds the live meal, distinct food colors, visible food names and completed sample markers. Internal camera/tracking/sampling remain active in both conditions. Both share the decision and confidence flow. The target-allergen heading and simulation notice are omitted from both participant views, including the image legend. Target-allergen configuration and simulation/audit information remain in the researcher interface and trial data.

## Start

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m tools.run_experiment \
  --config configs/study_live_meal.yaml --mode webcam --record-camera
```

Use the researcher setup to define the experiment and reviewed meal masks, start tracking, then open/copy the intended participant A/B link and Begin Trial. The new live-meal configuration defaults to **automatic sample completion**. Manual researcher confirmation remains an explicit Advanced setting for legacy/protocol checks; the original pilot template retains its behavior. See [researcher workflow](RESEARCHER_WORKFLOW.md).

## Visible spatial context

B shows the original RGB image with semi-transparent categorical masks. Each stable component ID receives a stable food color, independent of contamination, sensor outcome and tracking confidence. Names appear directly on the regions in contrast-backed labels. The side legend gives the exact configured names, including Unicode labels, and explains green/red/yellow sample markers and optional surface hatching. On narrow screens it moves below the image. B also includes the food label in sample history/latest-sample text; unresolved associations read Unassigned. Internal IDs, thresholds, contamination truth, error schedules and diagnostics are not exposed.

Food colors distinguish foods and have no allergen/safety meaning. Red/green/yellow numbered markers and result cards still describe the simulated measurement. They do not recolor entire components by sensor result.

The researcher's **Show possible surface changes** switch enables neutral hatching labelled **Possible surface change**, with no recommendation or notification. It does not affect samples or sensor results and is not cleared by taking a sample. The feature is optional/default-off and records its trial setting and evidence separately. See [surface visualization](SURFACE_CHANGE_VISUALIZATION.md).

A contains no camera element, food legend, food labels or frame requests. The fixed A-view token cannot fetch the camera image. Both links share one session, sampling controller and result history, and do not double-draw results.

## Sample flow without a researcher gate

1. Take Sample captures BEFORE.
2. Finish Sample captures AFTER and runs the existing appearance-change association.
3. After processing, the application releases the result automatically and enables the next sample. It does not wait for a researcher click.

Processing is still visible while an HTTP action/analysis is running. Duplicate requests remain blocked. No pending result is displayed as final. An ambiguous/no-change association completes as unassigned; the food-dependent simulator returns INVALID, shown as Result Uncertain. The participant can continue. No food or sample point is guessed to conceal the ambiguity.

The updated detector can identify the food while leaving its precise location uncertain (`FOOD_IDENTIFIED`). B then shows the food name plus “location uncertain”, receives the normal simulated result and displays no point marker. Missing coordinates do not require researcher confirmation. A retains its sensor-only content. See [detector changes and validation](SAMPLE_ASSOCIATION_VALIDATION.md).

Each automatic event has `review_decision=automatic`, `researcher_confirmed=false` and `comparison_metadata.completion_mode=automatic`. It remains a durable completed SampleEvent. In manual mode the original accept/reject/cancel workflow remains available.

## Optional researcher override

Completed samples appear in the researcher history with **Override**. This opens the original captured AFTER RGB and masks from disk, independently of any new sample in progress. Choose a food then click its corrected location, or click a location directly. The existing unique-mask point validation is reused. Changes apply immediately; Done closes the editor. The participant's result/history and any stored marker update on the next poll. Tracking, capture and the next sample continue while the researcher edits an older one.

For the food-dependent simulator, the corrected region's configured contamination is reevaluated using the **original measurement number and original probability draw**. No sensor cursor, RNG state or measurement count advances. A planned error remains attached to its original measurement number. Original/updated component, position, sensor result and simulation evaluation are preserved in `comparison_metadata.correction_history` and `completed_sample_corrected` events; the original result also stays in `original_sensor_result`. Older wildcard/random sensor modes do not depend on food identity, so their drawn result remains unchanged.

Corrections cannot substitute later tracking masks for the historical evidence. Markers use the final stored coordinates in that captured AFTER frame; they are not projected through later food movement. An unresolved location has no invented marker. Coincident points can overlap.

## Validation and scope

The optional Chrome tests cover food names/legend/colors, A's missing spatial DOM, automatic results, an unresolved sample that permits the next measurement, and a late correction while a new sample is active. Unit tests also cover correction after later measurements, sensor replay without RNG/cursor changes, cached-mask use despite a later lost mask, invalid correction points, and duplicate Finish requests. Existing manual-mode regressions remain exercised explicitly.

Initial UI validation on 2026-11-27 completed with **290 passed**; the automatic-mode headless demo completed two A/B trials with four samples and a successful export. After the association update, `RUN_RESEARCHER_BROWSER_TESTS=1 .venv/bin/python -m pytest -q` completed with **312 passed**. These checks use fixtures/cached evidence; a new live camera session remains to be tested.

The optional surface-cue/side-legend update on 2026-11-28 passed **330 tests**, including the actual detector and toggle in Chrome. See [surface validation and limitations](SURFACE_CHANGE_VISUALIZATION.md); a real cutting sequence remains to be evaluated.

`results/participant_auto_ui_validation/` contains model-free browser screenshots and `cached_real_meal_labels.png`, rendered from saved RGB/masks without new ML inference. `04_food_identified_location_uncertain.png` shows automatic release with a known food and uncertain location. These are workflow checks; the separate [sample-association validation](SAMPLE_ASSOCIATION_VALIDATION.md) reports the real-meal replay and remaining recognition limits.
