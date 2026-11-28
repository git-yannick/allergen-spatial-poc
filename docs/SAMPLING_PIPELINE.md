# Explicit sampling on tracked food components

This page describes the shared sampling implementation and optional recorded-video controls. The current webcam study releases samples automatically, with optional later override; use [Researcher workflow](RESEARCHER_WORKFLOW.md) for normal operation.

This optional prototype adds explicit sample events on top of the reviewed tracking pipeline. It uses existing tracked masks and stable semantic IDs to locate visible endpoint changes. Image change alone never starts a sample. Molecular results come from the existing simulator, independently of image appearance.

The default tracking, MealState and benchmark paths retain their existing behavior. This is a development workflow, before the Condition A / Condition B experiment interface.

## Run a minimal demo

From the repository root, using the existing virtual environment:

```bash
.venv/bin/python -m tools.demo_sampling --output outputs/sampling_demo
```

This runs six synthetic cases with scripted explicit start, complete and researcher acceptance. It loads no model and opens no window. Each run creates a new `outputs/sampling_demo/trial_###/` directory containing:

- `demo_summary.json`: expected/actual statuses and debug-image paths.
- `sampling/sample_001/debug.png` through `sampling/sample_006/debug.png`: BEFORE/AFTER masks, changed region, association, sample marker where assigned, and simulated result.
- `trial.json`, `samples.csv`, `events.jsonl`: structured records.
- `sampling/sample_###/before.png`, `after.png`, `window_*.png`, and `region_*.png`: captured RGB evidence and change masks.
- `masks/`: frozen tracked masks, referenced in `trial.json` component snapshots.

Expected cases:

| Case | Controlled input | Status | Assigned food |
| --- | --- | --- | --- |
| A | New lighter patch in chicken | DETECTED | fried chicken |
| B | New lighter patch in tofu | DETECTED | tofu |
| C | Transient chopsticks, absent from clean AFTER | NO_VISIBLE_CHANGE | UNKNOWN |
| D | Multiple foods move independently | AMBIGUOUS | UNKNOWN |
| E | Identical endpoints | NO_VISIBLE_CHANGE | UNKNOWN |
| F | One food translates without appearance change | NO_VISIBLE_CHANGE | UNKNOWN |

These are synthetic checks, not an accuracy evaluation of real cuts. Unit tests also cover actual removed pixels, rotation, common camera translation, changes after component movement, and two strong appearance changes.

## Use the existing lunch tracker

With the local lunch video, SAM checkpoint and reviewed initial masks already available:

```bash
.venv/bin/python -m tools.track_food \
  --config configs/lunch_sam2_study.yaml \
  --review --sampling \
  --initial-masks results/real_videos/lunch_IMG_2807/reviewed/initial_tracking_masks \
  --output outputs/lunch_sampling
```

The saved initialization frame is checked against the native source, then its masks are scaled to the study preset's tracking view. No initialization segmentation is needed when these masks are supplied. Normal SAM tracking still runs as playback advances. Sampling analysis adds no model calls or AFTER re-segmentation.

`--sampling` explicitly enables `sampling.enabled`, disables `meal_states.enabled`, and enables `tracking.tracking_only` to preserve the reviewed identity registry. It requires `--review`. The resized study preset is supported in this mode; its event coordinates refer to the tracking view, not the native video resolution. Results go to a new `outputs/lunch_sampling/trial_###/` directory with the same sampling artifacts as the demo, plus the existing tracking outputs.

## Event flow and controls

1. Review initial masks and press **A** to accept; use the existing **P** play/pause and stepping controls.
2. Press **SPACE** to start a sample. The controller copies the current RGB frame, masks, stable IDs and source timestamp into a frozen BEFORE snapshot. No location click or sensor draw is needed.
3. Tracking continues during playback. Manipulate the food and move hands/chopsticks away.
4. Press **ENTER** on a later clean frame. The controller captures AFTER, pauses playback, computes local change evidence and shows the proposed association and ranking scores.
5. Press **Y** to accept, **N** to reject, or select a food/location by clicking the frozen AFTER image and press **M** to propose a manual override, then **Y**. **TAB** also selects a component; the clicked location must uniquely belong to that component.
6. Acceptance creates the SampleEvent, draws one simulated result, logs it and saves the annotated debug PNG. Resume with **P** for the next sample.

**ESC** cancels a pending sample. Rejection/cancellation logs a CANCELLED record with no sensor result. Idle ESC or **Q** exits. **R** starts a new trial and cancels an unconfirmed pending sample. Only one sample can be active. Playback, seeking and tracking correction wait while the captured AFTER is under review; normal tracking corrections remain available outside that review.

Accepting AMBIGUOUS or NO_VISIBLE_CHANGE acknowledges the explicit sample without inventing its food or location: component/label remain UNKNOWN, coordinates are null, and the simulator uses its existing UNKNOWN/wildcard behavior. Manual override records RESEARCHER_CORRECTED and preserves the original automatic status and candidate evidence.

## State machine

```text
IDLE / COMPLETE / CANCELLED
  -- SPACE --> SAMPLING_STARTED
  -- later ENTER --> ANALYZING --> AWAITING_REVIEW
  -- Y --> COMPLETE

SAMPLING_STARTED / AWAITING_REVIEW -- ESC --> CANCELLED
AWAITING_REVIEW -- N --> CANCELLED
AWAITING_REVIEW -- M --> AWAITING_REVIEW (manual proposal)
```

An invalid or same-frame completion does not finalize the sample. Analysis errors return to SAMPLING_STARTED for retry. Detection status is separate from controller state and the legacy event lifecycle field `status` (`completed` or `cancelled`).

## Change detection and association

`BeforeAfterChangeDetector` compares each component only with its own stable ID and semantic label. Centroid and mask orientation provide a bounded rigid alignment; optional crop-local OpenCV ECC refines it when texture supports a better fit. Mask IoU and displacement bounds validate alignment. Missing, relabeled, empty, lost or uncertain endpoint tracks require review and yield AMBIGUOUS rather than silently assigning another food.

The current default, `sampling.association_strategy: owned_change_v2`, verifies proposed alignment against unchanged image coordinates and attributes changed pixels to their aligned BEFORE food footprint. Removed portions remain eligible outside the AFTER food mask; newly expanded neighbouring masks cannot duplicate those pixels as their own evidence. Gaussian smoothing, Lab color difference, intensity/chroma/edge evidence, morphology and minimum connected-component area remain in use. Existing change thresholds were not lowered. `legacy` is retained for exact offline baseline comparisons. See [current validation and replay commands](SAMPLE_ASSOCIATION_VALIDATION.md).

The controller keeps a bounded window of observed tracking frames. Up to `persistence_frames - 1` recent frames are compared with BEFORE, their local change maps aligned into final AFTER coordinates, and a configurable fraction of votes required. Final AFTER evidence is always required, so chopsticks absent from AFTER cannot themselves supply a final region. Live observations use matching RGB/masks and allow natural source-ID gaps; backwards/nonmonotonic observations reset history. Repeated source frames do not supply independent votes and old observations are excluded after `persistence_max_age_seconds` (default 1.5). Recorded-video seeking retains its discontinuity reset. With one AFTER endpoint metadata explicitly states `single AFTER endpoint only`.

Each ChangeRegion contains identity, label, centroid, bounding box, area, ranking score and persisted mask reference. Appearance scores remain changed-area fraction times mean color-change magnitude, not calibrated probabilities. A competitive runner-up normally yields AMBIGUOUS; an appearance leader with clearly dominant net area loss supported by removed, changed pixels can resolve the food association. Competing removals remain ambiguous. No qualifying region yields NO_VISIBLE_CHANGE. Missing/uncertain identities and multiple independently moved foods still block assignment.

Food and location confidence are separate. `FOOD_IDENTIFIED` stores the selected ID/label and sensor result with null coordinates/selected region when registration is unreliable, evidence is diffuse or more than `max_localized_fraction` (default 0.5) of a food's area/spatial extent changes. Low-IoU food identification additionally requires verified background ECC registration. `DETECTED` supplies a localized appearance-region estimate; it does not establish the exact utensil contact. Manual review can accept an identified food without inventing a location, or explicitly add/correct a point.

Manual override creates a small region around an actual researcher-selected AFTER pixel, clipped to the selected mask, with score zero and RESEARCHER_CORRECTED status. It is explicitly recorded as a manual proposal rather than visual evidence of sampling.

## SampleEvent and logs

The existing `SampleEvent` schema is extended additively. `to_dict()` retains legacy names and exposes these fields:

| Field | Meaning |
| --- | --- |
| `sample_id` | Trial-local sample number, including cancellations |
| `timestamp_start`, `timestamp_complete` | Source-video seconds; cancellation before AFTER has null completion time |
| `frame_index`, `after_frame_index` | BEFORE and AFTER zero-based source frame indices |
| `component_id`, `semantic_label` | Existing stable ID/label, or UNKNOWN |
| `sample_x`, `sample_y` | Selected AFTER tracking-view pixel; null if unassigned |
| `coordinate_frame` | `after_tracking_view`; x right, y down |
| `normalized_frame_xy` | x/width, y/height in the captured AFTER view |
| `component_relative_xy`, `component_reference_bbox` | AFTER bbox-relative position when the marker lies inside that bbox |
| `change_region` | Selected serializable ChangeRegion, or null |
| `detection_status` | DETECTED, FOOD_IDENTIFIED, AMBIGUOUS, NO_VISIBLE_CHANGE, CANCELLED or RESEARCHER_CORRECTED |
| `researcher_confirmed`, `researcher_corrected`, `review_decision` | Acceptance/correction audit |
| `sensor_result` | Existing simulated NEGATIVE/POSITIVE/INVALID result; null for cancellation |
| `comparison_metadata` | Original automatic status, all candidate regions/scores, alignment/persistence evidence and warnings |
| `before_frame_reference`, `after_frame_reference`, `changed_region_mask_reference` | Trial-relative evidence paths |

Legacy aliases `food_component_id`, `food_component_label`, `x`, `y`, `timestamp` and `after_timestamp` remain available. `timestamp` denotes START even though the spatial marker belongs to AFTER. A marker uses an actual changed pixel nearest the region centroid; a manual marker retains the exact clicked pixel. Removed-pixel regions can lie outside the AFTER component bbox, in which case component-relative coordinates are null. Historical markers/change overlays appear only on their captured AFTER frame; they are not moved onto future food.

`TrialLogger` writes atomic `trial.json` and `samples.csv` snapshots and appends lifecycle records to `events.jsonl`. The `tracked_sample_completed` record contains the existing `trial_id`, wall-clock time and full serialized `sample_event`. Rejections/cancellations use `tracked_sample_cancelled`. The existing session schema remains version 2, with additive `sampling_pipeline_schema_version: 1`. No participant or condition identifiers are invented. Mask arrays are PNG references rather than JSON arrays. No physical calibration is attempted.

The simulator is called only after acceptance, once for the accepted event. An in-process logging retry retains its already drawn result. It uses the existing configured sequences/random behavior unchanged. Event logging is not a transactional crash-recovery system across process termination.

## Reuse and separation

- `src/tracked_sampling.py`: optional controller, immutable endpoint copies, researcher review, final event/sensor attachment and debug output.
- `src/tracked_change.py`: classical local detector and association; no segmentation or tracking model calls.
- Existing `Frame`, `FoodComponent`, `SampleEvent`, `TrialLogger`, `ConfigurableSensorSimulator`, keyboard/mouse inputs and tracking timeline are reused.
- Existing `meal_analysis.clean_regions`, `meal_matching.align_states` (camera motion only), `meal_visualization.segmentation_overlay` and `sampling.component_at` are reused as helpers.
- Legacy `SampleController` draws a result at START and requires a location click; the old MealState controller segments endpoints anew. Those event semantics do not match this workflow, so both remain separate, unchanged alternatives.

## Known limitations

Rigid alignment and appearance thresholds cannot reliably resolve large viewpoint changes, deformation, changing lighting, occlusion or inaccurate tracking. A persistent hand/tool left in AFTER may produce false evidence. Tiny or visually unchanged samples may yield NO_VISIBLE_CHANGE. Background registration and mask geometry can fail; researcher review is required. Multi-food movement is deliberately conservative. There is no automatic motion-stop detection, cutting recognition, split/merge reasoning, newly exposed-food classification, allergen inference or physical calibration.

The six synthetic cases and model-free UI integration tests validate software behavior. They do not establish sample-location accuracy on real lunch manipulations. A clean AFTER frame and researcher's inspection of the saved debug image remain necessary before collecting study data.
