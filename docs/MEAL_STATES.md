# Event-based meal-state analysis

This is an optional experimental recorded-video subsystem, separate from the current CUTIE webcam study. For the study application, use [Getting started](GETTING_STARTED.md).

**Experimental secondary subsystem.** The preferred continuous tracker is the [official SAM 2 video workflow](SAM2_TRACKING.md); the [project overview](PROJECT_OVERVIEW.md) is the authoritative architecture guide.

The general `src.app` entry point retains explicit sampling and independently segmented meal endpoints by default for compatibility. This is separate from `tools.track_food`, which defaults to SAM 2 and disables sampling in its review workflow. Optical flow is a legacy baseline / fallback, available for optional playback and the temporal benchmark; it does not supply the authoritative AFTER state.

## Run it

From the project directory, with the virtual environment activated:

```bash
python -m src.app --config configs/lunch_IMG_2807.yaml
python -m tools.test_meal_states --config configs/lunch_IMG_2807.yaml --events configs/lunch_events.yaml
python -m pytest -q
```

The interactive application starts in initial mask review. Accept with A. Pause on a stable BEFORE frame and press SPACE, with no click required. If this exact frame has no accepted/fresh MealState, the system segments it. The event remains pending with sensor result `PENDING`. Advance to a later clean AFTER frame and press ENTER. The system freshly detects and segments AFTER using the configured candidate labels, compares endpoints, infers a plausible origin or uncertainty, draws one simulated result, and makes AFTER current. Inference is synchronous and may pause the interface for seconds; there is no real-time guarantee.

The initial accepted state can be reused on that exact frame. Later SPACE captures can refresh a selected BEFORE frame: a stable state at a different frame is not assumed to have unchanged boundaries. Those refreshes are logged as MealStates, not inferred sampling events. Consecutive events can share the previous AFTER state when the next BEFORE is exactly that frame. Arbitrary explicit pairs remain independently captured endpoints; gaps are not silently declared unchanged.

A visual change, mouse click, playback, or model output never starts a sample. ENTER with no pending event creates nothing. Segmentation failure leaves a pending event available for retry and draws no sensor result.

## Explicit frame pairs only

`configs/lunch_events.yaml` uses the two example pairs supplied in the request:

```yaml
sample_events:
  - before_frame: 300
    after_frame: 360
  - before_frame: 500
    after_frame: 560
```

These indices are zero-based at the working video's 30 FPS. They were not automatically selected or certified as clean endpoints. Edit this file or create another with your own explicitly chosen pairs, then run:

```bash
python -m tools.test_meal_states \
  --config configs/lunch_IMG_2807.yaml \
  --events configs/my_sample_events.yaml \
  --output results/meal_states/my_pairs
```

The tool reads only listed BEFORE and AFTER frames, with no intermediate tracking, full-video scan, automatic event search, or nearby-frame inspection. Even initial video-source geometry validation is deferred until the first requested endpoint, avoiding an extra frame-zero read. A video decoder can internally seek/decode keyframe preroll; those frames are never analyzed. Matching semantic prediction caches are reused through the existing `HeadlessInference`, and model weights are loaded once on cache misses. Propagated tracking masks are never used as segmentation caches. No training, downloads of new datasets, or model-stack replacement is introduced.

There is no automatic limit on the number of explicitly listed pairs for later user-run tests. Development validation used only the two pairs above: exactly four real-video endpoint predictions.

Default outputs:

```text
results/meal_states/lunch_IMG_2807/
  summary.json                    # exact requested/analyzed indices and inference/cache records
  event_001/                      # event_002 has the same layout
    before.jpg
    after.jpg
    before_segmentation.png
    after_segmentation.png
    matched_components.png
    changed_region.png           # binary, AFTER coordinates
    change_overlay.png
    removed_region.png
    newly_visible_region.png
    origin_before.png            # selected historical origin, BEFORE coordinates
    origin_aligned_after.png
    origin_candidates/           # each alternative in historical BEFORE and aligned AFTER coordinates
    before_masks/
    after_masks/
    summary.json
  trials/trial_001/
    trial.json
    samples.csv
    events.jsonl
    meal_states/meal_state_000/
      state.json
      frame.png
      component_01.png
```

Event summaries include full before/after component records, matches and unmatched IDs, geometry changes, changed-component and origin candidates, ECC status/matrix, change score, uncertainty/reasons, and the completed SampleEvent. Mask paths inside the event's state records are relative to that event directory. SampleEvent references point into the separately recorded trial directory. Every launch creates a new trial; event preview directories use the chosen output path and may be regenerated. Use a distinct `--output` to preserve a prior preview set.

## Optional visualization video

Render already completed event exports over the unannotated RGB video named by the application config:

```bash
python -m tools.render_meal_state_video \
  --config configs/lunch_IMG_2807.yaml \
  --events configs/lunch_events.yaml
```

Default output: `results/meal_states/lunch_IMG_2807/event_based_tracking.mp4`. A sibling `event_based_tracking.render.json` records frame count/FPS/geometry, snapshot intervals, existing sample results, checked endpoint fingerprints, and explicit false values for inference, optical flow, alignment, metric recomputation, and sensor generation.

For custom results/output or highlight duration:

```bash
python -m tools.render_meal_state_video \
  --config configs/lunch_IMG_2807.yaml \
  --events configs/lunch_events.yaml \
  --results-dir results/meal_states/lunch_IMG_2807 \
  --output results/lunch_event_based.mp4 \
  --highlight-seconds 1.5
```

The renderer uses the first saved BEFORE as displayed Meal State 0, then switches only to confirmed AFTER states. It holds the prior confirmed state during manipulation/pending events. Later BEFORE refreshes are retained in the analysis history and do not create additional video-state switches. Display state numbers are sequential; the persisted MealState ID is shown separately because refreshes may create gaps in stored IDs.

For the existing lunch run:

- Frames 0–299: source background only, awaiting the first saved state.
- Frames 300–359: displayed Meal State 0 (`meal_state_000`).
- Frames 360–559: displayed Meal State 1 (`meal_state_001`), including during Sample 2's pending interval.
- Frames 560–862: displayed Meal State 2 (`meal_state_003`).

The first state is never projected backward onto earlier footage. Masks, contours, labels, and optional changed-region highlights remain at their saved image coordinates; neither foreground nor background is motion-tracked. Camera/food movement can make a held mask visibly misaligned between endpoints. The header explicitly labels this as a HELD SNAPSHOT, which visualizes saved state rather than establishing intermediate tracking accuracy.

Colors follow semantic labels consistently across states; component IDs remain local to each stored state. The movie shows component uncertainty markers, overall UNCERTAIN, saved origin status such as AMBIGUOUS, pending/confirmed Sample IDs, and existing simulated sensor results only after confirmation. A timeline marks sample confirmations. It never copies historical sample x/y markers onto current or split food. Changed-region masks appear in magenta for 1.5 seconds after each confirmation, ending earlier if another confirmation replaces the state; `--highlight-seconds 0` disables that overlay.

Only the original RGB content from the configured video is decoded as background. For the lunch config this is the existing unannotated 540×960 working copy, with all 863 frames at 30 FPS. Rendering performs no segmentation, model loading, continuous flow, endpoint registration, action classification, event discovery, or new sensor simulation. It reads saved state masks and event results, even if model weights/global semantic caches are unavailable. Existing endpoint image fingerprints are checked against the corresponding RGB frames to prevent using a different video. No intermediate-frame analysis is introduced by this check.

Saved chronological, nonoverlapping pairs must match the supplied events file. Missing states/masks, incomplete events, differing endpoint fingerprints/timestamps, or incompatible geometry fail explicitly; the renderer does not recover missing data by invoking models or guessing states. It currently reads the paired exports from `tools.test_meal_states`; direct replay from an arbitrary interactive trial without those exports is not implemented.

OpenCV `mp4v` encoding uses source FPS and even output dimensions. Header/timeline bands are outside the source image. Every output frame is decoded and validated before the final MP4 is published. The lunch output was also checked with native macOS AVFoundation. No new dependency or GUI is added.

## Representation and matching

`MealState` stores `meal_state_id`, source frame index/time, RGB reference, segmentation provenance, and copied components. Each component serializes its state-local ID, label, mask reference, exclusive-end bounding box, centroid, area, confidence, uncertainty, provenance, and reason. IDs from two fresh model runs are not assumed to identify the same object. Historical state images/masks are saved independently of live playback/edit buffers.

Background OpenCV ECC estimates a small Euclidean camera transform (translation and rotation), mapping BEFORE into AFTER coordinates. The food-mask union, a margin, and image borders are excluded from registration. Low correlation, implausible motion/rotation, insufficient texture, or OpenCV failure yields identity fallback with `alignment.status: failed`; raw differences remain visible but origin is uncertain. ECC success is a registration diagnostic, not proof of perfect alignment. Zoom, parallax, or scene changes can still leave broad residual differences.

Matching first requires an equal normalized semantic label (case/whitespace/underscores only). Candidate evidence includes mask IoU, directional mask coverage, centroid distance normalized by image diagonal, bounding-box IoU, and relative area. Connected overlap groups become:

- `one_to_one` when geometric support is sufficient;
- `one_to_many` for a BEFORE region substantially covered by distinct, nonoverlapping AFTER pieces of the same label;
- `many_to_one` for the symmetric merge case;
- `ambiguous` for duplicate/overlapping proposals, many-to-many groups, or otherwise competitive evidence.

Remaining same-label nearby components can receive a tentative proximity match using centroid, relative area, and bounding-box evidence. Competitive alternatives remain grouped as ambiguous; proximity-only matches are uncertain. Unmatched BEFORE and AFTER IDs are retained explicitly. Matching does not use equality of model-generated IDs to force correspondence. It represents possible semantic splits/merges, not verified physical object lineage.

## Change and plausible sample origin

After alignment, the analyzer combines thresholded blurred RGB difference, per-label semantic-mask differences, and matched component geometry differences. It restricts evaluation to the union of endpoint food masks plus the configured margin and valid warped image pixels, and removes small connected regions. `change_score` is changed pixels divided by evaluated region pixels. It is an engineering diagnostic, not recognition accuracy or probability that a sample was taken.

Changed-component records report localized changed coverage, removed pixels, matched AFTER candidates, and neutral terms: VISUAL CHANGE, REMOVED REGION, NEWLY VISIBLE REGION, GEOMETRY CHANGED. These describe endpoint evidence. A missing semantic mask may be a detection failure; a visual disappearance does not establish an action or expose molecular content.

For each substantially changed BEFORE component, plausible origin is its removed semantic region when available, otherwise changed pixels that belonged to its BEFORE mask. AFTER matches help define the comparison and retain identity ambiguity. AFTER-only newly visible food is not assigned as an origin. Origin masks are mapped back into the historical BEFORE coordinate system; the aligned AFTER reference is stored separately.

Exactly one supported candidate can be INFERRED if alignment, segmentation, and correspondence are sufficiently unambiguous. Multiple substantially changed BEFORE candidates yield AMBIGUOUS with all candidates and no selected origin mask. No meaningful localized evidence yields UNKNOWN. A single candidate with alignment/segmentation/matching uncertainty yields UNCERTAIN, retaining its plausible label but making that uncertainty explicit. Empty endpoint segmentation cannot confidently establish removal. Support confidence is a heuristic based on localized change/removal fractions, not a calibrated probability.

Splits/merges retain grouped semantic correspondences and mark historical region transfer uncertain. An old sample marker is never copied to both pieces, and no marker is projected onto subsequent states. Mouse markers appear only on their exact historical BEFORE frame. The system does not establish which surviving piece carries a previously sampled region.

## Uncertainty and manual review

`SampleEvent` adds `meal_state_before`, `meal_state_after`, historical and aligned origin-mask references, `origin_confidence`, `ambiguity_state`, candidates, and `origin_method`. Status values are INFERRED, UNCERTAIN, AMBIGUOUS, UNKNOWN, and explicit MANUAL fallback. Detailed uncertainty reasons remain in comparison metadata and event summaries. The original fields and CSV columns are retained, with new state/origin columns appended; trial schema is version 2.

The optional click captured before SPACE is a historical debug/fallback reference. F can explicitly assign the last uncertain completed event to the uniquely containing BEFORE component at that saved click. Overlapping/no-hit membership stays unresolved. This operation logs MANUAL, does not redraw a sensor result, does not claim automatic origin confidence, and does not establish an AFTER correspondence. A later current-screen click cannot overwrite the historical reference. Events without a saved BEFORE click require inspecting their exported states rather than guessing a fallback.

The sensor remains independent of RGB/masks/change scores. A successful confirmation draws once. Only INFERRED origin selects the corresponding label-specific sequence; other statuses use UNKNOWN/the configured wildcard. Pending or aborted events have no completed simulated reading. Results never assert allergen safety, and no sample-position or stopping recommendation is generated.

Review is still required for wrong/overlapping semantic detections, unclean endpoints with hands/tools, uncertain ECC, lighting changes, moved/split food, and all ambiguous or unknown origins. ENTER is the operator's clean-frame confirmation; the program does not verify that manipulation has stopped. Initial mask review is preserved. Fresh AFTER proposals are not silently replaced with old manually edited playback masks. Full post-segmentation interactive correction and automatic re-analysis of completed historical events remain unsupported; inspect event exports or use the explicit manual origin fallback.

## Compatibility and configuration

`meal_states.enabled: true` is the default. `meal_states.playback_tracking: false` avoids processing intermediate frames during seeks/playback; set it true for optional flow overlays. Even then ENTER resegments AFTER. The unchanged tracker and temporal benchmark remain available.

Set `meal_states.enabled: false` to reproduce the original click/flow-based workflow (including its SPACE-time sensor draw and manual before/after mask correction). Existing regression tests exercise that explicit legacy configuration; focused new tests exercise the new default UI and event controller. `--manual` opens polygon review but cannot provide fresh model detections at AFTER; use legacy mode for fully manual old-style comparisons. A missing model does not cause silent reuse of tracked masks in event mode.

New `meal_states` settings configure ECC limits/correlation, geometric matching coverage and ambiguity margin, and global/component change thresholds. Existing `change_detection` settings supply RGB threshold, blur, region area, and margin. `meal_states.align` controls the endpoint ECC independently of the legacy comparison's `change_detection.align`. The model configuration, candidate labels, sensor settings, and existing benchmark configuration retain their roles.

Unsupported: automatic sample/event discovery, exhaustive endpoint selection, action classification, persistent physical identity through arbitrary splits/merges, 3D reconstruction, robust scale/parallax/deformation registration, automated hand-free-frame verification, calibrated origin probabilities, visual allergen inference, and reopening/revising completed interactive trials. No custom ML training is introduced.

## Implementation handoff

Added:

- `src/meal_matching.py`: ECC, geometry evidence, conservative match groups.
- `src/meal_analysis.py`: change regions, candidates, plausible-origin/uncertainty decisions.
- `src/meal_sampling.py`: explicit pending/completed lifecycle and fresh endpoint states.
- `src/meal_visualization.py`: event images, masks, match visualization, JSON exports.
- `src/meal_validation.py`: strict pair parsing and endpoint-only validation orchestration.
- `tools/test_meal_states.py`, `configs/lunch_events.yaml`, `tests/test_meal_states.py`, and this document.
- Optional visualization: `src/meal_video.py`, `tools/render_meal_state_video.py`, and `tests/test_meal_video.py`.

Modified:

- `src/models.py`: geometry properties, MealState serialization, SampleEvent extensions.
- `src/config.py`: event-mode defaults and validation.
- `src/app.py`: reuse the segmenter, event controller, endpoint UI flow and optional playback tracking.
- `src/data_logger.py`: state artifacts, schema 2, additional CSV columns.
- `src/ui.py`: state-scoped historical markers and optional positions.
- `src/sampling.py`: clearing an optional current mouse position; original controller retained.
- `src/video_source.py`: optional deferred initial frame read for endpoint validation.
- `src/segmentation.py`: selected-frame synthetic fixture adapter; real model implementation unchanged.
- `src/mask_editor.py`: avoid ID collisions when fresh detections contain additional component IDs.
- `src/demo.py`: exercise fresh endpoints in the new mode and retain the legacy scripted correction.
- `tests/test_ui.py`: explicitly retain original-mode regression coverage.
- `configs/lunch_IMG_2807.yaml`: explicitly select event-based, endpoint-only playback defaults.
- `README.md`: current commands and interaction, with legacy behavior labeled.

`src/tracking.py`, `src/change_detection.py`, benchmark metrics, temporal evaluation, model checkpoints, and trained weights were not changed.
