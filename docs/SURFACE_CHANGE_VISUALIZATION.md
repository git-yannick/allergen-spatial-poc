# Optional surface appearance visualization

The researcher can enable neutral hatching for a **possible visible surface change inside a tracked food component**. Participant B has a legend beside the image for food colors, numbered green/red/yellow measurement markers and the hatching. On narrow screens the legend moves below the image.

The annotation describes a visible change. It does not classify cutting, detect an allergen, indicate sampling coverage or recommend another test. Samples and sensor results do not acknowledge, clear or recolor a surface cue.

## Operator workflow

Start the existing application from the repository root:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m tools.run_experiment \
  --config configs/study_live_meal.yaml --mode webcam --record-camera
```

The template defaults to `surface_changes_enabled: false`. In researcher setup, **Show possible surface changes** sets the initial value for the session's trials. After creating a session, the same switch is available in the normal researcher panel during preparation and sampling. A change there applies to the current trial; subsequent trials start from the original setup value.

Accept the food masks and enable observation while the meal is still. The researcher sees **Establishing a stable appearance reference…**, followed by **Observing surface appearance**. Changes that occurred before this reference cannot be detected retrospectively. The reference requires three stable observations spanning at least one second. This adds no participant confirmation or sampling gate.

Turning off hides the cue and its legend key immediately. Turning on establishes a fresh reference. Reviewed mask corrections, camera unavailability and backwards timelines reset observation rather than reusing an invalid reference. Historical evidence remains on disk. Capture, CUTIE and existing sampling controls continue during this process.

A retains its sensor-only presentation, including when observation is enabled internally. The fixed B link displays the same session with spatial information, as before. Researcher state and file paths remain private.

## Meaning of the legend

| Marking | Meaning |
| --- | --- |
| Colored food boundary/fill | Stable food identity, with its configured label |
| Green numbered circle | Negative simulated result for that sample |
| Red numbered circle | Positive simulated result for that sample |
| Yellow numbered circle | Invalid/uncertain simulated result |
| Neutral hatching and dashed outline | Possible visible surface change |

`n` in the legend represents a sample ID. Measurement-marker colors describe individual results, not the safety of a whole food region. Surface hatching has no sensor-result color, pulse, notification, progress count or testing instruction. Food labels are placed away from a hatched area when geometry allows.

## Implementation and safeguards

- `SurfaceChangeMonitor` runs classical CPU analysis on a **latest-only, single-slot queue**, at most twice per second. Its worker never calls or changes CUTIE, SAM, the sampling controller or sensor. It starts only when enabled. Exceptions hide the cue and appear in researcher diagnostics without pausing tracking.
- Inputs are existing **synchronized tracking RGB/mask pairs**, not the newer camera image combined with older masks. Analysis uses a maximum dimension of 320; masks are restored to full tracking-view coordinates for drawing.
- The detector reuses the existing bounded component registration. It requires validated overlap (IoU at least 0.75) and compares eroded common food interiors. Removed pixels outside the AFTER food mask are excluded.
- Component-wide Lab offsets compensate for uniform exposure/color changes. Local color/appearance evidence must pass minimum area and relative-area checks. Widespread changes exceeding 40% of a component are suppressed rather than presented as localized new surfaces.
- A local change must persist in reference coordinates across three observations spanning at least one second. IDs skipped by the slower tracker are acceptable; old/repeated observations cannot manufacture persistence. Long gaps clear the confirmation window.
- Preview rendering additionally checks observation age, current food-mask overlap and local RGB agreement. It suppresses stale, occluded or displaced hatching instead of projecting it onto an uncertain screen location. Frozen researcher mask/sample reviews do not receive live surface cues.

The detector and display do not consume sensor results. A cue remains while the changed appearance is visible and reliably mapped; it can disappear when the original appearance returns or evidence is unavailable. Its disappearance is not an indication that a region has been tested or cleared.

No tracking resolution, weights, memory settings, permanent corrections, sensor draws or existing sample-association thresholds were changed. Existing sample-marker coordinates and meanings are preserved.

## Audit data

The current trial's `experiment.surface_changes_enabled` is saved in `trial.json`. Setting transitions are recorded as `surface_visualization_changed` events and researcher `study_action / surface_visualization_setting` records, with previous/new values and timestamps. Observation resets identify their generation and reason.

Reference and confirmed-change events contain source frame IDs/timestamps, RGB references and component-snapshot kinds. Confirmations additionally retain the exact bounded temporal window's RGB/masks. Image/change-mask files are under:

```text
results/study/<participant>/<session>/trials/trial_###/
  surface_changes/generation_###/frame_########.png
  surface_changes/generation_###/change_####.png
  masks/surface_observation_*.png
  events.jsonl
  trial.json
```

Only reference/confirmation evidence is persisted, not every intermediate camera frame. Optional raw camera recording remains separate. Surface observations create no SampleEvent, sensor reading or sampling recommendation; existing sample CSV columns remain unchanged.

## Reproducible validation

```bash
RUN_RESEARCHER_BROWSER_TESTS=1 .venv/bin/python -m pytest -q

.venv/bin/python -m tools.validate_surface_changes \
  --controls-config benchmarks/sample_association_controls.yaml \
  --output results/surface_change_validation/offline
```

Without the optional control configuration, the offline command runs only portable synthetic fixtures. With it, it also checks the existing static-food segment of `IMG_2807` using matching cached CUTIE predictions; no new inference runs. All nine cases passed: the controlled local-color-change positive, transient changes, unchanged food, exposure, a local luminance shadow, camera translation, removal, uncertain tracking and the cached static-video control. JSON, timings and comparison PNGs are in the output directory.

Model-free Chrome checks exercise actual detection, the switch, the complete side legend, mobile layout, A's lack of spatial DOM/data, and sampling while a cue remains visible. The worker-isolation regression also completes a sample while surface processing is deliberately blocked. Screenshots in `results/surface_change_validation/participant_surface_legend.png` and `participant_legend_mobile.png` use controlled fixtures, not real cutting footage.

The full suite completed with **330 passed** (including optional Chrome tests). The complete legend was additionally checked to fit at 1280×800 without scrolling. Source hashes verified unchanged CUTIE adapters/workers, SAM2 backend, sample-association detector/controller and sensor simulator. The offline validation imports no Torch and performs no additional segmentation/tracking inference.

## Limits

The positive validation is a controlled appearance change. Real cutting/new-surface accuracy and mounted-camera performance still require labelled real footage. Sustained hands/tools, local reflections, sauce, nonrigid rearrangement and inaccurate masks can resemble changed surfaces. Similar-colored interiors, large viewpoint changes and major shape deformation can be missed. A missing cue says nothing about surface novelty, contamination or whether further sampling is needed.

## Independence from local ground truth

Researcher-selected [moving subregion areas](MOVING_GROUND_TRUTH.md) are a separate hidden 2D study model. Surface cues do not create, move or clear that map and never change a sample's configured true sensor state. Allergen-area setup adds no inner/outer-surface truth.
