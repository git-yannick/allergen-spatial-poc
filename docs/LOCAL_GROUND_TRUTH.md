# Fixed local allergen ground truth — retained mode

The guided webcam study now defaults to [moving food-subregion ground truth](MOVING_GROUND_TRUTH.md). This page documents the retained **Fixed image areas · legacy** mode; select it explicitly in Advanced when reproducing the earlier fixed-area workflow. A semantic food component can contain multiple disconnected pieces while retaining one ID, one label and one CUTIE object channel. A hidden study area can cover only one of those pieces. Participant presentation remains unchanged.

For example, two separated tofu pieces are both `component_03 / Tofu`. Samples from piece A can be clean while samples from piece B are contaminated. Neither piece is exposed as a new participant food. Ground truth describes configured simulated contamination, not RGB allergen detection.

## Researcher workflow

1. Define the participant, condition, food names and simulated error behavior; start the session.
2. Prepare a clear frame and Detect Food Components.
3. Review all foods. **Add region** appends another polygon to the same food; it does not create another ID. The review list reports the number of separate areas. Accept All after finishing corrections.
4. In **Allergen location**, choose **Clean trial** or **Contaminated trial**.
5. For a contaminated trial, choose **Contaminated food**, select **Mark allergen area**, and click around the desired area in the frozen meal image. Save area finishes the drawing. Change area edits an existing area; Clear allergen area removes it. Add another area supports additional polygons if needed.
6. Select **Confirm ground truth**. **Ground truth ready** appears. A clean trial has no allergen areas and still needs confirmation.
7. Select **Start Tracking**, wait for Tracking active, open the assigned participant link and Begin Trial.

Ground truth locks when tracking starts. Food-mask edits before tracking invalidate confirmation; freezing another initial frame clears the old areas. Areas must overlap the selected reviewed food. A polygon may surround some plate pixels, but it applies only to samples assigned to that food, not to other foods inside the same polygon. Invalid/out-of-image or zero-area drawings are rejected.

The regular webcam form uses moving subregions. **Advanced / Diagnostics → Allergen setup → Fixed image areas · legacy** selects the fixed-area mode described here. **Advanced / Diagnostics → Allergen setup → Whole food · legacy setup** retains the previous per-food contamination checkboxes and behavior. Recorded-video/pilot fixtures remain compatible. For a YAML-defined local trial, add this to its scenario:

```yaml
ground_truth:
  mode: local_2d
  confirmed: false
  contaminated_regions: []
```

The researcher then defines and confirms that trial's actual area after mask review. A saved template does not silently accept a previous meal's ground truth.

## Geometry and fixed-position limitation

Areas use full tracking-view image coordinates, before ROI cropping. They are **fixed 2D image areas**, not persistent identities for individual physical pieces. CUTIE continues to track the combined semantic mask; it does not associate separate tofu-piece identities or transport contamination between them.

Keep camera pose and the relevant food locations fixed. If a contaminated piece moves outside its marked area, the area does not follow it; a later point outside is evaluated outside. This mode is not suitable for interpreting contamination as automatically carried by a relocated physical piece. Set up a new trial when geometry or the intended truth map changes. There is no new optical flow, tracking backend, motion registration or hidden truth propagation.

The reference RGB, dimensions, frame/time and image/mask fingerprint are recorded. Starting tracking requires confirmation against the same reviewed frame and masks. Polygon boundaries count as inside. Multiple polygons have distinct stable region IDs; changing an existing area keeps its ID.

## Sample evaluation and overrides

The existing sampler supplies the final semantic food and final point. Local truth requires an assigned food and a usable point. Missing/out-of-image or explicitly uncertain positions remain **UNRESOLVED**, return `INVALID`, and display the existing participant uncertainty result. They never select a random piece or silently fall back to whole-food truth. This also applies to clean local trials. The participant can continue; the researcher can later use Override to supply a location.

With a valid point:

```text
same semantic component AND point inside one of its allergen polygons
  → true sensor state POSITIVE
otherwise
  → true sensor state NEGATIVE

true sensor state → existing scheduled/probabilistic FP/FN plan → final result
```

Food-only association with no precise point can still receive its normal result in legacy whole-food mode; local mode deliberately requires location. The underlying appearance-change detector, its thresholds and CUTIE settings are unchanged.

Completed-sample Override uses the original captured AFTER image/masks. A position-only change can switch a tofu sample from clean to contaminated without changing its food ID. A food change also recalculates local truth. The original measurement number, error plan and probability draw are reused; RNG state and measurement counts do not advance. Automatic assignments and every correction remain separately recorded. An unresolved measurement also reserves its draw for later correction.

## Participant privacy and surface cues

Only researcher images receive the allergen-area overlay during initial setup. Participant A/B payloads and images receive neither polygons nor contamination IDs. Participant B retains the existing food masks, labels and result markers; A retains sensor-only presentation. No new participant control, contamination-colored food or sampling recommendation is added.

Possible surface changes remain separate. Surface observations never create, move, acknowledge or clear an allergen area and never affect local truth. There is no inside/outside-surface contamination model.

## Saved evidence and export

Each local trial stores `ground_truth.json`, `ground_truth_reference.png` and its resolved `scenario.ground_truth` in `trial.json`. Setup changes and confirmation revisions are appended to `events.jsonl`. These files remain under ignored session results, not Git.

Each area stores `region_id`, `component_id`, `component_label` and `polygon`. The complete map also records mode, confirmation, full-view dimensions and the reference fingerprint.

Tracked sample JSON and both sample CSV exports now expose these additional columns:

```text
semantic_component
automatic_component       final_component
automatic_position        final_position
ground_truth_component    ground_truth_region_id
sample_inside_contaminated_region
true_sensor_state         final_sensor_result
ground_truth_status
component_source          position_source
```

Component values include semantic ID/label; positions are full-view coordinates. A region ID is null for resolved clean samples, and membership/true state are null when unresolved. With several contaminated foods, a positive match identifies its component; an outside sample may have no single ground-truth owner. Existing column names remain available. Simulation metadata additionally preserves reason, classification, error plan, measurement number and probability draw. Original/final corrections remain in `comparison_metadata.correction_history`.

## Validation

```bash
RUN_RESEARCHER_BROWSER_TESTS=1 .venv/bin/python -m pytest -q

# Controlled fixture: Rice, Water spinach, two tofu pieces, Kimchi.
.venv/bin/python -m tools.validate_local_ground_truth

# Also verify disconnected pieces with the actual existing CUTIE MPS adapter.
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 \
  .venv/bin/python -m tools.validate_local_ground_truth --with-cutie \
  --output results/local_ground_truth_validation/cutie
```

The controlled example uses explicit researcher sample locations and checks Tofu A NEGATIVE, Tofu B POSITIVE, Rice NEGATIVE, and a position override that changes NEGATIVE to POSITIVE with the same measurement/draw. It exports CSVs, `report.json`, researcher/participant PNGs and, with CUTIE enabled, a two-frame real-MPS disconnected-mask check. It does not assess automatic sample localization or real-food accuracy.

The browser regression uses synthetic camera input, the real application and a test tracker. It exercises appending another tofu region, drawing/changing/clearing areas, confirming clean and contaminated truth, automatic result release, post-completion correction and A/B data isolation. Screenshots are under `results/local_ground_truth_validation/browser/`.

The actual CUTIE check retained both tofu regions as **one semantic ID** and **two disconnected output regions**, with four nonempty food IDs and CPU fallback disabled. Model settings, weights and permanent-memory behavior were reused. A complete independently reviewed real-food pilot remains the next validation step.

Validation on 2026-11-28: **361 tests passed**, including optional browser checks. After the final researcher-only layout adjustment, both the local-area browser scenario and the existing guided-workflow browser scenario passed again. The controlled example passed with NEGATIVE / POSITIVE / NEGATIVE and successful same-measurement correction. These are software/fixture checks, not a completed real-food pilot.
