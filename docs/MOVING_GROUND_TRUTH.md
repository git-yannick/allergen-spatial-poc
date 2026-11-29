# Moving food-subregion ground truth

The guided webcam study now defaults to **Food regions · moving**. One semantic food, such as Tofu, still has one CUTIE ID, one food label and one participant legend entry. Its disconnected mask regions receive stable, private subregion IDs. Simulated contamination attaches to a chosen subregion instead of a fixed image position.

The older fixed-image mode remains available explicitly in Advanced for reproducing earlier experiments; [Local ground truth](LOCAL_GROUND_TRUTH.md) documents that retained mode. New camera studies should use the moving mode.

## Researcher workflow

1. Define the meal, condition and sensor error plan; start the session.
2. Freeze the meal, Detect Food Components, edit any missing regions and Accept All. **Add region** still adds another piece to the same semantic food.
3. In Allergen location choose Clean trial or Contaminated trial. A clean trial has no contaminated subregions.
4. Choose Contaminated food. Select a visible Region in the dropdown, or use **Select region in image** and click that food piece. Trial-local names such as Tofu piece 2 are shown only in the researcher image. Technical IDs are in Advanced / Diagnostics.
5. The entire selected region is contaminated by default. **Mark smaller area · optional** restricts it to a polygon within that region.
6. Confirm ground truth, Start Tracking, open the assigned participant view and Begin Trial.

During tracking, the researcher sees **Ground truth attached to Tofu piece 2**, for example. If identity or shape becomes unreliable, **Allergen region tracking uncertain. Please review.** appears. Samples on that food remain unresolved rather than guessing where contamination went. Samples on another known food can still be negative.

Finish any active sample, select **Review region**, and inspect the exact frozen tracking image. Choose the correct visible region if necessary, then **Confirm region & resume**. This pauses/resumes the existing worker without resetting CUTIE, drawing new model masks, committing permanent memory or introducing new inference. A recovered-looking mask does not silently clear a previous warning. Reconfirm only when the physical region is identifiable; touching/merged pieces may need separation and a new review.

Ground-truth review changes subsequent observations. It does not rewrite already captured sample truth maps. Scenario-wide clean/contaminated changes still require a new trial.

## Identity and tracking method

`MaskSubregions` in `src/subregion_ground_truth.py` operates only on existing semantic masks:

- Split each semantic mask into connected regions of at least 20 tracking-view pixels. Tiny mask speckles are not treated as study pieces.
- Give each initial region an internal ID such as `component_03_region_002`; semantic `component_03 / Tofu` remains unchanged.
- Match consecutive observations by mutual-best centroid proximity, area and a small normalized binary-shape descriptor. Competing near-equal matches abstain instead of swapping identities.
- Detect likely split/merge involvement and compare current area, aspect and shape against the reviewed reference. Missing, ambiguously matched or strongly changed regions become UNCERTAIN/LOST.
- New/unmatched regions receive new IDs. A lost contaminated ID never silently migrates to a newly appearing region. A researcher can explicitly attach the truth to the observed region and confirm it.

The shape descriptor is a CPU geometry check, not another segmentation model or a change to CUTIE input resolution. There is no optical flow, RGB action model, 3D reconstruction, deformable registration or additional ML inference. Matching is independent for each semantic food, so chicken can never become a tofu subregion through this layer.

The matcher uses a bounded proximity gate, competing-match margin and conservative cumulative-shape checks. Its current area/reference gate is 0.70–1.35, aspect gate 0.60–1.67 and normalized-shape IoU minimum 0.60. A small unrelated new fragment does not automatically invalidate an unchanged large region; evidence of splitting/merging its own footprint does. Thresholds are heuristics, not calibrated probabilities.

## Attached area representation

```yaml
ground_truth:
  mode: subregion_2d
  coordinate_frame: subregion_relative
  contaminated_regions:
    - region_id: allergen_region_001
      component_id: component_03
      component_label: Tofu
      subregion_id: component_03_region_002
      local_polygon: null  # The whole currently visible subregion
```

A smaller area's `local_polygon` contains normalized coordinates in the selected region's bounding box. The polygon is projected into the current region and intersected with its current mask. Whole-region membership uses the exact current foreground, including holes; a stale polygon is never left at the old position. Small translation/size changes are supported; substantial shape changes require review.

New YAML-defined moving scenarios can start with `mode: subregion_2d`, `coordinate_frame: subregion_relative`, `confirmed: false` and `contaminated_regions: []`. The actual region is selected after reviewing the meal. Source templates never silently accept a previous meal's region identities.

## Samples and historical overrides

At BEFORE/AFTER capture, the existing sampler stores matching hidden ground-truth snapshots: source frame/time, subregion IDs and exact encoded masks, bindings, tracking status and current area definitions. It uses the same RGB/masks as the existing sample analysis. A bounded recent-state cache can provide the exact frame; a missing/mismatched state is unresolved, never substituted with a newer prediction.

Evaluation uses the final food, final position and inferred final subregion. A different food or different confidently identified subregion is negative. A matching contaminated subregion is positive when the position also passes any smaller-area restriction. A known point outside every current subregion is outside contamination; it cannot inherit a positive from an old image location. A missing/unreliable point or uncertain relevant region stays unresolved/INVALID. The usual scheduled/probabilistic FP/FN plan applies only after true state is available.

The default [guided sample review](GUIDED_SAMPLE_REVIEW.md) automatically accepts reliable final assignments and requests review on uncertainty before sensor simulation. Change location uses captured BEFORE RGB/masks/truth, allowing a removed piece to be selected. Completed-sample Override in Advanced reuses that recorded source; legacy events use AFTER. Position/food corrections infer the subregion from that captured state. The optional **Food region** selector supplies an explicit historical identity correction; click the matching region in that captured image afterwards. This can resolve an uncertain historical identity without changing live bindings. Automatic and final subregion IDs remain separate. Measurement number, original error plan, probability draw, RNG state and sample count remain unchanged.

Reconfirming a live region after a merge can explicitly choose a new subregion ID. That change is logged and applies to later snapshots. Previous samples retain their original binding/geometry until an explicit sample correction; current image geometry is never used to reinterpret an old sample.

## Privacy, surface cues and logs

Participant A/B layout is unchanged. Neither view receives subregion IDs, hidden area definitions, tracking warnings or ground-truth masks. B retains normal semantic food masks and sample history; A has no spatial provenance. Researcher area overlays and region numbers are rendered separately, on the frozen review image only.

Possible surface changes remain independent. They do not change region bindings, move contamination, acknowledge an area or introduce an inside/outside-surface allergen model.

The previous JSON/CSV audit fields remain available. Added fields are:

```text
subregion_id                  # Alias of final_subregion_id
ground_truth_subregion_id
ground_truth_tracking_status
automatic_subregion_id
final_subregion_id
subregion_source
```

`comparison_metadata.ground_truth_snapshot` stores the final source map; `before_ground_truth_snapshot` preserves BEFORE evidence. The cropped mask runs preserve foreground holes. Automatic/final food and position, true/final sensor states, membership, correction history and simulation draws remain logged. Region review/setup changes and tracking warnings are researcher-only events. Reference and sample data remain under ignored `results/`, not Git.

## Reproducible validation

On 2026-11-29, the full suite passed **376 tests**, including the optional browser checks. Documentation links and `git diff --check` also passed.

```bash
RUN_RESEARCHER_BROWSER_TESTS=1 .venv/bin/python -m pytest -q

# Portable controlled moving-mask checks, no ML.
.venv/bin/python -m tools.validate_moving_ground_truth

# Existing real recording plus matching CUTIE predictions; no inference fallback.
.venv/bin/python -m tools.validate_moving_ground_truth \
  --pipeline results/cutie_cross_video/IMG_3013/full-pipeline/rep_01/pipeline \
  --video /path/to/IMG_3013.MOV \
  --start 270 --moved 277 --end 285 --component component_04 --region 2 \
  --output results/moving_ground_truth_validation/real_video
```

The recorded RGB source hash must match the existing cache. Local recordings and predictions are not included in a clone. The tool checks that no ML runtime was imported and never reruns CUTIE or another model.

The reviewed IMG_3013 replay contains multiple disconnected tofu regions under the same food ID. Region 2 retains its ID across frames 270–277, moving about 12.42 tracking-view pixels. Clean tofu and rice probes are negative, an initial contaminated probe is positive, the old-only location becomes negative and a new-region probe is positive. Later mask alteration produces uncertainty at frames 280–285; an explicit confirmation restores a usable binding. A historical override reuses its original measurement/draw. Probe points come from old-only/new-only mask pixels, not observed sensor contacts. Motion includes camera/appearance changes.

The browser regression uses synthetic camera input with the real UI and a test tracker: click-to-select, stable moving IDs, old/new sample results, partial occlusion/reappearance, persistent warning, explicit review/resume, historical subregion correction and A/B privacy. It verifies that review performs no CUTIE permanent correction. Screenshots are in `results/moving_ground_truth_validation/browser/`.

These are technical replay/fixture checks. They do not constitute a newly performed live-food pilot, a physical contamination measurement, or a general identity/localization accuracy estimate. The real recording shows spoon manipulation near the selected tofu group; controlled tests explicitly cover partial occlusion/reappearance of the bound region. The full physical protocol with a deliberately moved and occluded contaminated piece remains to be run.

## Known limits

- Only disconnected mask regions can be individually identified. Touching physical pieces inside one connected mask are one region until separated/reviewed.
- Identical pieces exchanging positions between observations can be visually unobservable to this mask-only matcher. Fast jumps, crossing trajectories, skipped camera frames and segmentation errors can defeat identity assignment; confidence gates are not a guarantee.
- Rotation, deformation, camera movement and partial visibility can make the bounding-box representation inaccurate. Large changes latch uncertainty and require review.
- Tiny fragments below 20 pixels are ignored as region identities, although the original semantic masks are retained.
- Ground truth is configured study truth. Accuracy depends on the accepted masks, correctly identified physical region and final sample association.

Next step: **Run the complete real-food pilot with moving multi-region food components.**
