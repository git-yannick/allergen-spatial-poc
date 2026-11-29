# Automatic sample acceptance with researcher fallback

The live template defaults to `sample_review_mode: assisted`. Take Sample and Finish Sample explicitly establish that a sample occurred. The existing `owned_change_v2` detector proposes its food/location. Clear assignments release a result without a researcher click. Uncertain assignments remain pending for the compact review card. CUTIE, detector scoring, model settings and tracking memory are unchanged; there is no additional ML inference.

## Normal workflow

1. The participant selects **Take Sample**, manipulates/removes food, then selects **Finish Sample**.
2. A qualified assignment proceeds through final truth and the existing FP/FN plan automatically. The researcher sees a quiet **Latest sample: Automatic assignment accepted** message.
3. If review is required, the participant stays in neutral **Processing...**. The researcher sees **Sample N needs review** and uses **Looks correct**, **Change food**, or **Change location**; optional **Cancel sample** remains available. If a point is known but its original piece identity is uncertain, the card shows the original reviewed image and an **Original sample area** selector. Match the physical source to area A/B/etc.; Looks correct remains disabled until truth resolves. Leave it pending if the source cannot be identified.
4. Researcher confirmation releases the result and enables the next sample.

Change food lists only the current meal's foods. It retains a plausible point and otherwise requires a new location. Change location uses a single click on captured BEFORE evidence, inferring the food/piece. A failed automatic location opens this fallback directly. No CV error is deliberately converted into a study sensor error; planned sensor FP/FN cases still apply after final assignment.

The setup form has no Target allergen input, and researcher display data omits that field. New standard sessions retain `target_allergen: unspecified` only for compatibility with the existing log/simulator schema; no named allergen is assigned. Historical records and explicit legacy configurations are preserved. Clean/contaminated region setup remains researcher-only.

## Automatic acceptance policy

All checks run once per explicit sample on existing outputs:

- The detector reports DETECTED with identified food and an ESTIMATED, uniquely owned point.
- No endpoint food is lost/uncertain; no blocking warning, unresolved condition, invalid localization or multiple independently moved foods remain.
- Existing food-candidate scores are unambiguous. When appearance candidates compete, the detector's existing unique removal-evidence rule must resolve them; its existing `ambiguity_ratio` is reused.
- In moving-region mode, the captured source has one reliable piece at the point. Overlap of existing change evidence with competing pieces must also have a unique dominant owner, using that same ambiguity ratio.
- The captured AFTER truth map is available and confirmed, with no active region-tracking warning, including for another contaminated food. Final source truth must resolve before any sensor draw.

Otherwise `assignment_status = NEEDS_REVIEW`. Review reasons are logged and available in Diagnostics. The researcher can correct the source or explicitly confirm a plausible proposal. Automatic acceptance is never retried on edited drafts; those require confirmation.

These are conservative consistency checks, not calibrated probabilities or proof of recognition accuracy. An incorrect but confident and geometrically consistent CV prediction can still pass. The researcher can correct completed samples in Advanced, using the original measurement/draw; a participant may already have seen that result. This remains a pilot-validation limitation.

## Removed food and evidence sources

Automatic points normally use their captured AFTER RGB/masks/truth. A removed pixel may lie outside the AFTER food mask. It can automatically retain its BEFORE owner only if the existing detector explicitly reports `identity_appearance_verified`, valid localization, and an identity transform: the pixel coordinates are verified unchanged. The point must uniquely belong to the selected BEFORE food, and all AFTER tracking/truth/ambiguity checks still apply. No new registration or coordinate transform is estimated. Nonidentity or unverified registration requires the researcher fallback.

This path records `automatic_before_owner_verified`, preserves the original AFTER proposal in `detector_assignment_after`, and logs the BEFORE source. It does not count as researcher correction. `automatic_position_evidence` and `assignment_evidence` distinguish the automatic and final source frames; the event's `coordinate_frame` is explicit.

Manual Change location always uses captured BEFORE RGB, masks and matching truth, since an extracted piece may be absent in AFTER. No later prediction is substituted. Historical corrections reopen the recorded source and replay the original measurement number/error plan/probability draw. Existing participant B evidence images use that source; current-view sample markers remain stored image coordinates rather than motion-extrapolated physical points.

Clicks outside every accepted food or in overlapping masks cannot establish a unique source. An uncertain captured piece identity requires an explicit match to the original reference in the normal card. Advanced retains expert identity selection when legacy reference evidence is unavailable. A new live binding can be reviewed before a later sample. Camera/capture and disk failures are separate from CV assignment failure; a detector exception itself enters the manual fallback.

Original reference RGB and region masks are captured at each ground-truth confirmation. RGB is archived at `ground_truth/references/revision_###/frame.png`; each sample snapshot keeps its own `reference_regions` and `reference_image_reference`. Later live reviews cannot substitute a new image for an older sample's reference. Original clean identities can be explicitly selected even after the live matcher has pruned them. Such a match affects only this sample and leaves the live tracking warning/binding unchanged. Partial-area polygons retain the existing bounding-box-relative interpretation; matching identity does not establish accurate surface registration after deformation.

## UI, names and privacy

Normal review actions remain **Looks correct**, **Change food**, **Change location**, and optional **Cancel sample**. Technical IDs, reject controls, explicit historical identity selection and post-completion overrides are under **Advanced / Diagnostics**. Legacy `guided` confirms every sample; legacy `automatic` releases uncertain results; `manual` retains the old expert flow. These modes support reproduction rather than the new live-study default.

The sample card shows the semantic food and marked point, without the live tracking-piece counter. A label such as `piece 8` counts generated mask identities, not physical pieces, so it is not displayed as a sample identity. The original-reference selector instead uses **Potato area A/B**, tied to that stored image, and identifies the marked area for the researcher. Existing setup area names remain available; raw tracking IDs/counters remain in Diagnostics and logs.

Participant layout is unchanged. A/B receive no automatic proposal, researcher provenance, private IDs, truth map, review reasons or CV confidence. While pending they show only neutral Processing alongside existing history. Only final result/food information allowed by the condition is published. Surface-change cues remain independent.

## Audit fields and sensor behavior

Automatic/final component, position and subregion fields remain in JSON/CSV. Added or extended audit fields include:

```text
assignment_source: automatic_accepted | researcher_confirmed |
                   food_corrected | location_corrected | fully_manual
researcher_intervention: true | false
review_required: true | false
assignment_status: NEEDS_REVIEW | ACCEPTED
assignment_evidence: before | after
automatic_position_evidence: before | after
identity_resolution: reference_match | expert_identity | null
```

`review_required` records the original policy decision, including after a later correction. A fully automatic result has `automatic_accepted`, `researcher_intervention=false`, `review_required=false`. An unchanged proposal confirmed in fallback has `researcher_confirmed` and both booleans true. `fully_manual` means food or reliable location was initially unavailable. Both food/location edit flags and original/final values remain available when several edits occur. Legacy guided records retain their earlier `automatic_confirmed` source spelling.

Capture, policy checks and draft edits consume no measurement/RNG draw. Automatic acceptance or final researcher confirmation creates one result after true state resolves. Scheduled/probabilistic FP/FN are applied at that point. Historical corrections replay that measurement/draw without advancing sample count, cursors or RNG. Original automatic acceptance remains visible through review decision/history even when a later correction updates final assignment_source.

## Validation

On 2026-11-29 the full regression passed **414 tests**, including optional Chrome checks. A final researcher-preview browser check also passed after switching the synthetic researcher view to semantic names only. Documentation links and `git diff --check` passed. The original CUTIE and `owned_change_v2` source files are unchanged.

```bash
RUN_RESEARCHER_BROWSER_TESTS=1 .venv/bin/python -m pytest -q

# Existing real pilot evidence; read only, no model inference.
.venv/bin/python -m tools.validate_assisted_sampling \
  --trial results/study/<participant>/<session>/trials/<trial> \
  --auto-sample 1 --uncertain-sample 3 --failure-sample 5 \
  --food potato --point 318 301 \
  --output results/assisted_sampling_validation/real_food
```

The unit/browser checks cover clear automatic release, food/position/piece/truth ambiguity, warning states, detector failure, verified BEFORE ownership, rejection of nonidentity registration, corrections, FP/FN, unchanged RNG, audit CSV and participant privacy. Browser meals contain Rice, Potato, Broccoli and Sprouts. Screenshots are under `results/assisted_sampling_validation/browser/`.

Real-food replay cases use the saved meal labelled `rice`, `brokoli`, `bamboo sprouts`, `potato`, without relabeling the recording:

| Case | Existing evidence | Outcome |
| --- | --- | --- |
| A | Sample 1, cached DETECTED rice source, verified unchanged BEFORE coordinates | Automatic acceptance; no intervention; NEGATIVE |
| B | Sample 3, cached FOOD_IDENTIFIED sprouts without precise position | Review/click fallback; NEGATIVE |
| C | Sample 5 RGB/masks with an injected incorrect food proposal | Change food; POSITIVE |
| D | Sample 5 RGB/masks with an injected incorrect location proposal and actual tracking uncertainty | Change location; POSITIVE |
| E | Sample 5, cached AMBIGUOUS potato removal | Manual click on the removed BEFORE area; POSITIVE |

`report.json`, review PNGs and separate replay-session JSON/CSV are written under the output directory. All contamination and researcher actions in this validation are scripted. Representative probe points do not establish observed utensil contact. This is not a new physical pilot, continuous identity validation from original initialization, or a recognition-accuracy estimate. Original recordings/logs are read only; generated evidence stays under ignored `results/`.

Earlier all-samples-confirmed implementation validation passed 389 full-suite tests plus a subsequent 38-test targeted regression. Those counts describe the retained guided mode's earlier update.

The lost-piece regression additionally reproduces a saved real sample with original contaminated ID 2 LOST and clicked current ID 8 TRACKING. The original accepted RGB/masks are checked against their recorded fingerprint. Confirmation is blocked until a scripted match to the original reference is chosen; measurement number advances from 3 to 4 exactly once. The original study remains read only, with no model inference. Reproduce on matching legacy initial-setup evidence using `python -m tools.validate_sample_reference --trial /path/to/trial --sample 4 --output results/sample_reference_validation/real_food`. This scripted match does not establish the actual physical source; the researcher must make that decision in the study.

## Researcher on another device

**NOT SUPPORTED over the local network.** `make_server` deliberately binds `127.0.0.1`, and the CLI exposes a port but no network-bind option. The printed `http://127.0.0.1:8765/researcher#<token>` URL works only on this laptop; replacing the hostname with its Wi-Fi address does not expose the service. Two browser windows/tabs on the same laptop remain supported. No LAN listener, tunnel or new network infrastructure was added for this optional feature.
