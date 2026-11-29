# Sample association update — 2026-11-27

The current live workflow uses [guided sample review](GUIDED_SAMPLE_REVIEW.md): the detector proposes a source, the researcher corrects CV failures before result release, and planned sensor FP/FN cases remain separate. Measurements below describe detector evidence; its algorithm is unchanged by the guided UI.

The live study now uses `owned_change_v2`. It improves food association using the existing RGB frames and CUTIE masks. It adds no segmentation, tracking model, optical flow or continuous action detector. CUTIE weights, internal resolution, memory settings and correction handling are unchanged.

The detector and measurements on this page retain their original scope. The subsequent [local ground-truth mode](LOCAL_GROUND_TRUTH.md) reuses these assignments but requires a usable point for local sensor truth; food-only assignments remain unresolved in that mode. Legacy whole-food result behavior remains available.

## What changed

1. **Synchronized live endpoints.** Sample analysis captures a completed tracking result's own RGB and masks, rather than combining the latest camera RGB with older masks. Button-time camera metadata is retained alongside `analysis_frame` and `analysis_rgb_mask_synchronized`. The participant's background remains live. Finishing requires a newer tracking result than BEFORE; paused tracking must resume first. Stale endpoints release an unassigned/uncertain result, never an automatic food association.
2. **Real temporal observations.** Live persistence uses distinct completed tracking results. Naturally skipped camera IDs no longer erase that window. Backward/nonmonotonic observations still reset it; old observations are excluded after 1.5 seconds. Repeated source frames do not count as independent votes.
3. **Verify proposed alignment.** Mask centroid/shape changes can arise from removal or mask jitter. The proposed component warp is checked against identity coordinates on the same image support with clipped appearance residuals. Identity wins only with a measurable improvement; real rigid movement still uses alignment. This prevents unchanged pixels plus changing masks from becoming a false sample.
4. **Attribute pixels to their BEFORE owner.** Change evidence is restricted to the aligned BEFORE food footprint. A neighbouring AFTER mask expanding into exposed plate no longer receives duplicate evidence for the original food's removal. Removed pixels remain eligible even when outside the AFTER mask.
5. **Use corroborating removal evidence.** When appearance scores compete, the leading appearance candidate can be identified if it also has clearly dominant net area loss supported by changed, removed pixels. The existing minimum-area and ambiguity-ratio thresholds are reused. Area loss and appearance must satisfy the available temporal vote requirement. Two competitive removals remain ambiguous. A single endpoint can support food identity through these two cues but does not receive a precise point through this disambiguation path.
6. **Separate food and location.** `FOOD_IDENTIFIED` carries the food ID/label and normal simulated result with null coordinates/region. Broad changes (over half of a component's area or spatial extent), fragmented evidence or unreliable registration cannot supply a precise marker. `DETECTED` supplies a localized appearance-region estimate, not a measured utensil contact. Missing, relabelled, lost or uncertain tracking identities still block assignment. A low-IoU candidate can supply food identity only with a clear appearance margin and verified background ECC registration; a common-mask-motion fallback is insufficient. It retains warnings and uncertain location.

`comparison_metadata` records the strategy, decision reason, food/location status, candidate scores and removal evidence, alignment validity, persistence and warnings. Participant B displays “location uncertain” separately from the simulated sensor result. A remains sensor-only. Optional researcher corrections still reuse the same measurement number and probability draw, and retain original evidence.

## Reproducible comparison

From the repository root:

```bash
.venv/bin/python -m tools.replay_sampling \
  --trial results/study/test/session_6c520383063a/trials/trial_001 \
  --include-controls \
  --controls-config benchmarks/sample_association_controls.yaml \
  --output results/sample_association_validation/captured

.venv/bin/python -m tools.replay_sampling \
  --trial results/study/test/session_6c520383063a/trials/trial_001 \
  --endpoint-source tracking --include-controls \
  --controls-config benchmarks/sample_association_controls.yaml \
  --output results/sample_association_validation/synchronized
```

The first command compares both detectors on exactly the saved endpoints and persistence frames used originally. The legacy strategy reproduces the logged original scores/statuses. The second uses the separately saved tracking-source RGB that owns each endpoint mask. Historical live window captures lack exact mask-source metadata, so that run explicitly excludes them; it does not pretend they are synchronized observations. Future live sessions save coherent observations directly.

Both runs read existing predictions. They do not call a model/sensor or edit a study trial. JSON records input hashes, settings, source provenance and detector hash. Control-video hashes must match the completed prediction cache; there is no inference fallback. Paths in the control YAML resolve relative to that file and contain no private absolute paths.

Each output directory contains:

- `report.json`: all decisions, candidates, alignment/persistence details, labels used only for evaluation, hashes and aggregate counts.
- `summary.csv`: one row per case and strategy, including event processing time.
- `<case>_<strategy>.jpg`: annotated BEFORE/AFTER evidence.
- `comparison.jpg`: old/new sample evidence side by side.

## Results

The development labels come from the stored researcher-confirmed/corrected samples and the user's description: Kimchi, Rice, Water Spinach. Sensor outcomes and correction coordinates are not detector inputs.

| Real sample | Original automatic assignment | Updated saved-endpoint replay | Updated synchronized-endpoint replay |
| --- | --- | --- | --- |
| Kimchi | Kimchi | Kimchi; location uncertain | Kimchi; location uncertain |
| Rice | Unassigned / AMBIGUOUS | Rice; location estimated | Rice; location uncertain (one coherent AFTER observation) |
| Water Spinach | Unassigned / AMBIGUOUS | Water Spinach; location uncertain | Water Spinach; location uncertain |

Released correct food assignments increased from **1/3 to 3/3**, with no wrong food assignments in these three cases. The original top-ranked appearance candidate was already correct in all three: the gain is less unnecessary abstention and more reliable evidence attribution, not a new food-recognition model. This is a comparison on development examples, not a held-out accuracy estimate. The manual Rice point is not used to claim localization accuracy.

The saved-endpoint run includes **14 negative controls**: three short real post-event intervals, three identical-endpoint controls and eight intervals from a separate recording's static-food segment (frames 0–119 of `lunch_IMG_2807/input_960.mp4`). That segment was visually reviewed: handheld camera motion, no food interaction. The original detector assigned Rice in interval 105–119; the update abstained. False food associations were **1/14 originally, 0/14 after the update**. These intervals share recordings and are not 14 independent trials. The synchronized run includes three identical controls plus those eight independent-recording intervals; the historical unsynchronized short intervals are excluded.

Additional deterministic regressions cover two actual removals, neighbour-mask expansion, mask-area jitter with unchanged/noisy RGB, exposure shifts, translation/rotation without sampling, transient final-frame occlusion, two-food appearance changes, missing/uncertain identities, old/duplicate observations, synchronized live captures, stale endpoints and automatic food-only result release. The browser check exercises actual detector output with food identity, an uncertain location, no marker, no researcher gate and an enabled next sample.

Final regression command: `RUN_RESEARCHER_BROWSER_TESTS=1 .venv/bin/python -m pytest -q` — **312 passed in 118.10 seconds**, including the optional Chrome checks. The legacy saved-endpoint status and candidate scores were also checked against the original `tracked_sample_analyzed` records (score tolerance 1e-9). Source hashes confirmed that the live CUTIE adapter, tracking worker, CUTIE/SAM2 backend implementation, tracking source and sensor simulator were unchanged. Importing the offline replay does not import Torch.

## Limits and next validation

Appearance change and net mask loss do not prove that a bite was taken. A hand/tool left in AFTER, nonrigid rearrangement, sustained occlusion, severe lighting changes or tracking errors can still produce misleading evidence. Keep AFTER clean. Tiny or visually unchanged samples can still be unassigned. Releasing a food label with uncertain location deliberately avoids presenting an invented precise point.

The latest raw MP4 was still being written during this task. Its already persisted sample RGB/masks were usable; the recording and running study server were left running. No additional CUTIE inference was needed. A fresh mounted-camera session remains the next live check.

Before treating recognition as study-ready, collect a separate labelled set of repeated per-food actions plus no-sample/manipulation/occlusion controls, freeze these settings and evaluate on held-out actions. Positive generalization and precise sample-location accuracy remain unestablished.
