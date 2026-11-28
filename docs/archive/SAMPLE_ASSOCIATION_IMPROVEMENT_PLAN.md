> **Historical research record.** Measurements and implementation statements below describe that recorded stage, not current installation instructions. Use [Getting started](../GETTING_STARTED.md) and [Project overview](../PROJECT_OVERVIEW.md) for the live CUTIE study. Referenced local results are not included in Git.

# Improve sample association after the participant UI update

This is the initial plan written after the participant UI update. A first detector improvement has now been implemented and replayed; see [current changes, commands, results and limits](../SAMPLE_ASSOCIATION_VALIDATION.md). The evidence and ordered plan below retain the original baseline context. CUTIE weights/settings remain unchanged; independent positive validation and better localization remain open work.

## What the current real-meal evidence shows

Source: `results/study/test/session_6c520383063a/trials/trial_001/events.jsonl`, original `tracked_sample_analyzed` events and captured BEFORE/AFTER/debug files. These are three observations, not a general accuracy benchmark.

| Event / intended food | Automatic top candidate | Closest competing score | Current decision and reason |
| --- | --- | --- | --- |
| 1 / Kimchi | Kimchi 0.2612 | Tofu 0.0377 | DETECTED; no warnings, clear margin |
| 2 / Rice | Rice 0.1318 | Tofu 0.1125; water spinach 0.1078 | AMBIGUOUS; competing regions exceed the existing 0.35 relative-score rule |
| 3 / Water spinach | Water spinach 0.6124 | Tofu 0.1574 | AMBIGUOUS; the target's alignment is invalid despite the strong ranking |

The spinach alignment used mask geometry, with mask IoU **0.5814**, below the configured minimum **0.60**. Its changed-region fraction was about **0.897**, which needs inspection for actual deformation versus residual alignment/appearance differences. The rice alignment was valid (IoU about 0.831); its issue is competing change evidence rather than a missing rice candidate. All three events had two persistence observations, so a single observation is not the explanation for this contrast.

The implementation currently turns any alignment/tracking warning into a global AMBIGUOUS decision. Component identification and precise sample-location reliability also share one acceptance path. Good tracking and a correct top food candidate therefore do not guarantee a released sample association. Causes of competing residuals, such as lighting, moved neighbors or registration effects, remain hypotheses until the saved pixels are inspected; the logs alone do not prove them.

## Ordered next steps

1. **Freeze a small labeled replay set.** Reuse the saved RGB endpoints, tracked masks, candidate maps and original automatic results. Label the intended food and actual sampled location independently of detector output. Add repeated rice, spinach and kimchi examples, plus unchanged-food, camera-motion, utensil/hand-occlusion and food-movement-without-sampling cases. Split by action/clip, not neighboring frames, to avoid train/test leakage. No new tracking inference is required for cached cases.
2. **Diagnose before tuning.** Compare raw versus aligned residuals inside each food, changed-mask extent, mask IoU, alignment method/rotation, competing food scores and the short temporal window. Check whether the captured AFTER image is clean. In particular, distinguish a real deforming spinach mask from a bad rigid registration, and identify why non-sampled foods produce rice-level scores. Record the precise rejection reason per candidate.
3. **Separate food and location confidence.** Evaluate whether a clearly dominant food can be associated while its exact sampled point remains uncertain. Keep uncertainty explicit; do not invent a centroid as the sampled location. Test candidate-local alignment/quality gating against the current global warning gate. A warning on an unrelated food should be evaluated separately from a warning on the candidate itself. The current spinach example needs the latter distinction and additional evidence, not an unconditional warning bypass.
4. **Run one controlled ablation at a time.** First improve endpoint selection/quality within the explicit sample event if poor AFTER frames are confirmed. Next test residual normalization and robust comparison support for stable food interiors. Then evaluate component-scale scoring and the ambiguity-margin policy on the replay set. Do not merely lower thresholds to make these three examples pass. Keep CUTIE fixed and avoid another segmentation model in this first iteration.
5. **Validate before adoption.** Report food top-1 accuracy before abstention, released-association accuracy, abstention/override rate, false associations on controls, location error/region coverage, processing latency and per-food breakdown. Compare candidate gating, endpoint handling and scoring variants on held-out actions. Keep an improvement only when it reduces overrides without increasing incorrect automatic associations. Preserve the original automatic result and every researcher correction.

The most useful next experiment is a cached replay comparing the existing joint acceptance rule with separate food-versus-location confidence, after verifying the endpoint/alignment diagnostics. It directly addresses the observed pattern: the intended food already ranks first in the three reported events, while rejection rules block two of them. This is a hypothesis to validate on more examples, not a claim that recognition is solved.

## Boundaries

The first iteration adds synchronized sample evidence, verified alignment, BEFORE-owned change support, corroborating removal evidence and separate food/location status. It adds no continuous resegmentation, tracking replacement, optical-flow layer or tracking frame skipping. Existing change thresholds were not lowered to make the examples pass. Unresolved food associations remain unassigned/uncertain and nonblocking; identified foods can have an explicitly uncertain location. Corrections retain their original measurement number/probability draw and audit trail.
