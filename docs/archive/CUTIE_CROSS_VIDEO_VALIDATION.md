> **Historical research record.** Measurements and implementation statements below describe that recorded stage, not current installation instructions. Use [Getting started](../GETTING_STARTED.md) and [Project overview](../PROJECT_OVERVIEW.md) for the live CUTIE study. Referenced local results are not included in Git.

# CUTIE cross-video validation

**CUTIE GENERALIZES SUFFICIENTLY**

BASE TRACKING RESULT: one full zero-intervention run for each held-out recording, after user-confirmed first-frame masks and semantic assignments. No tracker tuning or corrections were applied. IMG_2807 remains development data.

| Video | Objects | Model FPS | Pipeline FPS | Memory (RSS / MPS driver GB) | Overall Tracking | Corrections Needed |
|---|---:|---:|---:|---:|---|---|
| IMG_3032 | 3 | 5.004 | 4.133 | 0.956 / 2.282 | GOOD | None observed for component recovery |
| IMG_3013 | 5 | 4.226 | 3.386 | 1.133 / 3.150 | ACCEPTABLE | None observed for component recovery |
| IMG_2862 | 6 | 3.597 | 2.894 | 1.265 / 3.566 | ACCEPTABLE | None observed for component recovery |

Model FPS is isolated processing time measured within the same full-pipeline pass; no second model-only inference run was performed. Full-pipeline includes original 4K decode, preprocessing, CUTIE, mask conversion/restoration, existing mask/log writing and two-pass video export/validation. First-frame initialization and 20 warmup frames are excluded from steady FPS, but are processed, cached and included in quality assessment. Active processing time below includes setup, load, all tracked frames and export.

## Frozen implementation and methodology

The same official CUTIE-Small checkpoint/source, mixed float16/float32 MPS path, cap **288**, memory configuration, full-mask API, permanent-memory mechanism and coordinate restoration are reused. Runtime configuration and inference-source hashes are checked against the accepted B_288 run. Production defaults, experiment/sampling/sensor/Condition A/B/logging/UI/camera source are unchanged. No compile, alternative tracker, flow, skipping, dynamic ROI or mask-threshold change is introduced.

The old adapter enforced exactly four input masks. A validation-worker-only patch lifts that cardinality check for 3/5/6, retaining the same sorting and float32 full-channel stack into the unchanged official multi-object API. Four-object calls delegate to the original helper and the patch restores on exit. This required input adaptation changes no model or inference logic; it is tested separately.

Researcher acceptance: the user explicitly confirmed “Accept all three initialization states and these semantic groupings.” Each proposal mask and RGB/source identity was hashed before acceptance. The existing acceptance path supplies the reviewed initialization. SAM2-Tiny was used only to prepare these first-frame masks from explicit box/point prompts; food recognition was not evaluated. The pale sprouts are labelled “soybeans” as supplied/confirmed; tofu with sauce retains the existing canonical tracker label `tofu`.

Uniform RGB/mask samples every 15 frames, plus existing area/centroid/ID diagnostic transitions, guide visual inspection. Ratings judge actual visible-food masks, separated regions, drift/leakage, bridging, fragmentation, adjacent-food confusion and recovery. They are qualitative judgments, not ground-truth IoU. Out-of-frame absence is distinguished from failed tracking of visible food.

GOOD: close visible-food coverage with stable identity and no consequential drift. ACCEPTABLE: limited under/over-coverage or fragmentation while remaining usable and recovering without correction. POOR: persistent substantial loss/leakage, confusion, or failure to follow/recover visibly present food. This rubric and the easy/manipulation ranges were set before tracking.

## Inputs, geometry and performance

All originals remain unmodified H.264/30-FPS recordings. No working video copies were necessary. The existing 640-pixel source view preserves aspect ratio; there is no crop upscaling. Workspace setup uses the same 10% margin on each side, clipping to source bounds and expanding vertical edges to stride-16 boundaries. Every ROI remains fixed throughout its clip.

| Video | Duration / frames | Native → tracking W×H | Fixed ROI xywh / half-open xyxy | Actual unpadded → padded encoder W×H |
|---|---|---|---|---|
| IMG_3032 | 11.000s / 330 | 3840×2160 → 640×360 | [51, 0, 538, 360] / [51, 0, 589, 360] | 430×288 → 432×288 |
| IMG_3013 | 16.533s / 496 | 2160×3840 → 360×640 | [0, 80, 360, 544] / [0, 80, 360, 624] | 288×435 → 288×448 |
| IMG_2862 | 23.867s / 716 | 2160×3840 → 360×640 | [0, 0, 360, 640] / [0, 0, 360, 640] | 288×512 → 288×512 |

IMG_3032 is landscape; IMG_3013/IMG_2862 are portrait, with zero rotation metadata. IMG_2862 needs the full tracking canvas because of the late zoom; its B_10 expansion naturally clips to full frame. Geometry was set from RGB inspection before tracking, not from tracking outcomes. Final masks retain each full tracking-view shape.

| Video | Model load / first-state init s | Total active s | Measured frames | MPS live / driver MB | Swap in / out MiB | CPU fallback |
|---|---:|---:|---:|---:|---:|---:|
| IMG_3032 | 1.018 / 0.961 | 85.93 | 309 | 254.7 / 2282.1 | 0.12 / 0.00 | 0 |
| IMG_3013 | 0.751 / 0.791 | 153.48 | 475 | 259.3 / 3149.5 | 0.48 / 392.62 | 0 |
| IMG_2862 | 0.754 / 0.796 | 256.48 | 695 | 357.1 / 3565.8 | 4.94 / 368.31 | 0 |

RSS is process-lifetime peak; MPS live/driver are stage-boundary allocator samples, not guaranteed physical-memory peaks and not additive. Swap is system-wide whole-worker activity including load/warmup/export, not steady-frame or process attribution. GPU temperature/frequency and competing applications are uncontrolled. MPS-dependent timings use the existing benchmark synchronization; no synchronization was added to the application.

| Video | Easy source frames: model / pipeline FPS | Manipulation source frames: model / pipeline FPS |
|---|---:|---:|
| IMG_3032 | [0, 59]: 5.067 / 4.151 | [69, 276]: 4.999 / 4.133 |
| IMG_3013 | [0, 119]: 4.301 / 3.445 | [182, 495]: 4.192 / 3.362 |
| IMG_2862 | [0, 119]: 3.683 / 2.964 | [150, 715]: 3.578 / 2.879 |

## IMG_3032

**BASE TRACKING RESULT: GOOD**. No catastrophic failure observed. The worst sampled issue is coarse motion-blurred broccoli boundary coverage, not loss of its semantic identity.

| Component | Rating | Main issue |
|---|---|---|
| rice (`component_01`) | GOOD | Main rice mound remains well covered with a stable identity through camera movement and manipulation. Evidence frames: 30, 135, 240, 329. |
| tofu (`component_02`) | GOOD | Uniform sauced tofu pile remains covered and recovers from hand/tool occlusion. Binary-mask checks show the hand and chopstick cutouts are excluded, not foreground leakage. Evidence frames: 90, 150, 180, 210, 329. |
| broccoli (`component_03`) | ACCEPTABLE | Moving floret retains ID03 as a separate region. Fine stem/blurred-edge contours are coarse while it is being moved; the relocated piece eventually reaches the source-frame bottom edge. Evidence frames: 195, 225, 240, 254, 260, 300. |

RGB visibility/setup notes: Plate rim is clipped at image top/bottom; relocated broccoli reaches the lower source-frame edge. The three food categories remain represented.

Rice and tofu remain stable through the easy segment and handling. The broccoli floret is followed while lifted and remains separate from the original broccoli cluster.

When the moved floret reaches the image bottom, lost visibility belongs to the original recording, not to ROI clipping: the ROI retains the full image height.

Direct binary-mask inspection at frame 180 confirms hand and chopstick exclusions. Apparent outlines around them must not be counted as foreground leakage.

| Source frame | Component | Failure type | Observation |
|---:|---|---|---|
| 254 | broccoli / component_03 | minor boundary approximation | Moved floret remains a separately tracked region; fine stem and motion-blurred edges have a coarse contour. No persistent whole-region loss. |

Corrections needed (visual assessment): **None observed for component recovery**. Applied: **0**. No correction diagnostic was run and no CORRECTED RESULT substitutes for this base run.

[Annotated full video](../../results/cutie_cross_video/IMG_3032/full-pipeline/rep_01/pipeline/tracking.mp4) · [Worst observed RGB/mask still, frame 254](../../results/cutie_cross_video/IMG_3032/worst_observed.png)


## IMG_3013

**BASE TRACKING RESULT: ACCEPTABLE**. No catastrophic failure observed. Small detached rice fragments after scooping are less reliably covered than the main rice mound; mixed sauced-food interfaces are approximate.

| Component | Rating | Main issue |
|---|---|---|
| rice (`component_01`) | ACCEPTABLE | Main mound and larger redistributed portions remain tracked; some small detached rice-grain patches on the sauced plate are missed or only partly covered after scooping. Evidence frames: 210, 300, 345, 360, 495. |
| green vegetables (`component_02`) | GOOD | Green-vegetable region remains stable; no sustained takeover of the neighboring pale sprouts is observed. Evidence frames: 60, 210, 390, 495. |
| soybeans (`component_03`) | GOOD | Pale sprout cluster remains represented as ID03 and separate from the greens; individual thin-strand gaps are not pixel-perfect. Evidence frames: 60, 165, 300, 495. |
| tofu with sauce (`component_04`) | ACCEPTABLE | Moved tofu cubes retain their identity across the plate and over chicken. Sauced/near-touching fragments have coarse contours and locally ambiguous shared boundaries. Evidence frames: 225, 240, 258, 270, 398, 495. |
| sliced chicken (`component_05`) | ACCEPTABLE | Irregular chicken pile remains covered. Boundaries against redistributed tofu, sauce and small rice fragments are locally ambiguous; no sustained whole-pile identity switch observed. Evidence frames: 210, 270, 315, 420, 495. |

RGB visibility/setup notes: Rice/plate occasionally touches the source right edge; spoon and hand occlude and redistribute food. No complete semantic category visibly exits during the sampled overview.

Greens and the confirmed pale-sprout/soybean group remain spatially separate, without a sustained cross-object identity takeover.

High-contrast inspection of tofu/chicken masks at frames 225, 240, 258, 270, 285 and 315 shows lifted/moved tofu staying with ID04 over the chicken region. Some mixed-food boundary pixels remain visually ambiguous.

Binary inspection at frame 345 shows the spoon cutout excluded; this is not evidence of wholesale utensil adoption. Fine rice-fragment coverage is the supported limitation.

| Source frame | Component | Failure type | Observation |
|---:|---|---|---|
| 345 | rice / component_01 | partial fine-fragment under-coverage | Small detached white rice patches to the left of the main mound are not consistently included in ID01. The main mound remains tracked and the spoon is excluded. |

Corrections needed (visual assessment): **None observed for component recovery**. Applied: **0**. No correction diagnostic was run and no CORRECTED RESULT substitutes for this base run.

[Annotated full video](../../results/cutie_cross_video/IMG_3013/full-pipeline/rep_01/pipeline/tracking.mp4) · [Worst observed RGB/mask still, frame 345](../../results/cutie_cross_video/IMG_3013/worst_observed.png)


## IMG_2862

**BASE TRACKING RESULT: ACCEPTABLE**. No persistent visible-component loss or fried/sliced-chicken identity switch observed. Fine vegetable boundaries are coarse; brief tofu/fried-chicken empty masks match the late zoom taking them out of view.

| Component | Rating | Main issue |
|---|---|---|
| tofu (`component_01`) | GOOD | Tofu pile and lifted piece remain tracked. Five empty-mask frames (675–679) coincide with the food leaving the source view during the zoom; it reappears automatically without correction. Evidence frames: 180, 499, 630, 675, 680, 715. |
| rice (`component_02`) | GOOD | Main rice mound remains stable through occlusion and zoom; isolated grains and touching-food edges are less precise than the main region. Evidence frames: 150, 328, 499, 630, 715. |
| fried chicken (`component_03`) | GOOD | Lifted fried-chicken piece stays with ID03, distinct from sliced chicken ID06. The single empty frame 678 occurs at the source-view edge; recovery is automatic. Evidence frames: 270, 285, 300, 345, 678, 700, 715. |
| green vegetables (`component_04`) | ACCEPTABLE | Top broccoli, bottom leafy greens and relocated right-side broccoli remain under ID04. Fine branch/gap boundaries are coarser during handling; no persistent loss of a visible region was observed. Evidence frames: 420, 465, 499, 525, 660, 715. |
| kimchi (`component_05`) | GOOD | Irregular kimchi cluster remains covered through partial occlusion by the relocated broccoli and the zoom; no consequential fragmentation or persistent leakage observed. Evidence frames: 60, 300, 525, 677, 715. |
| sliced chicken (`component_06`) | GOOD | Upper-right sliced-chicken region remains stable and distinct from fried chicken, including close zoom and reappearance. Evidence frames: 60, 285, 499, 677, 715. |

RGB visibility/setup notes: Chopsticks/hands manipulate several foods. Late camera zoom clips multiple foods and temporarily removes tofu/fried chicken from view. The full tracking canvas is needed for movement coverage.

Fried chicken is followed as a disconnected lifted piece over the rice while sliced chicken remains at upper right under ID06.

The green-vegetable ID preserves the top broccoli and bottom leafy greens, then also the broccoli relocated to the right above kimchi. No persistent missing vegetable region was observed in the reviewed frames.

After the late close zoom, the tofu and fried-chicken masks recover automatically on reappearance. Registration of all six IDs alone is not used as quality evidence; RGB/masks at 674–683 and 700–715 were inspected.

The full 360×640 tracking canvas is necessary for this recorded camera movement. A tighter crop from the development video would have clipped food; no dynamic ROI was introduced.

| Source frame | Component | Failure type | Observation |
|---:|---|---|---|
| 465 | green vegetables / component_04 | minor fine-boundary/gap approximation | Broccoli branch and gap contours are coarse while lifted. Both initial vegetable regions and the subsequently relocated broccoli remain represented; tool/hand cutouts are largely excluded. |

Corrections needed (visual assessment): **None observed for component recovery**. Applied: **0**. No correction diagnostic was run and no CORRECTED RESULT substitutes for this base run.

[Annotated full video](../../results/cutie_cross_video/IMG_2862/full-pipeline/rep_01/pipeline/tracking.mp4) · [Worst observed RGB/mask still, frame 465](../../results/cutie_cross_video/IMG_2862/worst_observed.png)

[Representative tracked frame with all six components](../../results/cutie_cross_video/IMG_2862/representative_six_components_f60.png)

## Cross-video observations

These are **practical cross-video scaling observations**, not strict causal object-count scaling. Object count, orientation, duration/memory history, encoder area, manipulation/occlusion and source decode load differ. The development reference uses 120-frame segments and a smaller 288×384 padded encoder; held-out full runs contain 330/496/716 frames and decode original 4K video. Historical separate-pass model-only FPS is not perfectly equivalent to same-pass isolated spans.

| Objects / video | Model FPS | Pipeline FPS | Sampled MPS driver GB |
|---|---:|---:|---:|
| 4 / IMG_2807 accepted development reference | 5.032 | 3.998 | 1.538 |
| 3 / IMG_3032 | 5.004 | 4.133 | 2.282 |
| 5 / IMG_3013 | 4.226 | 3.386 | 3.150 |
| 6 / IMG_2862 | 3.597 | 2.894 | 3.566 |

- The frozen candidate transfers beyond IMG_2807 to all three held-out meals with 3, 5 and 6 simultaneous semantic components. Every component is rated GOOD or ACCEPTABLE; none is rated POOR.
- Broccoli relocation succeeds in the three-object and six-object clips. Both vegetable appearances in the six-object semantic union remain represented; the relocated floret is retained as an additional separated region.
- There is no observed recurring catastrophic category failure. Fine scattered rice and thin/irregular boundaries are less reliable than whole food regions, particularly after scooping/mixing.
- The B_10 setup policy plus cap 288 remains justified as an experimental candidate for these recordings: source coverage is maintained and quality remains usable. This frozen validation is not a held-out ablation and does not establish that cap 288 or cropping is optimal.
- Throughput decreases across the practical 3/5/6-object observations (4.133/3.386/2.894 pipeline FPS), while sampled driver allocation rises (2.282/3.150/3.566 GB). Clip duration, geometry and content differ, so these changes cannot be causally assigned to object count alone.
- The six-object run completes locally in 256.48 active seconds without OOM, fallback or manual correction. This is usable few-FPS research-prototype throughput, not a real-time 30-FPS or live-camera latency validation.

Most common failure mode: **Minor contour/gap approximation and partial coverage of fine or newly detached food fragments; no recurring catastrophic food-category failure observed.**

## Decision

**CUTIE GENERALIZES SUFFICIENTLY**

- All 14 semantic components are GOOD or ACCEPTABLE on actual RGB/mask review; the decision is not based solely on nonempty masks or stable IDs.
- Manipulation does not consistently destroy tracking: moved broccoli, tofu and fried chicken retain their identities, and visible foods recover after the close zoom. Empty masks at the zoom are linked to source visibility rather than repeated catastrophic visible-food loss.
- No recovery correction was observed to be necessary and none was applied. This does not measure an intervention rate for arbitrary longer meals or validate a new correction diagnostic.
- The 5- and 6-object meals remain usable at the component level with measured few-FPS M1 throughput. Live-camera responsiveness and the final physical workspace remain untested and must be validated before production/study activation.
- Scope is limited to three short, similar meal recordings with researcher-confirmed first masks. Visual review is sampled rather than dense per-pixel annotation; brief inter-sample errors cannot be excluded. The verdict does not claim universal food tracking, automatic-recognition accuracy or complete study readiness.

No implementation changes follow from this decision. Production ROI/internal resizing remain disabled pending the mounted study camera, researcher-defined geometry, movement-coverage review and validation.

NEXT STEP: **Validate the frozen candidate on the mounted study-camera setup.**

## Reproduction and evidence

The researcher-confirmed masks, acceptance records and source hashes are under `results/cutie_cross_video/<video>/setup/`. Run once from the repository root:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 caffeinate -i .venv/bin/python \
  -m benchmarks.validate_cutie_cross_video --video-dir '/path/to/test videos'
.venv/bin/python -m benchmarks.review_cutie_cross_video
# Complete qualitative_assessment.json after inspecting cached RGB/masks.
.venv/bin/python -m benchmarks.review_cutie_cross_video --worst-stills
.venv/bin/python -m benchmarks.report_cutie_cross_video
```

Exact original paths are recorded in local JSON, not hardcoded in the implementation. Completed measurements/proofs are retained; finalization can resume from cached measurements without new inference. Review/tests were run outside timed GPU workers.

Evidence: `results/cutie_cross_video/measurements.json`, `summary.csv`, `qualitative_assessment.json`, `stability_frames.csv`, per-video `stability.csv`, `topology.csv`, review contact sheets, and each `full-pipeline/rep_01/{measurement,validation}.json`. Existing tracking-frame caches contain every mask.

Integrity: 3 full runs; 1542 frames; 7766 component masks checked; all source hashes and frozen CUTIE settings match; no CPU fallback. 25 focused tests passed. Native MP4 decoder evidence is in `video_validation.json`.

Visual assessment covered **142 sampled RGB/mask frame comparisons** ({'IMG_3032': 28, 'IMG_3013': 45, 'IMG_2862': 69}), plus binary-mask detail checks and the mixed-food comparison. All-frame diagnostics cover every cached frame, but these qualitative ratings do not constitute dense per-pixel ground truth.
