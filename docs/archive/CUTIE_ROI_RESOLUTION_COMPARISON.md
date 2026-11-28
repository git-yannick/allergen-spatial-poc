> **Historical research record.** Measurements and implementation statements below describe that recorded stage, not current installation instructions. Use [Getting started](../GETTING_STARTED.md) and [Project overview](../PROJECT_OVERVIEW.md) for the live CUTIE study. Referenced local results are not included in Git.

# CUTIE B_10 ROI plus internal resolution

Recorded-clip recommendation: **B_288**. Production remains **ROI off, internal resize -1**.

## Resolved geometry

The executed **B_10** is xywh **(0,48,360,464)**, half-open xyxy **[0,48,360,512]** in the full **360×640 W×H** tracking view. `best_roi.yaml` and all 12 earlier final execution records agree. **[0,96,360,464] is the base plate/workspace**, xywh (0,96,360,368), from which margins were generated. The earlier report and its generator now label this explicitly; no previous measurement changed. See `coordinate_resolution.json` for the source hashes and execution evidence.

Only official upstream `InferenceCore.max_internal_size` changes after initialization and before the first step. The existing `resolution_factory`, tracker, initial masks, four IDs, precision scopes, memory settings and full-state correction path are reused. No inference or tracking algorithm is copied. Production source is unchanged.

| Configuration | Native ROI W×H | Actual unpadded W×H | Actual padded encoder W×H | Padding L/R/T/B |
|---|---:|---:|---:|---|
| B_native | 360×464 | 360×464 | 368×464 | [4, 4, 0, 0] |
| B_352 | 360×464 | 352×453 | 352×464 | [0, 0, 5, 6] |
| B_336 | 360×464 | 336×433 | 336×448 | [0, 0, 7, 8] |
| B_320 | 360×464 | 320×412 | 320×416 | [0, 0, 2, 2] |
| B_304 | 360×464 | 304×391 | 304×400 | [0, 0, 4, 5] |
| B_288 | 360×464 | 288×371 | 288×384 | [0, 0, 6, 7] |
| C_native | 360×400 | 360×400 | 368×400 | [4, 4, 0, 0] |

Dimensions are observed at the actual image encoder and checked against sensory-memory grid sizes and runtime padding. Positive caps limit the shorter edge; none exceeds 360. The existing source resize to the tracking view is unchanged.

## Timing methodology

Primary is source 0–119; difficult is 740–859. Broccoli stress is analysis of the same difficult trajectory, not a third independent timing sample. Screening: all six B sizes, two shuffled repetitions, detailed synchronized nested probes, model-only. Final: native B, two candidates and native C_safe, three fresh shuffled repetitions in **both modes**. Frame 0 initialization is separate, next 20 frames warm up, remaining 99 are measured; all 120 undergo quality checks. CPU fallback is disabled. GPU work is synchronized immediately around MPS-dependent timer sections, only inside existing benchmark instrumentation.

Model-only excludes decode, overlays, writing and unrelated logs. Full-pipeline retains actual decode, preprocessing, inference, mask restoration, persistence/logs and two-pass overlay/MP4 export plus validation; shared export/finalization costs are amortized. This is serialized processing throughput, not a live asynchronous camera latency. Detailed parent/child timings overlap and must not be summed. Screening probes add synchronization overhead; final FPS is the practical comparison.

| Screening config | Model FPS primary mean/median | Difficult mean/median | Total p50/p95 ms P | Total p50/p95 ms D |
|---|---:|---:|---:|---:|
| B_native | 3.712/3.712 | 3.873/3.873 | 240.3/377.4 | 234.0/343.9 |
| B_352 | 3.952/3.952 | 3.991/3.991 | 229.1/354.4 | 227.8/334.3 |
| B_336 | 4.115/4.115 | 4.134/4.134 | 220.4/322.9 | 219.2/328.3 |
| B_320 | 4.230/4.230 | 4.285/4.285 | 211.2/314.4 | 210.6/311.8 |
| B_304 | 4.483/4.483 | 4.473/4.473 | 202.4/299.0 | 202.4/293.0 |
| B_288 | 4.681/4.681 | 4.735/4.735 | 193.6/279.4 | 193.6/276.1 |

| Final config | Mode | Primary mean/median FPS | Difficult mean/median FPS | Aggregate FPS | Gain vs fresh B | Gain vs prior full frame |
|---|---|---:|---:|---:|---:|---:|
| B_288 | model-only | 5.010/5.003 | 5.055/5.054 | 5.032 | +25.8% | +62.3% |
| B_288 | full-pipeline | 4.059/4.107 | 3.938/3.979 | 3.998 | +16.2% | +45.3% |
| B_320 | model-only | 4.631/4.619 | 4.610/4.627 | 4.620 | +15.5% | +49.0% |
| B_320 | full-pipeline | 3.760/3.832 | 3.799/3.820 | 3.779 | +9.9% | +37.4% |
| B_native | model-only | 3.992/3.973 | 4.011/4.009 | 4.001 | +0.0% | +29.1% |
| B_native | full-pipeline | 3.466/3.469 | 3.414/3.395 | 3.440 | +0.0% | +25.0% |
| C_native | model-only | 4.327/4.457 | 4.214/4.191 | 4.270 | +6.7% | +37.7% |
| C_native | full-pipeline | 3.731/3.730 | 3.710/3.708 | 3.720 | +8.2% | +35.2% |

**The target of >=4 FPS on each clip was not met.** Earlier individual runs above 4 FPS do not establish sustained practical throughput. The recommendation below qualifies on quality, permanent correction and measured gain; it is not a claim that the target was achieved.

B_304 was rejected before final selection: difficult rice/broccoli mean IoU fell below 0.95, and broccoli p05 fell below 0.90. Resizing quality was non-monotonic; B_288 passed the same unchanged gates. Every size was checked independently.

FPS mean/median are across repetitions. Aggregate combines equal-length clips with the harmonic mean of their mean FPS. Full-frame comparison **reuses prior measurements**, with no new full-frame inference; it is a cross-session estimate subject to machine-load variation. Native B and C are fresh controls. Every repetition, initialization/runtime, percentile, stage and paging counter is in `timings.csv`; frame timing data is in `timing_frames.csv`.

| Final config / sequence | Pipeline mean / p50 / p95 / p99 ms | Model load / first-state init mean s | Live / driver MB |
|---|---:|---:|---:|
| B_288 / primary | 246.6/233.3/318.7/340.7 | 0.75/0.43 | 269.8/1537.8 |
| B_288 / difficult | 254.4/241.1/332.9/383.5 | 0.76/0.46 | 269.8/1537.8 |
| B_320 / primary | 266.4/245.4/345.4/421.2 | 0.75/0.44 | 282.2/1672.8 |
| B_320 / difficult | 263.2/239.9/349.1/376.3 | 0.74/0.43 | 282.2/1672.8 |
| B_native / primary | 288.5/265.6/379.0/414.8 | 0.75/0.46 | 243.2/1907.3 |
| B_native / difficult | 293.0/269.8/386.0/406.4 | 0.74/0.46 | 243.2/1907.3 |
| C_native / primary | 268.0/246.3/351.0/383.2 | 0.74/0.43 | 235.4/1766.4 |
| C_native / difficult | 269.5/246.8/350.5/382.4 | 0.75/0.44 | 235.4/1766.4 |

## Stage attribution

Screening values below pool measured frames of both clips and both repetitions; p50/p95 milliseconds. Query-transformer and top-k/softmax are nested operation timers, not extra additive stages.

| Config | Encoder | Memory read | Query transformer | Affinity top-k/softmax | Decoder |
|---|---:|---:|---:|---:|---:|
| B_native | 34.0/37.7 | 109.1/144.9 | 57.9/68.6 | 15.6/30.1 | 66.9/76.4 |
| B_352 | 33.5/36.2 | 103.3/135.9 | 56.3/62.7 | 14.0/28.4 | 65.3/69.0 |
| B_336 | 32.6/34.9 | 99.6/134.3 | 56.0/64.9 | 11.8/24.7 | 61.9/64.8 |
| B_320 | 31.9/35.4 | 92.8/129.1 | 54.6/63.5 | 9.3/22.7 | 59.8/66.2 |
| B_304 | 30.3/32.6 | 89.6/122.2 | 53.5/60.4 | 8.1/20.4 | 57.8/60.0 |
| B_288 | 29.5/32.3 | 84.8/117.7 | 52.2/59.1 | 7.1/19.2 | 53.2/56.0 |

Selected candidate spends **77.2%** of measured full-pipeline time inside CUTIE. Stage/transfer/render/log percentiles remain in the CSV. No normal-pipeline synchronization or memory policy changed.

Within the selected candidate's identical difficult clip, fastest/slowest repetitions measured 4.117/3.717 FPS. Mean CUTIE time rose from 186.5 to 209.9 ms while rendering/logging stayed at 14.8/14.9 ms. The observed slowdown is primarily inside CUTIE; temperature, frequency or competing GPU work were not measured, so its hardware cause cannot be established.

## Output divergence and topology

**These are differences from accepted native B_10 outputs, not ground-truth accuracy.** The following uses screening repetition 1 over both clips (IoU columns take the worse clip; area/centroid means pool clips, maxima take either). Additional repeated/final checks are retained in JSON/CSV. CC counts exclude regions below 20 pixels. Merge/bridge connectivity is a geometric proxy, including potential utensil support, not a human accuracy verdict.

| Config | Food | IoU mean / p05 / worst | Absolute area % mean / max | Centroid px mean / max | Empty / confused | CC-different frames | Extra merges / duration frames |
|---|---|---:|---:|---:|---:|---:|---:|
| B_native | rice | 1.0000/1.0000/1.0000 | 0.00/0.00 | 0.00/0.00 | 0/0 | 0 | 0/0 |
| B_native | broccoli | 1.0000/1.0000/1.0000 | 0.00/0.00 | 0.00/0.00 | 0/0 | 0 | 0/0 |
| B_native | tofu | 1.0000/1.0000/1.0000 | 0.00/0.00 | 0.00/0.00 | 0/0 | 0 | 0/0 |
| B_native | fried chicken | 1.0000/1.0000/1.0000 | 0.00/0.00 | 0.00/0.00 | 0/0 | 0 | 0/0 |
| B_352 | rice | 0.9697/0.9336/0.9088 | 0.74/7.95 | 0.78/6.51 | 0/0 | 38 | 0/0 |
| B_352 | broccoli | 0.9681/0.9461/0.9351 | 0.62/4.61 | 0.44/3.44 | 0/0 | 11 | 4/5 |
| B_352 | tofu | 0.9601/0.9429/0.9281 | 0.88/6.09 | 0.87/3.06 | 0/0 | 4 | 1/1 |
| B_352 | fried chicken | 0.9841/0.9797/0.9771 | 0.41/1.43 | 0.19/0.51 | 0/0 | 0 | 0/0 |
| B_336 | rice | 0.9575/0.9164/0.8905 | 1.99/9.70 | 1.37/7.91 | 0/0 | 22 | 4/6 |
| B_336 | broccoli | 0.9530/0.9222/0.8734 | 0.98/4.42 | 0.66/5.47 | 0/0 | 11 | 2/4 |
| B_336 | tofu | 0.9674/0.9487/0.9327 | 0.82/3.63 | 0.59/3.14 | 0/0 | 5 | 0/0 |
| B_336 | fried chicken | 0.9812/0.9756/0.9725 | 0.49/1.74 | 0.19/0.55 | 0/0 | 0 | 0/0 |
| B_320 | rice | 0.9633/0.9325/0.8925 | 0.63/7.33 | 1.01/8.02 | 0/0 | 23 | 2/4 |
| B_320 | broccoli | 0.9600/0.9352/0.9021 | 0.88/7.98 | 0.80/5.09 | 0/0 | 9 | 1/3 |
| B_320 | tofu | 0.9712/0.9450/0.9237 | 1.13/6.91 | 0.56/2.03 | 0/0 | 5 | 0/0 |
| B_320 | fried chicken | 0.9786/0.9734/0.9701 | 0.31/1.28 | 0.23/0.51 | 0/0 | 0 | 0/0 |
| B_304 | rice | 0.9479/0.9042/0.8789 | 1.24/8.46 | 1.60/8.95 | 0/0 | 16 | 3/5 |
| B_304 | broccoli | 0.9495/0.8954/0.8540 | 1.13/7.44 | 0.82/5.76 | 0/0 | 8 | 3/5 |
| B_304 | tofu | 0.9654/0.9141/0.8286 | 1.07/15.68 | 0.68/8.28 | 0/0 | 8 | 0/0 |
| B_304 | fried chicken | 0.9750/0.9693/0.9659 | 0.76/2.24 | 0.28/0.57 | 0/0 | 0 | 0/0 |
| B_288 | rice | 0.9560/0.9250/0.9098 | 1.17/6.86 | 1.06/5.47 | 0/0 | 22 | 1/2 |
| B_288 | broccoli | 0.9510/0.9133/0.9045 | 1.13/8.63 | 0.85/4.78 | 0/0 | 9 | 1/3 |
| B_288 | tofu | 0.9694/0.9477/0.9346 | 1.13/4.66 | 0.51/2.09 | 0/0 | 4 | 0/0 |
| B_288 | fried chicken | 0.9702/0.9624/0.9611 | 0.80/2.61 | 0.42/0.87 | 0/0 | 0 | 0/0 |

Absolute pixel area means/maxima, CC temporal changes, individual merge intervals/durations and worst frame numbers are all retained in `quality.csv` and `quality_frames.csv`.

| Config | Broccoli final coverage main / relocated | Bridge intervals after 811 | Low-coverage frames | Final bridge | Quality gate |
|---|---:|---|---:|---|---|
| B_native | 100.00%/100.00% | 816–818 (3) | 0 | False | True |
| B_352 | 98.37%/99.26% | 816–819 (4) | 0 | False | True |
| B_336 | 98.41%/96.91% | 817–819 (3) | 0 | False | True |
| B_320 | 98.12%/99.37% | 816–818 (3) | 0 | False | True |
| B_304 | 98.08%/98.43% | 817–818 (2) | 0 | False | False |
| B_288 | 97.83%/98.00% | 816–818 (3) | 0 | False | True |

The zero-intervention runs contain no correction. Both-region coverage uses the two largest accepted native-B broccoli regions at 859, with visibility requirements derived from that accepted trajectory. The native B temporary bridge is the comparator; at most two additional bridge frames are allowed. All four semantic IDs must survive, final coverage must be >=80%, and no bridge may remain at 859.

## Permanent-memory correction

Native B plus the three fastest screened downscales are tested. Final candidates also receive this check if they are outside that fastest-three set. The identical existing full-state source-820 correction is assembled in full coordinates, cropped together, passed to upstream resizing and committed with `force_permanent=True`; there is no new segmentation or replacement correction algorithm. Other-food channels come from the same original full-frame cache for every configuration. Corrected divergence is measured against corrected native B.

| Config | Permanent tokens before → committed → 859 | Final broccoli coverage | Final bridge | Empty / confused frames |
|---|---|---:|---|---:|
| B_288 | 432 → 864 → 864 | 97.47%/97.13% | False | 0/0 |
| B_304 | 475 → 950 → 950 | 98.02%/98.33% | False | 0/0 |
| B_320 | 520 → 1040 → 1040 | 97.44%/99.42% | False | 0/0 |
| B_native | 667 → 1334 → 1334 | 98.59%/98.50% | False | 0/0 |

## Coordinates, decision and deployment

The coordinate audit covers full→ROI→resized pixel-center points, half-open box edges, padding/unpadding, probability restoration and native ROI→full masks. Pixel centers use `(x+0.5)*scale-0.5`; half-open edges use `x*scale`. Actual integer-truncated width and height determine separate scale factors. Point/box round trips are within floating-point tolerance. Bilinear mask resampling is inherently lossy; synthetic landmark IoU and measured tracking divergence are reported instead of claiming exact categorical round trips. Upstream restores probabilities with `align_corners=False` before argmax; masks always return **640×360 H×W**.

SampleEvent positions, normalized coordinates, component boxes and change-region geometry round-trip in the audit. Component-relative coordinates and historical references remain preserved. Existing sampling, history markers and BEFORE/AFTER change detection are exercised on restored full masks. No downstream application coordinates are resized: events/history/change detection receive the full tracking view. `coordinate_validation.json` contains all six test outcomes.

Predeclared quality gates: each component mean/p05/worst IoU >=0.95/0.90/0.80, no empty or confused identities, adequate two-region visibility, no persistent bridge, and temporary bridge extension <=2 frames. Final recommendation additionally requires permanent correction and >=10% gain over fresh native B. Prefer the largest tested internal cap achieving >=4 FPS **on each clip**; if none reaches target, retain a qualifying quality-preserving gain without claiming 4 FPS. These gates select experimental configurations; no application guard logic is added.

Recommended recorded-clip configuration: **B_288**, ROI xywh **(0,48,360,464)**, cap **288**. See the fresh C_native rows for the direct comparison of larger ROI/downsampling against tighter ROI/native density. Selection evidence is in `selection.json` and `decision.csv`.

**Activation remains blocked by setup readiness, not by automatic runtime logic.** The exported `recommended_roi_resolution.yaml` has active fields `roi.enabled: false`, `max_internal_size: -1`. Its candidate geometry is informational. Wait for the new camera, mount it, have a researcher define geometry, visually verify complete movement coverage, then rerun validation. The study application is unchanged; benchmark geometry must not be adopted automatically.

Next experiment: **memory settings**, profiling a single setting change against these frozen quality checks. Memory read remains a major measured stage. Do not implement it here. Asynchronous latest-frame processing would change scheduling rather than the measured synchronous CUTIE computation, and a minimal failure guard would address reliability rather than this throughput target.

## Limits and artifacts

MPS live/driver values are synchronized allocator samples, not guaranteed true peaks or additive physical RAM. Paging counters are system-wide **whole-worker** deltas including initialization/warmup/export; they do not isolate steady-frame paging or prove CUTIE caused it. Background applications, M1 temperature and GPU frequency are uncontrolled. All repetitions are retained. No CPU fallback, model changes, compile, dynamic ROI, flow, frame skipping, temporal-policy change or extra model is introduced.

Artifacts: `results/cutie_roi_resolution/results.json`, `timings.csv`, `timing_frames.csv`, `quality.csv`, `quality_frames.csv`, `decision.csv`, `coordinate_validation.json`, `coordinate_resolution.json`, `integrity.json`, `recommended_roi_resolution.yaml`, `native_B_vs_selected.mp4`. Video includes both original clips with full RGB, semantic masks/IDs, ROI boundary and source frame numbers. Rendering uses cached masks only.

Reproduction commands and candidate selection are documented in [`benchmarks/CUTIE_ROI_RESOLUTION.md`](../../benchmarks/CUTIE_ROI_RESOLUTION.md).

Selection detail: B_320 preserved quality/corrections but gained **9.87%**, just below the predeclared 10% gate. That small threshold difference is within observed run variation; it is not evidence that B_320 is intrinsically unsuitable. B_288 gained **16.22%** over fresh native B and **7.45%** over native C, while keeping 32 more pixels of vertical crop margin on each side. C retains higher native pixel density. Both B downscales passed the quality/correction gates; choose 288 as the higher-throughput experimental candidate, without claiming reliable 4 FPS.

Across the 76 non-overlapping whole-worker windows, system-wide swap counters changed by **24.31 MiB in / 0.00 MiB out**. This scope includes model load and warmup and is not steady-frame/process attribution.

Memory tradeoff: sampled live allocation is **269.8 MB** versus native B **243.2 MB**, while sampled driver allocation falls to **1.538 GB** from **1.907 GB**. Smaller encoder tensors did not reduce every memory counter; no memory exhaustion or fallback occurred.

Native macOS video validation: **AVFOUNDATION decoded all 240 frames at 30 FPS**, 720×822, mp4v. Evidence: `macos_video_validation.json`. No inference was run during rendering or validation.

Validation: **76 valid runs, 36,480 component masks checked**, accepted native B matched exactly, repeated and full-pipeline masks matched their corresponding captures exactly. All four IDs survived, all masks were full 640×360 H×W with zero foreground outside the configured crop, and CPU fallback was zero. **72 focused tests passed** after timing. The CUTIE checkpoint, upstream source and all pre-existing application/tracking source files are unchanged. Only README and the earlier ROI report/generator changed among pre-existing files, to clarify coordinates and link this follow-up.
