> **Historical research record.** Measurements and implementation statements below describe that recorded stage, not current installation instructions. Use [Getting started](../GETTING_STARTED.md) and [Project overview](../PROJECT_OVERVIEW.md) for the live CUTIE study. Referenced local results are not included in Git.

# Fixed ROI CUTIE benchmark

**ADOPT FIXED ROI**. Best qualifying ROI: **B_10**.
This is the earlier native-density ROI comparison. The [B_10 internal-resolution follow-up](CUTIE_ROI_RESOLUTION_COMPARISON.md) records the subsequent sweep; production activation still awaits the mounted new camera, researcher-defined geometry, complete movement review and validation.
All runs retain `max_internal_size=-1`, the same weights, four IDs, mixed-precision MPS, memory policy and reviewed/cached initialization. ROI is disabled by default until a researcher explicitly supplies geometry. No study logic, Condition A/B, sensor simulation, SAM2, frame skipping, dynamic ROI or further optimization was changed.

## Setup and native density

The **base plate/workspace** is half-open xyxy **[0,96,360,464]** (xywh **[0,96,360,368]**), from which margins were generated; it is not B_10. The executed **B_10 ROI** is xywh **[0,48,360,464]**, half-open xyxy **[0,48,360,512]**, as confirmed by `best_roi.yaml` and all 12 saved final B_10 execution records. These labels clarify geometry without changing any measurements. Accepted food support across both complete clips is **[2,138,342,439]**. Margins are per side, clipped to the existing frame and expanded to vertical stride-16 edges. All ROIs retain the full input width and every accepted mask pixel across all 240 frames. They are researcher setup constants, not automatic detection or runtime following.

“Native” means the accepted **360×640 tracking-view pixels**: the recording’s existing source resize is unchanged. The crop is never enlarged before Cutie. Only the usual model padding is added. Final masks return to the original full tracking-view canvas.

| Config | ROI size / encoder size W×H | Input / processed pixels | Pixel reduction | Model FPS P / D | Pipeline FPS P / D | Rice | Broccoli | Tofu | Chicken |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 360×640 / 368×640 | 230,400 / 235,520 | 0.0% | 3.075 / 3.126 | 2.762 / 2.741 | 1.000 | 1.000 | 1.000 | 1.000 |
| A_20 | 360×528 / 368×528 | 190,080 / 194,304 | 17.5% | 3.667 / 3.704 | 3.168 / 3.144 | 0.990 | 0.994 | 0.998 | 0.998 |
| B_10 | 360×464 / 368×464 | 167,040 / 170,752 | 27.5% | 3.918 / 3.908 | 3.382 / 3.380 | 0.988 | 0.992 | 0.997 | 0.997 |
| C_safe | 360×400 / 368×400 | 144,000 / 147,200 | 37.5% | 3.632 / 4.341 | 3.694 / 3.768 | 0.980 | 0.987 | 0.995 | 0.996 |

Food columns are the **worse-clip mean IoU against accepted cached outputs**, not ground-truth accuracy or an automatic GOOD grade. Full-frame outputs match the cache exactly. P is primary 0–119; D is the original difficult/broccoli 740–859 clip. FPS is the mean of three fresh repetitions. Each processes 120 frames, separates first-frame initialization, warms the next 20 and times 99. Quality evaluates all 120. Order is shuffled per repetition; CPU fallback is disabled.

## Stage timings, latency and memory

Internal timings below use separate synchronized stage profiles, pooled over both clips. Parent/child stages overlap and must not be added. They are excluded from the final FPS runs. Stage entries are p50 / p95 ms.

| Config | Encoder | Memory read | Decoder | Full mean / p95 frame ms | Maximum sampled live / driver MB | Aggregate full speedup |
|---|---:|---:|---:|---:|---:|---:|
| full | 34.5 / 43.4 | 142.9 / 191.5 | 73.8 / 92.5 | 363.9 / 494.7 | 322.2 / 2474.5 | +0.0% |
| A_20 | 31.8 / 33.6 | 112.6 / 147.1 | 67.1 / 70.9 | 317.2 / 424.2 | 279.4 / 2066.7 | +14.7% |
| B_10 | 30.9 / 37.5 | 104.8 / 140.4 | 63.5 / 75.1 | 296.1 / 394.7 | 243.2 / 1915.7 | +22.9% |
| C_safe | 29.3 / 31.9 | 94.0 / 124.6 | 59.4 / 62.5 | 268.1 / 352.2 | 235.4 / 1776.9 | +35.6% |

The full-pipeline measure retains actual frame decoding, mask restoration, persistence, logs, two-pass overlay/export and output validation. Its per-run videos were necessary timed outputs and are discarded after validation; only one requested comparison MP4 remains. The live/driver counters are allocator samples at stage boundaries, not true instantaneous peaks or additive physical RAM.

## Quality and broccoli stress

| ROI | Food (difficult clip) | IoU mean / p05 / worst | Mean area difference | Mean centroid pixels | Empty / ID-confused frames |
|---|---|---:|---:|---:|---:|
| A_20 | rice | 0.990 / 0.969 / 0.929 | 0.73% | 0.72 | 0 / 0 |
| A_20 | broccoli | 0.994 / 0.984 / 0.976 | 0.37% | 0.22 | 0 / 0 |
| A_20 | tofu | 0.998 / 0.995 / 0.991 | 0.09% | 0.04 | 0 / 0 |
| A_20 | fried chicken | 0.998 / 0.997 / 0.996 | 0.11% | 0.03 | 0 / 0 |
| B_10 | rice | 0.988 / 0.965 / 0.924 | 0.84% | 0.86 | 0 / 0 |
| B_10 | broccoli | 0.992 / 0.982 / 0.974 | 0.45% | 0.26 | 0 / 0 |
| B_10 | tofu | 0.997 / 0.993 / 0.989 | 0.17% | 0.07 | 0 / 0 |
| B_10 | fried chicken | 0.997 / 0.996 / 0.994 | 0.18% | 0.04 | 0 / 0 |
| C_safe | rice | 0.980 / 0.951 / 0.911 | 1.57% | 1.54 | 0 / 0 |
| C_safe | broccoli | 0.987 / 0.965 / 0.954 | 0.68% | 0.41 | 0 / 0 |
| C_safe | tofu | 0.995 / 0.991 / 0.986 | 0.31% | 0.11 | 0 / 0 |
| C_safe | fried chicken | 0.996 / 0.993 / 0.992 | 0.31% | 0.05 | 0 / 0 |

There is no whole-object disappearance, identity confusion or failure to recover either broccoli region in the reference-visible frames. All three ROI profiles have the same post-relocation anchor-connectivity proxy as full-frame: **816–818 (3 frames)**, with no final bridge at 859. Existing transient chopstick-associated support remains a known limitation. A topology proxy is not proof of true/false food segmentation. CC changes, additional merges/durations and every frame metric are retained in the quality CSV/JSON.

| Config | Main / relocated broccoli coverage at 859 | Permanent tokens before → after correction → 859 |
|---|---:|---|
| full | 100.00% / 100.00% | 920 → 1840 → 1840 |
| A_20 | 99.71% / 99.97% | 759 → 1518 → 1518 |
| B_10 | 99.63% / 99.87% | 667 → 1334 → 1334 |
| C_safe | 99.55% / 99.92% | 575 → 1150 → 1150 |

The known native full broccoli proposal and the same baseline other-food channels are assembled in full coordinates at source 820, then cropped together. No extra segmentation is performed. All four configurations retain the permanent correction through 859 with both regions represented, no final bridge and no identity loss. The normal zero-intervention clips require no correction to retain both broccoli regions.

## Coordinates and selection

Points and half-open boxes use exact integer translation. ROI masks are embedded back into the full frame; no resizing is used. Typed SampleEvent x/y, change-region geometry, normalized-frame coordinates and component boxes round-trip; component-relative coordinates and historical references are preserved. Existing sampling, history-marker rendering and BEFORE/AFTER code were exercised without modification. Masks containing support outside a crop are not losslessly recoverable; setup validation and full-trajectory coverage checks ensure that does not occur here.

Selection requires >=15% full-pipeline gain, per-component reference IoU mean/p05/worst >=0.95/0.90/0.80, no missing/confused identities, >=80% final broccoli-region coverage, no persistent bridge, at most two extra bridge-proxy frames, valid correction and exact coordinates. Among passing ROIs, choose the **largest within 10% of the fastest**, favoring movement margin. Four FPS is a target, not a reason to override safety for a tiny rate difference. These are benchmark-selection heuristics, not application guard logic or calibrated accuracy thresholds.

BEST ROI: B_10

PIPELINE FPS: 3.381 aggregate across the two equal-length clips

SPEEDUP: +22.9% versus measured full-frame

BROCCOLI STRESS CASE: both regions retained; bridge proxy unchanged; no correction needed in the base clips

COORDINATE VALIDATION: exact integer point/box/mask and typed-event round trips; existing history/change tests pass

MEMORY: 1.916 GB maximum sampled driver allocation in full-pipeline mode

FINAL RECOMMENDATION: ADOPT FIXED ROI

## Limitations and artifacts

System-wide swap counters changed by 464.03 MiB in / 623.81 MiB out across valid measurement windows; this is not process attribution. M1 temperature/frequency and background application load were not controlled. All valid repetitions are kept. One known test-housekeeping overlap was archived separately and replaced by an isolated run; see `timing_exclusion_plan.json`/`timing_exclusions.json`.
This fixed ROI is validated for the two existing lunch clips and the assumed fixed study camera, not arbitrary future movement. The full input width is retained. A researcher must verify the workspace for a different camera/setup; there is no runtime detection or dynamic following.
Commands and configuration: [`benchmarks/CUTIE_ROI.md`](../../benchmarks/CUTIE_ROI.md). JSON/CSVs: `results/cutie_roi/results.json`, `timings.csv`, `quality.csv`, `quality_frames.csv`, `decision.csv`. Optional selected setup: `results/cutie_roi/best_roi.yaml`; use it with the existing Cutie CLI `--roi-config` and a fresh output root.
Single comparison video: `results/cutie_roi/full_vs_best_roi.mp4`, with the selected ROI boundary on the full-frame reference. Both panels use full-frame RGB, semantic masks, IDs and source frame numbers. No inference runs during rendering.

Integrity: 60 valid physical runs; zero CPU fallback; runtime config identical; 11,520 final component masks match profile captures exactly. All unrelated pre-existing files, checkpoint and upstream CUTIE source are preserved.
