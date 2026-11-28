> **Historical research record.** Measurements and implementation statements below describe that recorded stage, not current installation instructions. Use [Getting started](../GETTING_STARTED.md) and [Project overview](../PROJECT_OVERVIEW.md) for the live CUTIE study. Referenced local results are not included in Git.

# CUTIE internal-resolution sweep

**Recommended `max_internal_size`: -1.** Keep the unchanged full-resolution baseline. Neither reduction passes the combined speed/fidelity criteria.
The production default was not changed. No compile probe, cropping, memory-policy change or alternative model was implemented.

## Exact baseline and eligible configurations

The actual baseline is **-1**, meaning internal resizing is disabled. CUTIE caps the **shorter side**, already 360 pixels in the existing 360×640 input. Requested values 480, 448, 416 and 384 are no-ops and were excluded from timed reductions; no FPS is invented for them. The two eligible reductions are 352 and 320. All output masks restore to 360×640.

| Cap | Internal RGB W×H | Padded encoder W×H | Padded pixel reduction |
|---:|---|---|---:|
| -1 | 360×640 | 368×640 | 0.0% |
| 480 | 360×640 | 368×640 | 0.0% |
| 448 | 360×640 | 368×640 | 0.0% |
| 416 | 360×640 | 368×640 | 0.0% |
| 384 | 360×640 | 368×640 | 0.0% |
| 352 | 352×625 | 352×640 | 4.3% |
| 320 | 320×568 | 320×576 | 21.7% |

Primary is 0–119; difficult and broccoli stress are **the identical 740–859 range**, with identical initialization. The broccoli role explicitly reuses difficult measurements and receives no extra statistical weight. Screening ran 2 repetitions, final ran 3 repetitions of both modes, always 120 frames with frame 0 and 20 propagation warm-up frames excluded from timing (99 measured frames/run). Quality uses **all 120 frames**. All runs are fresh sequential MPS processes with CPU fallback disabled. Configuration equality checks allow only `max_internal_size` to differ.

Only two eligible non-baseline candidates exist, so both nondominated candidates advanced to final testing. Correction tests cover baseline plus both, rather than inventing a third reduction.

## Final speed, latency and memory

| Cap | Model FPS primary / difficult | Full FPS primary / difficult | Aggregate full speedup | Full mean latency ms | Max samples across modes: live / driver MB |
|---:|---:|---:|---:|---:|---:|
| -1 | 3.357 / 3.405 | 2.956 / 2.959 | +0.0% | 338.12 | 322.2 / 2443.1 |
| 352 | 3.543 / 3.543 | 3.070 / 3.073 | +3.8% | 325.59 | 328.8 / 2347.1 |
| 320 | 3.687 / 4.036 | 3.427 / 3.414 | +15.6% | 292.39 | 297.3 / 2003.3 |

FPS entries are means across three repetitions. Aggregate full FPS is the harmonic mean of the two equal-length sequence FPS values. Latency includes the unchanged two-pass export, logging, mask persistence and output validation, with shared export/result work amortized. JSON/CSV retain per-run total time, frame p50/p95/p99, first-frame initialization and paging.

Screening model-only FPS (two repetitions, with additional internal diagnostic fences):

| Cap | Primary FPS | Difficult / broccoli FPS | Relative aggregate FPS |
|---:|---:|---:|---:|
| -1 | 3.238 | 3.360 | +0.0% |
| 352 | 3.482 | 3.198 | +1.1% |
| 320 | 3.790 | 3.921 | +16.9% |

## Which blocks changed

Screening stage p50 / p95 in ms, pooled across the two unique clips and two repetitions. Query and affinity columns report mean ms/frame. Parent/child timings overlap; do not add them together. These stronger diagnostic fences are excluded from final FPS.

| Cap | CUTIE step | Image encoder | Memory read | Query transformer mean | Affinity top-k mean | Segment/decoder |
|---:|---:|---:|---:|---:|---:|---:|
| -1 | 268.7 / 396.7 | 34.1 / 41.5 | 139.7 / 186.7 | 61.2 | 35.9 | 73.4 / 83.2 |
| 352 | 256.6 / 403.2 | 33.8 / 40.4 | 132.0 / 183.6 | 63.3 | 31.8 | 72.2 / 83.9 |
| 320 | 221.2 / 330.4 | 31.6 / 36.2 | 108.3 / 141.8 | 57.0 | 19.1 | 66.6 / 72.9 |

## Output divergence by component

**The accepted cached CUTIE masks are a reference output, not ground truth. These numbers do not measure segmentation accuracy.** The unchanged baseline matches the cache exactly. Values below pool two screening repetitions; disappearances and CC/merge counts report the maximum/mean per individual run rather than pretending duplicate repetitions are new events. CCs smaller than 20 output pixels are ignored.

| Cap | Clip | Food | IoU mean / p05 / worst | Mean abs area change | Mean centroid px | Missing / CC-different frames | Merge events/run; longest frames |
|---:|---|---|---:|---:|---:|---:|---:|
| 352 | difficult | broccoli | 0.963 / 0.941 / 0.924 | 1.25% | 0.87 | 0 / 8 | 4; 1 |
| 352 | difficult | fried chicken | 0.983 / 0.980 / 0.978 | 0.54% | 0.22 | 0 / 0 | 0; 0 |
| 352 | difficult | rice | 0.955 / 0.911 / 0.878 | 2.81% | 2.73 | 0 / 32 | 8; 2 |
| 352 | difficult | tofu | 0.961 / 0.945 / 0.929 | 1.63% | 1.40 | 0 / 4 | 1; 1 |
| 352 | primary | broccoli | 0.986 / 0.983 / 0.981 | 0.19% | 0.23 | 0 / 0 | 0; 0 |
| 352 | primary | fried chicken | 0.981 / 0.977 / 0.975 | 0.42% | 0.26 | 0 / 0 | 0; 0 |
| 352 | primary | rice | 0.986 / 0.983 / 0.982 | 0.44% | 0.52 | 0 / 0 | 0; 0 |
| 352 | primary | tofu | 0.989 / 0.985 / 0.983 | 0.49% | 0.26 | 0 / 0 | 0; 0 |
| 320 | difficult | broccoli | 0.949 / 0.898 / 0.873 | 2.53% | 1.51 | 0 / 20 | 5; 3 |
| 320 | difficult | fried chicken | 0.980 / 0.976 / 0.973 | 0.42% | 0.22 | 0 / 0 | 0; 0 |
| 320 | difficult | rice | 0.929 / 0.865 / 0.835 | 5.72% | 3.94 | 0 / 40 | 0; 0 |
| 320 | difficult | tofu | 0.967 / 0.948 / 0.878 | 1.34% | 1.09 | 0 / 2 | 0; 0 |
| 320 | primary | broccoli | 0.981 / 0.977 / 0.975 | 0.47% | 0.39 | 0 / 0 | 0; 0 |
| 320 | primary | fried chicken | 0.980 / 0.975 / 0.970 | 0.44% | 0.21 | 0 / 0 | 0; 0 |
| 320 | primary | rice | 0.986 / 0.982 / 0.977 | 0.37% | 0.41 | 0 / 0 | 0; 0 |
| 320 | primary | tofu | 0.985 / 0.980 / 0.979 | 0.78% | 0.33 | 0 / 0 | 0; 0 |

Merge detection is a geometric divergence proxy: one candidate CC overlaps >=10% (and >=20 pixels) of two separate reference CCs. Rice-grain/fragment boundary changes can trigger it; it is not proof of two semantic foods merging. All component IDs remained stable, with no disappearance or identity-confusion flags.

## Broccoli stress and permanent correction

Both main and relocated broccoli regions remain represented without correction through frame 859 at every tested cap. The final coverage below uses the two largest reference regions at 859. The full per-frame check also flags candidate coverage <50% when both baseline anchors are >=80% visible; there were no such failures.

| Cap | Final main / relocated coverage | Post-relocation bridge proxy intervals | Persistent at 859 |
|---:|---:|---|---|
| -1 | 100.0% / 100.0% | 816–818 (3 frames) | False |
| 352 | 97.5% / 99.4% | 817–819 (3 frames) | False |
| 320 | 97.8% / 99.5% | 815–819 (5 frames) | False |

The 320 bridge proxy begins one frame earlier and ends one later than baseline (two extra frames, 0.067 s at source 30 FPS). The 352 proxy shifts one frame later without extending its duration. Earlier anchor connectivity before relocation is retained in JSON but is not labeled a false bridge. Assistant contact-sheet review at 818/820/859 confirms both food regions at the end and the existing transient chopstick support during manipulation. This is not researcher ground-truth review.

All correction tests use the **same full-state input** at frame 820: the existing native full broccoli proposal plus the accepted baseline same-frame other-food channels. No new segmentation is run to build it. Original `idx_mask=False, force_permanent=True` handling remains unchanged.

| Cap | Permanent tokens before → after → 859 | Corrected final main / relocated coverage | Post-commit minimum component mean / worst IoU |
|---:|---|---:|---:|
| -1 | 920 → 1840 → 1840 | 98.5% / 98.8% | 1.000 / 1.000 |
| 352 | 880 → 1760 → 1760 | 97.2% / 99.3% | 0.956 / 0.938 |
| 320 | 720 → 1440 → 1440 | 97.4% / 99.0% | 0.948 / 0.931 |

Post-commit IoU uses the **corrected full-resolution control**, over frames 820–859. Tokens stayed pinned, both regions survived, and no object disappearance, identity regression or final bridge occurred. Residual boundary differences remain measurable; a permanent-memory API success is not proof of pixel-identical prediction.

## Pareto decision and limitations

| Cap | Full FPS | Minimum component p05 IoU | Worst IoU | Full-pipeline driver GB | Nondominated | Quality / correction pass | Meaningful speed + quality |
|---:|---:|---:|---:|---:|---|---|---|
| -1 | 2.958 | 1.000 | 1.000 | 2.443 | True | True / True | False |
| 352 | 3.071 | 0.911 | 0.878 | 2.347 | True | True / True | False |
| 320 | 3.420 | 0.865 | 0.835 | 1.986 | True | False / True | False |

Selection uses declared conservative reference-fidelity thresholds (mean >=0.95, p05 >=0.90, worst >=0.80 for every component), no missing/identity regression, no final bridge, >=80% final region coverage, retained correction and >=15% aggregate full-pipeline FPS gain. These are selection heuristics, not a validated accuracy standard or application guard. 320 fails the rice mean/p05 reference-fidelity checks; broccoli also falls narrowly below those two thresholds. This is not proof of worse ground-truth accuracy. 352 retains higher fidelity but lacks a consistent meaningful speed gain. Broccoli/correction survival alone does not override the combined checks. The baseline is a control; the promising-candidate flag applies only to reductions.

System-wide swap counters changed by **160.91 MiB in / 369.06 MiB out** across recorded windows. They are not process attribution. The M1/16 GB machine is shared; GPU temperature/frequency and other-application load were not measured or controlled. Randomized per-repetition order reduces systematic bias, but thermal/paging causation cannot be inferred. All repetitions are retained, including the roughly 10% baseline-primary screening variation.
MPS live/driver counters are synchronized stage-boundary samples, not true peaks or additive physical-memory use. No unsupported-operation fallback or allocator error occurred. Model-only masks were packed outside frame timing; full-pipeline retains its original I/O. No claim of a hardware ceiling or guaranteed 5 FPS is made.

## Next experiment

**ROI cropping at the existing food pixel density.** The 320 experiment demonstrates that fewer spatial tokens can accelerate several CUTIE blocks together, while the rice divergence shows the cost of reducing food detail. A future generous plate ROI could remove table/lap/background pixels while retaining food resolution. That is the next hypothesis to benchmark, not a demonstrated speedup or an implemented feature. Crop/correction coordinates and moved-food coverage would require explicit validation. Memory configuration and an isolated mixed-precision MPS compile probe remain later options.

## Reproduction and artifacts

Exact commands and metric definitions: [`benchmarks/CUTIE_RESOLUTION.md`](../../benchmarks/CUTIE_RESOLUTION.md).
Results: `results/cutie_resolution/results.json`, `timings.csv`, `quality.csv`, `quality_aggregate.csv`, `quality_frames.csv`, `pareto.csv`, per-run `measurement.json`/`sweep.json`, saved job orders, frozen screening evidence and `selection.json`.
Side-by-side cached videos and worst/manipulation/final contact images: `results/cutie_resolution/visuals/screening/`; same-commit comparisons: `visuals/corrections/`. Each MP4 uses mp4v and was decoded through all 120 frames. Full-pipeline runs keep their existing videos and mask archives under `final/size_*/<role>/full-pipeline/rep_*/pipeline/`.
Only new resolution-specific benchmark, analysis, rendering/report, manifest, tests and documentation files were added. Production adapter/configuration and existing benchmark source/results remain unchanged.

## Verification

All 51 physical runs completed (6,120 model frames), with zero CPU fallbacks. All parameters, buffers and outputs were on MPS. All 141 pre-existing source/config/test/doc files and the upstream source/checkpoint were preserved.
All **8,640** component masks from final full-pipeline runs match their same-cap screening captures **bit for bit**. Therefore the screening divergence metrics also describe the final outputs. Evidence is in `results/cutie_resolution/integrity.json`.
Focused checks: `.venv/bin/python -m pytest tests/test_cutie_resolution.py tests/test_cutie_profiling.py tests/test_cutie_tracking_experiment.py -q` (9 passed).
