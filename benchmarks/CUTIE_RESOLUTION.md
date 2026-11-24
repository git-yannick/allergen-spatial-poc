# Native CUTIE internal-size benchmark

The production adapter and defaults are untouched. This experiment subclasses the
existing benchmark adapter and sets only the official `InferenceCore` shorter-side
limit immediately before its first step. Image/mask resizing, padding, output
restoration and permanent commits remain the upstream implementation. Weights,
precision, memory cadence, long-term policy, initialization and semantic IDs stay
identical. The complete runtime config is checked against the cached baseline,
allowing only `max_internal_size` to differ.

The exact baseline is **-1 (resize disabled)**. External W×H is **360×640**; its
shorter side is already 360. Requested caps 480, 448, 416 and 384 do nothing at
this input size and are excluded from the timed reduction sweep. The eligible
caps are 352 and 320. Native geometry is:

| Cap | Before padding W×H | Actual encoder W×H |
|---|---|---|
| -1 | 360×640 | 368×640 |
| 352 | 352×625 | 352×640 |
| 320 | 320×568 | 320×576 |

All outputs restore to 360×640. The observed encoder shape is recorded and checked
against this audit. No extra crop or alternative resize is applied.

Run from the repository root, with the existing local model/dependency caches:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m benchmarks.sweep_cutie_resolution \
  --stage screening --output results/cutie_resolution

.venv/bin/python -m benchmarks.analyze_cutie_resolution --output results/cutie_resolution

PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m benchmarks.sweep_cutie_resolution \
  --stage corrections --output results/cutie_resolution

PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m benchmarks.sweep_cutie_resolution \
  --stage final --sizes -1 352 320 --output results/cutie_resolution

.venv/bin/python -m benchmarks.analyze_cutie_resolution --output results/cutie_resolution
.venv/bin/python -m benchmarks.render_cutie_resolution --output results/cutie_resolution
.venv/bin/python -m benchmarks.render_cutie_resolution --stage corrections --output results/cutie_resolution
.venv/bin/python -m benchmarks.report_cutie_resolution --output results/cutie_resolution
```

`--max-internal-size 320` restricts a parent invocation to one size; `--sizes`
selects multiple values. `--manifest` accepts relocatable input/correction paths
in the format of `benchmarks/cutie_resolution.yaml`, which references the existing
`cutie_sequences.yaml`. No private absolute path is hardcoded.

Screening uses two repetitions and synchronized internal diagnostics for image
encoding, memory read, query transformer, affinity/top-k and decoder. Final uses
three repetitions of both original modes, without internal-operation diagnostic
hooks. Compare speed within a stage; screening's extra synchronization perturbs
overlap. All runs use fresh sequential processes, fixed seed, 120 frames and
20 propagation warm-up frames after separate frame-zero initialization. Indices
21–119 supply 99 timed frames. The job order is shuffled separately per repetition
with seed 20261123 and saved in `<stage>_order.json`.

Primary is 0–119 and difficult is 740–859. Broccoli stress is the exact difficult
range with the same initialization. Its CSV/JSON role is explicitly an alias of
the same physical measurements; it receives no extra statistical weight. The
screen has 12 physical runs and final has 36. Because there are only two eligible
non-baseline reductions, correction tests cover baseline plus both (3 runs),
instead of inventing a third reduction or timing an ineffective larger cap.

Model-only packed masks are collected **after** the original processing timer,
kept on CPU and written once at the end. Frame zero preserves the existing
pipeline's reviewed-mask display. Full-pipeline mode retains its existing mask
archives, CSV logs, two-pass rendering and MP4 validation; it adds no mask capture.
The known correction at source 820 uses the **same baseline cached other-food
channels and the same full broccoli proposal for every cap**, with the original
`idx_mask=False, force_permanent=True` logic. Correction timing is secondary.

Analysis runs no model. Every comparison uses all 120 frames, including difficult
manipulation frames; warm-up exclusion applies only to timing. `quality.csv`
contains per-component/per-repetition mean/p05/worst IoU, absolute area differences
in pixels/fraction, centroid displacement in output pixels, disappearances, CC
changes, identity-confusion proxy and merge intervals/durations. Pooled summaries
are in `quality_aggregate.csv`; individual frame metrics are in `quality_frames.csv`.
These are **output divergence from an accepted baseline, not accuracy**.

Connected components count only regions of at least 20 output pixels. A new merge
proxy means one candidate CC covers at least 10% (and at least 20 pixels) of two
separate baseline CCs. Grain/fragment boundary changes can trigger it without a
semantic food merge. Identity confusion is flagged when another reference food's
IoU beats the intended identity with IoU >=0.2. IDs are also checked in the real
tracker metadata.

Broccoli anchors are the two largest baseline regions at 859. Final coverage is
measured independently for each. A required visibility check considers frames
after 798 when the baseline covers >=80% of both anchors; candidate coverage below
50% is flagged. Anchor-bridge events connect >=10% of both anchors in one candidate
CC. Full intervals are retained, but **post-811** intervals are the relevant
relocation diagnostic; earlier anchor connectivity is not necessarily false
bridging. Visual review is required to interpret chopsticks, occlusion and food.

Analysis uses declared conservative screening criteria: each component's mean
IoU >=0.95, p05 >=0.90, worst >=0.80; no disappearance/identity confusion; final
anchor coverage >=0.80; no final anchor bridge; successful permanent correction;
and >=15% aggregate full-pipeline speed gain. These are experiment-selection
heuristics, not a validated quality standard and not application guard logic.
Mean IoU and FPS alone cannot pass the mandatory stress/correction checks.

`pareto.csv` compares FPS, latency, sampled driver memory and component fidelity.
Nondominance uses higher FPS, higher minimum component p05 IoU and lower driver
allocation. The pooled overall FPS is the harmonic mean of the two equal-length
sequence FPS values, without counting the broccoli alias again.

MPS timing boundaries synchronize before/after GPU work, only in benchmark code.
The same `PYTORCH_ENABLE_MPS_FALLBACK=0` check remains enforced. Live/driver memory
are stage-boundary allocator samples, not true instantaneous peaks or additive
physical-memory counters. `vm_stat` before/after each run exposes system-wide
paging; it does not attribute paging to CUTIE. M1 GPU temperature/frequency and
other applications are not controlled or measured, so timing variance cannot be
assigned to thermal throttling from these data. Randomized order mitigates bias.

Completed runs are never overwritten, and resume checks the code/manifest/order
fingerprint. Use a new output root for a fresh experiment. JSON contains raw and
aggregated measurements, all frame timings, quality summaries, correction evidence,
selection criteria and limitations. Comparisons are cached MP4/mp4v videos with
120 decoded frames, semantic labels, stable IDs and source frame numbers. The
`visuals/` directory also has contact images around the hardest frames.
