> **Historical research record.** Measurements and implementation statements below describe that recorded stage, not current installation instructions. Use [Getting started](../GETTING_STARTED.md) and [Project overview](../PROJECT_OVERVIEW.md) for the live CUTIE study. Referenced local results are not included in Git.

# CUTIE-Small synchronized baseline

This experiment measures the existing implementation before optimization. The
production application, CUTIE adapter, weights, runtime configuration, padding,
memory policy, mask outputs and correction logic are unchanged.

## Scope and implementation map

| Operation | Existing implementation | Benchmark observation |
|---|---|---|
| Config / checkpoint / MPS model initialization | `src/cutie_tracking_experiment.py:68`, `:101` | Existing model-load counter, separate from first-frame memory initialization |
| One four-object `InferenceCore` | `src/cutie_tracking_experiment.py:102` | Actual config and parameter/buffer/output placement recorded |
| Decode and tracking-size resize | `src/video_source.py:52`, `src/tracking_source.py:36` | Real source reads; excluded from model-only frame timers |
| RGB, tensor preparation / normalization / upload | `src/cutie_tracking_experiment.py:116` | CPU preparation and synchronized input transfer measured separately |
| `InferenceCore.step` | `src/cutie_tracking_experiment.py:145` | Synchronized complete call, retaining existing mixed-precision contexts |
| ID-mask conversion and downloads | `src/cutie_tracking_experiment.py:148`, `:151` | Official conversion, probability/label downloads and CPU component construction |
| Log / per-frame mask archive writes | `src/continuous_tracking.py:178` | Existing CSV, compressed archives, manifests and progress logs |
| Overlay, MP4 writing and output validation | `src/benchmarking/tracking_rendering.py:195` | Actual second-pass renderer, including decoding every output frame |
| Permanent correction | `src/cutie_tracking_experiment.py:123` | Existing full-state `force_permanent=True` branch remains untouched; not enabled in zero-intervention baseline |

The harness in `benchmarks/` executes these original functions. It does not copy
CUTIE inference, add model calls, create another tracker per component or register
an application backend. Scoped wrappers and narrow source-boundary tracing live
only in benchmark code and restore on exit. Expected boundary changes fail
explicitly rather than silently measuring another operation.

## Method

M1 / 16 GB; existing PyTorch 2.9.0 MPS, mixed float16/explicit float32;
`PYTORCH_ENABLE_MPS_FALLBACK=0`. The official small checkpoint and source commit
are hash/pin checked. No new dependency was installed.

Each of three roles runs both modes three times in fresh subprocesses, sequentially.
Mode order alternates across repetitions. Each run executes all 120 frames;
frame zero initializes permanent memory, frames 1–20 warm up while updating memory
normally, and frames 21–119 provide **99 measured frames**. There is no reset,
frame skipping or correction. This gives **297 measured frames per role/mode**.

| Role | Existing video frames | Initialization |
|---|---|---|
| primary | 0–119 | Existing reviewed frame-zero masks |
| difficult | 740–859 | Existing cached frame-740 masks |
| broccoli_stress | 740–859 | Alias of the difficult clip, including relocation and final frame 859 |

The third role is repeated measurement of the existing broccoli stress case,
not an independent third clip. No new clip or initialization was created.
`benchmarks/cutie_sequences.yaml` contains relocatable relative input paths.
External geometry remains 360×640; CUTIE's existing stride padding is 368×640.

**Model-only** predecodes/resizes the input to CPU outside frame timing, then times
the original adapter's complete processing. It excludes file writing, rendering,
UI, CSV logging and verification hashes. **Full-pipeline** executes the original
offline two-pass `run_continuous_tracking`, including frame decode, persistence,
CSV/progress logging, rereading frames/masks, overlay, MP4 encoding and full output
validation. No UI exists in this experimental path.

Full-pipeline per-frame time is its actual tracking-pass time plus corresponding
export-pass time. Shared registry reads, writer finalization, output validation
and result writes are amortized over processed frames; raw totals are retained.
Initial input validation/hash/setup, model load, first-frame initialization and
cleanup are excluded from steady FPS but included in total runtime. Full-pipeline
throughput describes offline processing, not live UI latency.

All MPS-dependent spans synchronize immediately before starting and stopping the
timer. Full frame timers also synchronize. No synchronization was added to normal
application code. The active clock excludes system sleep; `caffeinate -i` inhibits
idle sleep during runs. These synchronized, warmed timings are not directly
comparable to the older 2.66/3.08 FPS figures, which included cold initialization.

FPS per repetition is measured frames divided by their total time. Reported
mean/median FPS are across repetitions; frame p50/p95/p99 are pooled over 297
frames. CUTIE share is elapsed `step` time divided by measured full-frame time,
not GPU utilization. Nested stage timers are exclusive; convenience grouped stages
must not be added again to their constituents.

MPS live/driver allocations are sampled at synchronized stage boundaries. This
PyTorch runtime lacks a true MPS peak-memory API: transient within-stage peaks can
be missed. Live and driver counters are not additive. System-wide paging counters
are retained; they do not establish which process caused paging.

## Exact commands

From the repository root:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m benchmarks.profile_cutie \
  --verify --output results/cutie_profile

PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m benchmarks.profile_cutie \
  --config benchmarks/cutie_sequences.yaml \
  --warmup 20 --repetitions 3 --per-frame \
  --output results/cutie_profile
```

## Correctness

The separate six-frame primary check compares the normal uninstrumented adapter
with observed model-only and observed full-pipeline paths in separate processes.
All four component masks on frames 1–5 match **bit for bit**, including semantic
IDs and shapes. The complete resolved runtime configuration also matches.
Frame zero is correctly treated as initialization: the normal pipeline displays
the reviewed masks while the adapter processes them internally to establish memory.

This is local binary-mask equivalence on the fixed PyTorch/macOS stack, not a
promise of determinism across different Metal/PyTorch versions. The test covers
zero-intervention propagation. Existing permanent-memory correction is untouched;
the previous successful full-state commit diagnostic remains in its original cache.

## Results

The completed tables and interpretation below are generated from the recorded
repetitions, without rerunning inference.

| Role | Mode | Mean FPS | Median FPS | Mean frame ms | p50 ms | p95 ms | p99 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| primary | model-only | 3.366 | 3.362 | 297.11 | 279.47 | 395.08 | 443.12 |
| primary | full-pipeline | 2.918 | 2.922 | 342.75 | 324.40 | 446.39 | 493.22 |
| difficult | model-only | 3.349 | 3.348 | 298.63 | 282.20 | 402.89 | 447.30 |
| difficult | full-pipeline | 2.893 | 2.916 | 345.79 | 326.64 | 454.41 | 496.81 |
| broccoli_stress | model-only | 3.328 | 3.338 | 300.50 | 283.53 | 404.22 | 444.02 |
| broccoli_stress | full-pipeline | 2.914 | 2.927 | 343.22 | 325.98 | 447.82 | 482.96 |

All stage entries below are **p50 / p95 in milliseconds**. Each row pools
the 297 measured frames from three repetitions. Transfer/postprocessing combines
input upload, official mask conversion, output download and CPU mask conversion.
Rendering/logging excludes file encoding/persistence, which remain separate stages
and are included in total frame time.

| Role | Mode | CUTIE step | Preprocessing | Transfer/postprocessing | Rendering/logging | CUTIE share |
|---|---|---:|---:|---:|---:|---:|
| primary | model-only | 264.20 / 379.42 | 0.74 / 1.02 | 14.21 / 14.94 | 0.00 / 0.00 | 94.8% |
| primary | full-pipeline | 266.61 / 382.23 | 3.58 / 3.82 | 14.37 / 15.18 | 14.51 / 15.18 | 82.9% |
| difficult | model-only | 266.01 / 384.66 | 0.90 / 1.06 | 14.29 / 15.23 | 0.00 / 0.00 | 94.7% |
| difficult | full-pipeline | 268.77 / 394.43 | 3.60 / 3.88 | 14.37 / 15.99 | 14.37 / 15.10 | 83.1% |
| broccoli_stress | model-only | 268.12 / 387.65 | 0.74 / 1.02 | 14.32 / 16.00 | 0.00 / 0.00 | 94.7% |
| broccoli_stress | full-pipeline | 268.02 / 388.70 | 3.61 / 3.81 | 14.44 / 15.85 | 14.41 / 15.03 | 83.0% |

| Role | Mode | Mean model load s | Mean first-frame initialization s | Runtime per repetition s | Sampled MPS live / driver MB |
|---|---|---:|---:|---|---:|
| primary | model-only | 0.746 | 0.483 | 37.72 / 37.24 / 37.14 | 322.2 / 2411.6 |
| primary | full-pipeline | 0.758 | 0.485 | 42.93 / 43.39 / 43.12 | 322.2 / 2411.6 |
| difficult | model-only | 0.763 | 0.488 | 37.69 / 37.34 / 37.86 | 322.2 / 2411.6 |
| difficult | full-pipeline | 0.761 | 0.489 | 43.54 / 43.55 / 44.57 | 322.2 / 2401.1 |
| broccoli_stress | model-only | 0.763 | 0.493 | 37.43 / 37.68 / 38.08 | 322.2 / 2401.1 |
| broccoli_stress | full-pipeline | 0.757 | 0.481 | 43.55 / 43.42 / 43.93 | 322.2 / 2411.6 |

The parent baseline took **740.055 active seconds (12 min 20 s)**, executing
**2,160 model frames**, of which **1,782** enter steady-state summaries.
Worker totals include their framework/setup/model/cleanup time. Model-load
counters describe construction/checkpoint load/MPS transfer after the harness
has imported PyTorch; framework import remains included in worker total runtime.

### CUTIE internal stages (separate diagnostic)

The first additional primary diagnostic retains the same 120-frame trajectory
and 20-frame warm-up, but additionally synchronizes actual internal methods.
Its step mean is 298.15 ms. These more serialized timings are **not** used
for baseline FPS or the tables above.

| Existing method | Mean ms/frame | p50 ms | p95 ms | Share of diagnostic step time |
|---|---:|---:|---:|---:|
| `read` | 148.29 | 140.14 | 185.57 | 49.7% |
| `segment` | 78.58 | 78.39 | 80.37 | 26.4% |
| `encode_image` | 35.73 | 35.39 | 39.84 | 12.0% |
| `encode_mask` | 23.82 | 0.00 | 123.09 | 8.0% |
| `transform_key` | 7.96 | 7.70 | 9.11 | 2.7% |
| `add_memory` | 2.17 | 0.00 | 9.06 | 0.7% |

`encode_mask` and `add_memory` averages include zero on frames without a
scheduled memory write. The 19 memory-update frames among measured frames
take about 124.09 ms each in `encode_mask`, explaining recurring long frames.
The original cadence remains unchanged.

A second narrow diagnostic splits the largest memory-read block. It measures
the original calls, not replacement operators. Parent/child times overlap;
similarity/top-k helpers also include their occasional consolidation calls.

| Memory-read operation | Mean ms/frame | p50 ms | p95 ms |
|---|---:|---:|---:|
| `query_transformer` | 61.18 | 60.85 | 65.44 |
| `affinity_topk_softmax` | 35.47 | 32.27 | 60.21 |
| `pixel_fusion` | 19.75 | 19.48 | 21.18 |
| `affinity_similarity` | 11.31 | 11.02 | 17.05 |
| `dense_value_readout` | 10.49 | 10.15 | 13.67 |
| `assemble_values` | 1.86 | 1.53 | 4.01 |

### Bottleneck and runtime findings

**CUTIE inference is the main bottleneck:** 94.7–94.8% of model-only time
and 82.9–83.1% of full-pipeline time. The largest inclusive internal stage is
`MemoryManager.read` (about 142–148 ms, roughly half of step time). That is
not synonymous with a dense memory multiply: query-transformer work is about
61 ms, affinity top-k/softmax 35 ms, fusion 20 ms, similarity 11 ms and dense
value readout 10 ms in the nested diagnostic.

The segment/decoder block costs roughly 77–79 ms; image encoding is only
35–36 ms. Periodic mask encoding causes latency spikes but is about 24 ms
per frame after amortization. Optimizing only video export/logging cannot
reach 5 FPS: eliminating measured pipeline overhead yields only about
14–16% more FPS at this baseline.

No unsupported MPS operation, automatic CPU fallback or unintended CPU model
placement occurred. All 267 parameter tensors, 94 buffers and 120 prediction
outputs per run were on MPS. The existing adapter already synchronizes and
downloads masks each frame. Benchmark-only extra fences make asynchronous
work attributable to stages; elapsed time is not Metal kernel occupancy.

Input-transfer p50 is 0.70–0.85 ms and output-transfer p50 1.40–1.44 ms.
Official ID-mask conversion is about 11.2 ms. These are smaller costs than
the inference blocks; no anomalous host/device transfer stall was identified.

Observed live MPS allocation was 322.2 MB; driver allocation was at most
2,411.6 MB. The higher live sample than the prior frame-end-only 212 MB
measurement reflects sampling while the forward/autocast context is still
active; it does not establish a memory regression. No allocator failure occurred.
System-wide swap counters advanced by 301 pages in / 2524 pages out
(4.70 / 39.44 MiB) across the worker windows.
Other applications were not isolated, so these observations are not a claim
of a hardware ceiling or process-attributed paging. The slowest difficult
full-pipeline repetition was 2.83 FPS; all repetitions remain in the summary.

### Single optimization to test next

**Test `torch.compile` on the fixed-shape `CUTIE.segment()` decoder block only.**
This includes the mask decoder, sensory update, final aggregation and upsampling.
It is the largest individually measured neural block averaged over frames at
77–79 ms/frame, versus 61 ms for the query transformer and 35 ms for the
image encoder. Its fixed four-object geometry makes it a contained target
for compilation/fusion without changing the memory bank, update cadence,
permanent masks, weights or resolution. The installed PyTorch includes MPS
Inductor/Metal code generation; actual decoder-block compilation compatibility
and speedup have **not** been tested or assumed. Future evaluation must
separate cold compilation cost, repeat these modes and recheck masks.
**No optimization was implemented in this task.**

## Additional exact diagnostic and verification commands

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m benchmarks.profile_cutie \
  --worker --role primary --mode model-only --detail --warmup 20 \
  --output results/cutie_profile_internal

PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m benchmarks.profile_cutie_read \
  --worker --role primary --mode model-only --detail --warmup 20 \
  --output results/cutie_profile_read

.venv/bin/python -m pytest tests/test_cutie_profiling.py tests/test_cutie_tracking_experiment.py -q
```

## Artifacts and changed files

- `results/cutie_profile/results.json`: full machine-readable runs and aggregate statistics.
- `results/cutie_profile/summary.csv`: 18 repetition rows with stage percentiles.
- `results/cutie_profile/frames.csv`: 2,160 frame rows with warm-up/initialization flags.
- `results/cutie_profile/terminal_summary.txt`: concise printed summary.
- `results/cutie_profile/correctness.json`, `integrity.json`: equality and preservation evidence.
- `results/cutie_profile/<role>/full-pipeline/rep_0N/pipeline/`: original pipeline outputs and validated MP4s.
- `results/cutie_profile_internal/` and `results/cutie_profile_read/`: separately labeled diagnostics.

Added only `benchmarks/__init__.py`, `benchmarks/profile_cutie.py`,
`benchmarks/cutie_timing.py`, `benchmarks/profile_cutie_read.py`,
`benchmarks/cutie_sequences.yaml`, `benchmarks/README.md`,
`tests/test_cutie_profiling.py` and this report. No pre-existing file was changed.
The five focused tests pass. In addition to the short real-MPS equality test,
all **120 frames × 4 masks** in the first full-pipeline repetition of each
distinct clip match its prior cached CUTIE outputs exactly (**960 masks**,
zero mismatches). Every original runtime config and initialization hash
matches. Hash checks preserve all 135 pre-existing source/config/test/doc
files captured before this task, and the upstream CUTIE source tree is clean.
