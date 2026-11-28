# CUTIE baseline profiling

This directory contains optional research benchmarks and past optimization experiments. It is not required to install or run the current live study; use [Getting started](../docs/GETTING_STARTED.md). Historical measured reports are indexed in [the research archive](../docs/archive/README.md). Alternative-backend dependency files are isolated under `benchmarks/requirements/`.

This harness observes the existing `CutieSmallTracker` and, in full-pipeline mode,
calls the existing `run_continuous_tracking` unchanged. It does not replace CUTIE
logic or register a new application backend. No dependency installation is needed
beyond the existing Cutie evaluation environment/cache.

Run from the repository root on the MPS-enabled Mac:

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

`caffeinate -i` is the macOS sleep inhibitor; omit it on other systems. The harness
also uses the existing `CLOCK_UPTIME_RAW` active clock on macOS, excluding system
sleep. MPS must actually be available; sandboxed shells can hide GPU access.
The fallback variable must be explicitly `0` before Python starts. An unsupported
operation fails the run instead of silently enabling fallback or switching devices.

`benchmarks/cutie_sequences.yaml` is the neutral input manifest. All input/cache
paths resolve relative to that file. It exposes application config, source,
dependency cache, checkpoint and per-sequence video/initialization paths, bounds,
and hashes. Supply `--config /path/to/manifest.yaml` when moving the data; optional
`--video /path/to/input.mp4` overrides the shared video. Existing initialization
checks still reject mismatched frames, source hashes, labels or mask geometry.
No private absolute input path is hardcoded in benchmark source/config. Actual
resolved paths are recorded as run provenance in local output files.

| Benchmark role | Existing source frames | Initialization |
|---|---|---|
| primary | 0–119 | Existing reviewed full masks at frame 0 |
| difficult | 740–859 | Existing cached frame-740 state used by prior comparisons |
| broccoli_stress | 740–859, alias of difficult | The same frame-740 masks |

The repository has two distinct benchmark clips, not three. The prior broccoli
stress case (relocation around 798–840, final check 859) is part of the difficult
clip. All three roles get their own three fresh repetitions, but the alias is not
independent evidence or a new easier clip. There are no automatic corrections in
these zero-intervention baseline runs.

The official checkpoint and runtime configuration are unchanged: small/generic,
one four-object `InferenceCore`, MPS mixed float16/explicit float32, full reviewed
masks, 360×640 external input and 368×640 padded internally, original memory
settings, no frame skipping. Source/checkpoint pins are checked before each run.

## What each mode measures

- **model-only:** predecode/resize the existing clip into CPU RGB-size BGR frames
  before timing; call the existing adapter on every frame. Timings include BGR to
  RGB, tensor preparation/normalization, CPU-to-MPS transfer, `InferenceCore.step`,
  official probability-to-ID mask conversion, MPS-to-CPU transfers, finite/ID
  checks, `FoodComponent` conversion and existing lightweight adapter diagnostics.
  No video/overlay, UI, CSV log, mask archive, result writing or verification hash
  calculation enters these per-frame timers. CPU predecode time is retained as
  an excluded setup counter and in total runtime. At 120 frames this CPU cache is
  approximately 83 MB; there is no extra MPS frame cache.
- **full-pipeline:** call the current headless offline pipeline, including video
  decoding/resizing, the same adapter, diagnostics CSV, compressed per-frame mask
  archives/manifests, progress logging, summary JSON and existing renderer. The
  renderer releases the model, rereads the source and masks, annotates the video,
  writes MP4, then decodes every output frame to validate it. It does not render
  inline or update a UI. Those existing two-pass semantics are preserved.

Full-pipeline frame time is tracking-pass wall time plus the corresponding export
frame wall time. Shared export registry loading, encoder finalization and MP4
validation, and shared result writing are amortized over all processed frames.
Their raw totals remain available. File opening, hashing/initial-mask preparation,
model loading and cleanup remain separately outside steady-state frame timings;
they are included in total active runtime. Export time is offline throughput,
not live display latency. Per-frame CSV/log writes and progress messages are
timed; buffered flush/accounting overhead is included in wall time even where
it has no individual stage name.

Each repetition runs in a **fresh subprocess**, sequentially, with a fixed seed.
The order of the two modes alternates across repetitions. Frame 0 creates the
initial permanent memory and is reported separately from model loading. The next
20 propagation frames are warm-up (indices 1–20). They still advance CUTIE's
memory normally. Indices 21–119 give **99 measured frames per repetition**.
No warm-up frame is replayed and no memory is reset before measurement.

GPU-dependent spans drain MPS immediately before timer start and immediately
before timer stop. Input `.to('mps')`, inference, official mask conversion and
output transfer are distinct spans. CPU-to-MPS transfer stays separately visible
inside tensor preparation; the residual preparation time includes normalization.
Timers are exclusive for nested spans. `preprocessing`,
`transfer_and_postprocessing` and `rendering_and_logging` are convenience totals;
do not add them again to their constituents. Total frame wall time also captures
instrumentation, queue-drain and Python overhead not assigned to named stages.

Benchmark-only scoped tracing selects the existing adapter's source-line
boundaries and wraps existing I/O functions. CUTIE internals are not line-traced.
The source boundary checks fail if the expected adapter/pipeline structure moves.
Patches/tracing restore on exit, including exceptions. No synchronization is added
to application code. Synchronized timings perturb overlap and are a diagnostic
baseline, not a replacement for the previous uninstrumented 2.66/3.08 FPS figures,
which included cold model/state initialization and no excluded warm-up.

## Output and statistics

- `results/cutie_profile/results.json`: combined machine-readable results,
  configuration, versions, device evidence, input hashes, all repetition and
  frame records, plus pooled stage summaries.
- `summary.csv`: one row per role/mode/repetition, FPS, frame percentiles,
  initialization/runtime/memory and stage p50/p95.
- `terminal_summary.txt`: the same concise summary printed in the terminal.
- `frames.csv`: optional `--per-frame` output, including initialization/warm-up
  flags, source indices, totals and stages in seconds.
- `<role>/<mode>/rep_0N/measurement.json` and `runtime.log`: individual runs.
- Full-pipeline runs additionally keep their normal masks, diagnostics and video
  under `<role>/full-pipeline/rep_0N/pipeline/`.
- `correctness.json` and `verification/`: separate mask-equivalence check.

Per-repetition effective FPS is measured-frame count divided by summed frame
time. Summary mean/median FPS are arithmetic mean/median across repetitions;
pooled frame records supply mean time and p50/p95/p99. Instantaneous frame FPS
mean/median are also recorded with explicit names. CUTIE percentage is summed
`InferenceCore.step` time divided by measured total, not GPU utilization.

MPS live and driver allocations are sampled at synchronized stage boundaries.
If PyTorch lacks a true peak-memory API, results explicitly say so; transient
within-stage peaks may be missed. The two counters must not be added together.
System-wide `vm_stat` before/after counters expose paging activity, without
claiming process attribution. Total runtime includes initialization and cleanup;
the parent runtime also includes worker startup.

Completed measurements are never overwritten. An interrupted parent can resume
only with the same input manifest/settings/harness fingerprints. To run another
baseline, choose a fresh `--output`. To regenerate JSON/CSV/terminal summaries
from measurements without any model calls:

```bash
.venv/bin/python -m benchmarks.profile_cutie \
  --summarize-only --per-frame --output results/cutie_profile
```

The separate correctness pass runs six deterministic existing primary frames
through the normal adapter, observed model-only path and observed full pipeline
in separate processes. It compares all four semantic IDs, binary-mask hashes
and shapes for frames 1–5, plus the complete resolved CUTIE configuration.
Frame 0 is initialization: the normal pipeline displays the reviewed input masks,
while the adapter internally processes their four channels to establish memory.
It is not used as a false normal-output equivalence comparison. Exact equality
on this fixed environment does not promise bitwise reproducibility across other
PyTorch/macOS/Metal versions.

Permanent-memory correction stays entirely in the existing adapter `_forward`:
load the existing full broccoli proposal and cached same-frame other components,
commit the complete four-channel state with `idx_mask=False, force_permanent=True`.
The observer executes those same source lines if enabled. This benchmark neither
enables a correction nor changes initialization/correction/memory logic. The prior
validated correction results remain intact; this baseline's equivalence check
covers normal zero-intervention propagation, not a newly validated correction UI.

For the separate internal diagnostic (serialized substage attribution, **excluded
from the two baseline modes and their headline FPS**):

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m benchmarks.profile_cutie \
  --worker --role primary --mode model-only --detail --warmup 20 \
  --output results/cutie_profile_internal
```

This wraps the actual image encoder, key projection, memory read, decoder, mask
encoder and memory add methods with synchronized timers. It changes no calls or
configuration. These more strongly serialized timings cannot be substituted for
the baseline FPS. Do not run it concurrently with the baseline.

To split the memory-read block into affinity similarity/top-k, value assembly,
dense value readout, pixel fusion and query-transformer operations:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m benchmarks.profile_cutie_read \
  --worker --role primary --mode model-only --detail --warmup 20 \
  --output results/cutie_profile_read
```

This is another separate, more serialized diagnostic, not an additional baseline
mode. Parent/child times overlap; operation functions also used in consolidation
include those calls. Do not add all nested operation times to their parents.
