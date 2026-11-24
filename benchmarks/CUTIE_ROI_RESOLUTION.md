# B_10 plus internal resolution benchmark

Run from the repository root using the existing environment/model caches. No new
dependencies, clips or masks are needed. The neutral paths, source/checkpoint pins
and initialization mapping are in `cutie_sequences.yaml`; geometry/caps and accepted
native-B mask references are in `cutie_roi_resolution.yaml`.

B_10 is **xywh (0,48,360,464)**, half-open **xyxy [0,48,360,512]**. The base
plate/workspace **[0,96,360,464]** is a different rectangle. All coordinates refer
to the accepted full 360×640 W×H tracking view, after its existing source resize.

```bash
.venv/bin/python -m benchmarks.validate_cutie_roi_resolution

PYTORCH_ENABLE_MPS_FALLBACK=0 caffeinate -i .venv/bin/python \
  -m benchmarks.benchmark_cutie_roi_resolution --stage screening

.venv/bin/python -m benchmarks.analyze_cutie_roi_resolution
```

Screening runs -1,352,336,320,304,288, two repetitions each on primary 0–119
and difficult 740–859, model-only with detailed synchronized nested probes.
Broccoli stress is the difficult clip analyzed separately, not another timed run.
Jobs are shuffled per repetition with saved seed 20261125. Every worker is a fresh
process, runs alone on MPS, and fails if fallback is not explicitly disabled.

After screening, choose two downscales using both quality and speed. Record the
reason in `results/cutie_roi_resolution/selection.json`. The final command uses
`--variants B_native <candidate_1> <candidate_2> C_native`; corrections use
`--variants B_native <three_fastest_downscales>`, plus selected candidates when
not already covered. Exact executed commands will appear below after selection.

```bash
.venv/bin/python -m benchmarks.analyze_cutie_roi_resolution
.venv/bin/python -m benchmarks.render_cutie_roi_resolution
.venv/bin/python -m benchmarks.report_cutie_roi_resolution
```

Use a fresh `--output` root for a repeat with different code/settings; completed
proofs are retained rather than overwritten. The order file fingerprints the
existing inference, instrumentation, manifest and driver. Do not run tests,
quality analysis or rendering concurrently with the timed GPU workers.

Final runs have three fresh repetitions in both model-only/full-pipeline modes.
First-frame initialization is separate; frames 1–20 warm up, frames 21–119 are
timed (99), all 120 are evaluated for quality. Full-pipeline includes the existing
two-pass writer/render/validation behavior. Mask capture uses the existing factory
after model-only timers; full-pipeline uses its normal mask cache. No CUTIE
inference implementation is copied or changed. Only upstream `max_internal_size`
is set before step zero. Model/AMP/memory/correction settings remain identical.

Raw worker JSON/proofs/logs and mask caches are under
`results/cutie_roi_resolution/{screening,final,corrections}/<variant>/<role>/<mode>/rep_XX/`.
Aggregated artifacts are `results.json`, `timings.csv` (one row per physical run),
`timing_frames.csv`, `quality.csv`, `quality_frames.csv`, `decision.csv`,
`coordinate_validation.json`, `coordinate_resolution.json`, `integrity.json`,
`recommended_roi_resolution.yaml`, and `native_B_vs_selected.mp4`.

Quality is divergence from accepted native B_10, not ground truth. The corrected
runs use corrected native B as the divergence reference. All food metrics, CC
changes, merge intervals and broccoli-region/bridge proxies are retained. The
policy is in `analyze_cutie_roi_resolution.py`; no runtime guard logic is added.

MPS timings synchronize around accelerator-dependent sections. Nested screening
timers overlap and add fences; use the fresh final stage for comparative FPS.
Live/driver allocation values are sampled counters, not true physical-memory
peaks. Paging deltas cover the **whole worker** (including initialization,
warm-up/export), are system-wide, and cannot establish steady-frame attribution.

The recommended YAML is **inactive**: active `roi.enabled: false`,
`max_internal_size: -1`. Candidate geometry is informational and benchmark-only.
No production code/default changes. The new camera must arrive and be mounted;
a researcher must define/visually verify workspace and full movement coverage,
then rerun validation before any application activation.

## Exact selected runs

Screening selected **B_320 and B_288**: the two fastest quality-passing downscales.
B_304 failed difficult rice/broccoli mean IoU and broccoli p05. Correction checks
include native B plus the three fastest downscales, including rejected B_304.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 caffeinate -i .venv/bin/python \
  -m benchmarks.benchmark_cutie_roi_resolution --stage corrections \
  --variants B_native B_288 B_304 B_320

PYTORCH_ENABLE_MPS_FALLBACK=0 caffeinate -i .venv/bin/python \
  -m benchmarks.benchmark_cutie_roi_resolution --stage final \
  --variants B_native B_320 B_288 C_native

.venv/bin/python -m benchmarks.analyze_cutie_roi_resolution
.venv/bin/python -m benchmarks.verify_cutie_roi_resolution \
  --snapshot /tmp/cutie_roi_resolution_before.json
.venv/bin/python -m benchmarks.render_cutie_roi_resolution
.venv/bin/python -m benchmarks.report_cutie_roi_resolution
```

The optional snapshot path audits this session's pre-existing files; it is not
required to run the benchmark or validate masks on another checkout.
