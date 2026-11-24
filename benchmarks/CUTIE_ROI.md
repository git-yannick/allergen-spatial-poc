# Fixed native-pixel CUTIE ROI

The Cutie adapter accepts an optional `roi` in its existing
`tracking.cutie_experiment` settings. Its default is disabled. The normal experiment controllers,
SAM2, sampling, sensor, conditions, history and change detection are unchanged.

The existing dedicated Cutie CLI can consume a researcher-defined YAML directly:

```yaml
roi:
  enabled: true
  x: 0
  y: 48
  width: 360
  height: 464
```

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
python -m tools.benchmark_cutie --segment difficult \
  --roi-config path/to/roi.yaml --output results/my_fixed_roi
```

Choose a new output root for different geometry. Cached runs are checked against
the requested ROI, including disabled/default geometry. The example geometry is
specific to this lunch recording, not a detector or a default for other meals.
The benchmark's setup is in `benchmarks/cutie_roi.yaml`; its saved rectangles
are used unchanged for the entire primary and difficult clips.

Coordinates are pixels of the **full frame delivered to the tracker**. On this
benchmark that is the accepted 360×640 working view. Its existing source resize
from the phone recording remains identical to the reference. ROI introduces no
additional resampling: BGR/RGB pixels and full initialization/correction masks are
sliced at the same integer rectangle. `max_internal_size=-1` remains enforced;
only native model padding is applied. An ROI clipping an initialization mask is
rejected before model loading.

The original full-state correction is assembled in full-frame coordinates, then
all four channels are cropped together. Predictions are embedded into full-sized
masks with zero background outside the ROI. Thus normal SampleEvents, bounding
boxes, component-relative history, normalized frame positions, logging, RGB
BEFORE/AFTER comparisons and visualization continue using full-frame coordinates.
The full RGB frame stays available outside the model. No dynamic following,
frame skipping, memory change, new model or compile probe is introduced.

`src/tracking_roi.py` provides translation-only point, half-open box, mask/channel
and typed SampleEvent helpers. The normal controllers never receive ROI-local
events; the helpers support an explicitly local input device. Historical evidence
references and arbitrary comparison metadata retain their own referenced-state
coordinate system. Converting typed event geometry to local and back preserves
the complete event; component-relative coordinates are translation invariant.
Integer points/boxes and supported masks round-trip exactly. A full mask can
round-trip through a crop only when its foreground is contained inside the ROI.

The setup workspace is `[0,96,360,464]` (xyxy) around the complete recorded plate.
Accepted food support across both complete clips is `[2,138,342,439]`. All tested
crops preserve every accepted mask pixel. The 20% and 10% margins are per side of
the workspace, clipped to the existing frame and expanded to vertical stride-16
boundaries. The minimal-safe crop adds 16 pixels per side to the workspace.
These are offline setup/audit values, never an automatic runtime ROI detector.

| Name | Fixed x,y,width,height | Encoder W×H | Pixel reduction |
|---|---|---|---:|
| full | disabled | 368×640 | 0% |
| A_20 | 0,16,360,528 | 368×528 | 17.5% |
| B_10 | 0,48,360,464 | 368×464 | 27.5% |
| C_safe | 0,80,360,400 | 368×400 | 37.5% |

All retain the full existing image width. Vertical clearance beyond the accepted
food trajectory is respectively 122/105, 90/73 and 58/41 pixels (top/bottom).
The original recording already limits horizontal movement; ROI adds no horizontal
restriction. A different camera or study workspace needs a researcher setup check.

Reproduce from the repository root with existing model/dependency caches:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m benchmarks.benchmark_cutie_roi \
  --stage profile --output results/cutie_roi

PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m benchmarks.benchmark_cutie_roi \
  --stage corrections --output results/cutie_roi

PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m benchmarks.benchmark_cutie_roi \
  --stage final --output results/cutie_roi

.venv/bin/python -m benchmarks.analyze_cutie_roi --output results/cutie_roi
.venv/bin/python -m benchmarks.render_cutie_roi --output results/cutie_roi
.venv/bin/python -m benchmarks.report_cutie_roi --output results/cutie_roi
```

Profiling has one nested diagnostic pass per ROI and clip; final has three fresh
repetitions in both model-only and full-pipeline modes for all four configurations.
The two input clips remain 0–119 and 740–859. Every run processes 120 frames,
separately reports initialization, naturally warms the next 20 frames and measures
indices 21–119 (99 frames). ROI restoration is inside the processing timer;
packed-mask capture is outside model-only timing. Final mode adds no capture.
MPS work is synchronized only in benchmark instrumentation. Internal diagnostic
fences are excluded from final FPS. Order is shuffled per repetition with saved
seed 20261124. No models run concurrently.

Quality reuses the previous output-divergence/CC/centroid/identity/anchor checks.
It compares all 120 frames to accepted cached outputs, which are **not ground
truth**. Selection requires mean/p05/worst component IoU >=0.95/0.90/0.80, no empty
or confused identities, both broccoli regions retained, no persistent bridge,
at most two extra bridge-proxy frames, successful permanent correction and >=15%
aggregate full-pipeline FPS improvement. Of passing candidates, choose the largest
ROI within 10% of the fastest. The 4-FPS target is desirable, not a hard cutoff
that overrides the safer-margin preference. These are analysis criteria, not
runtime guard logic or calibrated segmentation-accuracy claims.

MPS memory is sampled at completed stage boundaries; a true MPS peak API is not
available in this runtime. Driver and live counters are not additive physical RAM.
`vm_stat` records system-wide paging; M1 GPU temperature/frequency and other apps
are not controlled. All valid timing repetitions are retained. Any known overlap
with local test housekeeping is recorded, archived separately and replaced.

Full-pipeline timing includes its existing exporter and output-decode validation.
Those necessary per-run measurement exports are discarded after timing; only the
single requested full-frame-versus-best-ROI comparison movie is retained. PNG
snapshots around manipulation/final frames come from that same comparison.
