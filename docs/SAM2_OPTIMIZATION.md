# SAM 2 tracking: measured study preset

This work targets tracking reliability and runtime only. The [architecture overview](PROJECT_OVERVIEW.md) remains authoritative; [SAM2_TRACKING.md](SAM2_TRACKING.md) describes initialization, controls and the official predictor integration. No recognition model, MealState logic, sensor simulation, dataset preparation/evaluation or optical-flow algorithm was changed. Existing reviewed lunch masks initialize all measurements; Grounding DINO/image segmentation is not run.

## Recommended workstation preset

Use [configs/lunch_sam2_study.yaml](../configs/lunch_sam2_study.yaml) on the tested Apple M1 / 16 GB Mac. It selects:

```yaml
device: auto
tracking:
  backend: sam2_video
  max_dimension: 640
  sam2:
    size: tiny
    image_size: 640
    precision: auto
    compile_vos: false
    offload_video_to_cpu: true
    offload_state_to_cpu: true
    async_frame_loading: true
    mps_attention_query_chunk_size: 512
    mps_cache_gc_interval: 8
    mps_cache_high_watermark: 0.75
```

The 540×960 input becomes 360×640 for tracking and visualization. The official encoder also operates at 640×640. Merely resizing the source while leaving `image_size: 1024` would still run the expensive 1024px encoder. Aspect ratio is preserved in the source view; SAM's official preprocessing uses its square encoder input and restores logits to the tracking view. No crop or coordinate guess is introduced.

[configs/lunch_sam2_optimized.yaml](../configs/lunch_sam2_optimized.yaml) retains native 540×960 input and a 1024px encoder with the same memory/precision changes. It is the higher-resolution comparison and native-coordinate interactive option, not the fastest preset. The older lunch config remains available as a baseline. All checkpoint/model defaults remain SAM 2.1 Tiny; no other size was downloaded or evaluated.

## Short development commands

Run from the project root with the existing environment/weights available. On macOS, `caffeinate -i` prevents idle system sleep while the process runs:

```bash
caffeinate -i python -m tools.track_food \
  --config configs/lunch_sam2_study.yaml \
  --initial-masks results/real_videos/lunch_IMG_2807/reviewed/initial_tracking_masks \
  --benchmark --start-frame 0 \
  --output results/real_videos/lunch_IMG_2807/sam2_short_lowres
```

`--benchmark` defaults to **120 frames**. `--max-frames` overrides that count; without `--benchmark`, omission processes the remaining source. `--start-frame` and correction YAML indices are zero-based original-video frame numbers. MP4 annotations/CSV preserve those absolute frame numbers and source timestamps.

For an already-cached later range, without replaying model inference from frame zero:

```bash
caffeinate -i python -m tools.track_food \
  --config configs/lunch_sam2_study.yaml \
  --initial-state-from results/real_videos/lunch_IMG_2807/sam2_reviewed \
  --start-frame 430 --max-frames 120 --benchmark \
  --output results/real_videos/lunch_IMG_2807/sam2_range_hand
```

The analogous broccoli check uses `--start-frame 740 --max-frames 120`. This seeds **new SAM memory with cached predicted masks at that start frame**; it neither restores the earlier SAM state nor constitutes fresh manual review. The summary records that provenance and any initial uncertainty. This short-range test is distinct from tracking all the way from the reviewed frame-zero masks.

Never apply frame-zero masks to a moving later frame silently. With `--initial-masks` at a nonzero start, matching native `initial_frame.png` is required. Alternatively use `--initial-state-from` explicitly; source-content checks and initialization-mask fingerprints protect cache reuse. Changed weights, code, settings, masks, ranges or corrections invalidate the tracking cache.

`--tracking-max-dimension` and `--encoder-size` override the two resolution settings for headless runs. Input resizing/nonzero-start benchmarking is deliberately headless; native-resolution interactive review/correction stays available through the existing tracking UI. No UI layout was changed.

## Trustworthy timing

Each run's `summary.json` includes `performance` and `tracking.timings`:

- Model build/checkpoint loading and state/prompt initialization are separate.
- Source read time and CPU preprocessing work are recorded; one-frame asynchronous preprocessing can overlap propagation.
- Propagation, output conversion/diagnostics, correction, disk-mask persistence, and MP4 rendering/export have separate measurements.
- `effective_tracking_fps` includes tracker initialization and updates. `end_to_end_fps` also includes preparation, persistence, cleanup and validated export.
- On macOS, `CLOCK_UPTIME_RAW` excludes system sleep; wall elapsed time is recorded separately. Other platforms use `perf_counter` and explicitly report that sleep exclusion is not guaranteed. Keep the workstation awake when profiling.
- Outer tracker-call timings include nested model/preprocessing phases. Do not sum nested timings with the outer totals. CPU preprocessing work is a measurement of work that may overlap another phase, not additional elapsed time.
- Process high-water RSS is reported separately from sampled MPS live/driver memory or CUDA allocator peaks. These are not additive physical-RAM measurements; MPS post-frame sampling is not an exact intra-kernel peak.
- Device selection, actual fallback transitions/reasons and correction state reuse are recorded. Cached rendering reports zero new tracking time, no new inference FPS and `inference_benchmark_valid: false`; original inference performance remains historical metadata.

The old full lunch run's roughly 81-minute figure is not used as a hardware speed baseline. A fresh 120-frame, awake/sleep-excluding baseline was collected before implementation changes.

| Same first 120 frames | Input / encoder | Active tracking seconds | Effective tracking FPS | Sampled peak MPS driver GB | Actual device |
| --- | --- | ---: | ---: | ---: | --- |
| Original adapter, float32 | 540×960 / 1024 | 651.78 | 0.184 | 20.72 | MPS → CPU at frame 16 |
| Bounded MPS attention, auto precision | 540×960 / 1024 | 397.90 | 0.302 | 2.97 | MPS throughout |
| Study preset | 360×640 / 640 | 98.00 | 1.224 | 2.31 | MPS throughout |

These are active elapsed measurements on this Mac, not a controlled hardware leaderboard. The study preset reduced this short run's tracking time by about **6.65×** relative to the fresh fallback baseline. Its total active time including export was 100.32 seconds. Source/movie playback remains 30 FPS; processing is **not real time**. Main-food boundaries looked comparable in the inspected first-120-frame images; this is visual inspection, not ground-truth accuracy.

The selected 430–549 and 740–859 ranges each took about 89.81 active tracking seconds (1.34 FPS). Their initialization used earlier cached masks. Hand/chopstick occlusion caused some temporary uncertainty; the late broccoli range retained the moved piece in inspected frames without correction. Those short-range results do not guarantee identical behavior in a full run from frame zero.

## MPS memory and CUDA path

The original MPS failure was reproduced at frame 16. Driver memory grew far beyond live tensors during attention. The new MPS adapter batches **query rows** of noncausal, zero-dropout PyTorch scaled-dot-product attention. Every batch still attends to **all keys/values**, including every SAM memory selected by the official predictor. It does not shorten video memory, warp masks, change object IDs or replace Meta's propagation. Mask logits still use the original zero threshold.

The adapter is scoped to inference calls and MPS tensors, under a lock. Calls using a mask, causal attention or dropout retain native attention. CUDA uses native attention and its kernels. A real MPS float16 check with 1024 queries/3072 keys found maximum absolute difference **0** between native and 512-query batches; a CPU unit test also checks numerical agreement and that all keys are retained. These checks establish the batching calculation, not full-video mask accuracy.

`precision: auto` chooses float16 autocast on MPS, bfloat16 on supported CUDA (otherwise float16), and float32 on CPU. Inference mode remains active. CPU migration converts cached floating features to float32 to avoid mixed-precision dtype errors, preserving IDs/state after an actual accelerator failure.

Two-frame RGB/tensor caches and optional **one-frame** CPU prefetch remain bounded. Headless source/model loading shares cached RGB, avoiding duplicate frame decoding. Model/state are released before movie composition. Cache collection is pressure-triggered and sampled at the configured interval, never blindly every frame; no cache collection was needed in the measured 120-frame optimized runs.

Only genuine installed official API options are forwarded:

| Project setting | Installed SAM 2 capability |
| --- | --- |
| `sam2.image_size` | `SAM2Base.image_size`, configured through Hydra |
| `sam2.compile_vos` | `build_sam2_video_predictor(..., vos_optimized=...)` |
| `sam2.offload_video_to_cpu` | `init_state(offload_video_to_cpu=...)` |
| `sam2.offload_state_to_cpu` | `init_state(offload_state_to_cpu=...)` |
| `sam2.async_frame_loading` | `init_state(async_loading_frames=...)`, with our bounded loading adapter |

Precision, query batching, and cache-pressure settings are **project adapter options**, not invented upstream SAM parameters. The official package pin remains unchanged.

No NVIDIA GPU is available on this machine. CUDA routing/VOS-builder options have unit coverage but no actual CUDA timing or compiled-quality validation. For a future CUDA workstation, keep `device: auto` (or explicitly `cuda`), use `precision: auto`, and consider `offload_state_to_cpu: false` when memory permits. Start with `compile_vos: false`; opt into the official VOS predictor only after measuring its compilation cost/stability on that GPU. Compilation is rejected for MPS/CPU rather than silently enabled there. No checkpoint-size sweep was performed.

## Diagnostics and practical correction

Per-component CSV rows now include area, centroid, bounding box, cross-object overlap fraction, frame coverage, connected-fragment count/areas, initial-area fraction and the reason/status. Existing configurable checks are supplemented with coverage-loss and fragmentation checks. They flag output without modifying it. Three plausible frames can restore TRACKING. Small partial losses can still escape any size heuristic; inspect the video rather than treating TRACKING as an accuracy guarantee.

SAM can represent disconnected regions under one semantic ID. Actual correction validation found:

- A positive point on the moved broccoli piece recovered **only that piece**, dropping the main portion. This remained UNCERTAIN. A click is not necessarily a union/append operation.
- A replacement mask containing **both** visible regions retained both through source frames 820–862, with one state initialization and the same broccoli ID. No new object or physical split reasoning was needed.

Use the existing **E → B/C → A** review controls to append/replace a mask, or the CLI's `--corrections`. Pause and select the component; the complete accepted mask must include every visible region belonging to that semantic component. I/K point corrections remain available for simpler local mistakes. Neither correction path restarts video memory from frame zero.

[configs/lunch_sam2_corrections.yaml](../configs/lunch_sam2_corrections.yaml) records the explicit frame-820 broccoli mask proposal used in validation. It references a **local generated artifact**, derived from a good short-run prediction, inspected against RGB by the assistant, and converted back to native 540×960 pixels. Its adjacent `.source.json` records provenance. It is not ground truth or a new human-confirmed annotation; the researcher must review it before study use. The mask/result bundle is excluded from Git, like the private lunch video.

Correction YAML uses original source-frame numbers and original image pixels; input resizing scales masks/points with the same geometry. Summaries retain the original prompts/mask hashes, selected component, source frame and whether inference state was reused.

## Full-clip validation

Exactly **one full 863-frame propagation run** was performed after the short validations. It used four reviewed frame-zero components and one explicit, complete broccoli-mask correction at source frame 820. The summary records one state initialization and `inference_state_reused: true` for that correction. All four semantic IDs remained stable.

| Full-run measurement | Result |
| --- | --- |
| Machine / actual device | Apple M1, 16 GB RAM; MPS throughout |
| Model / precision | SAM 2.1 Tiny; float16 autocast; no VOS compilation |
| Source / tracking input / encoder | 540×960 / 360×640 / 640×640 |
| Model build / state+prompts | 1.005 s / 0.684 s |
| Propagation / conversion+diagnostics | 639.651 s / 28.022 s |
| CPU preprocessing work | 8.241 s, overlapping/nested as described above |
| Correction API work | 0.275 s; included in tracker updates |
| Active tracking time / effective FPS | **669.713 s / 1.289 FPS** |
| Mask persistence / rendering+export | 2.474 s / 11.442 s |
| Total active time / wall elapsed | **684.137 s / 684.146 s** |
| Peak process RSS | 0.984 GB (process high-water, not total unified memory) |
| Sampled peak MPS live / driver | 2.134 GB / 3.996 GB |
| CPU fallback / pressure cache collections | None / zero |
| Export | `mp4v`, 863 readable frames, 30 FPS, 360×794 including annotation bands |

The full clip was not rerun for another configuration. No size comparison was attempted because CUDA hardware is absent. Counts below are diagnostic flags, **not accuracy scores**:

| Component | TRACKING / UNCERTAIN / LOST frames | Visual assessment |
| --- | --- | --- |
| Rice | 863 / 0 / 0 | Good: main boundaries remain stable in inspected movement/occlusion frames |
| Broccoli | 765 / 98 / 0 | Acceptable with intervention: partial coverage is lost during the late manipulation; the complete frame-820 correction preserves main portion and moved piece through inspected final frames |
| Tofu | 763 / 100 / 0 | Acceptable: hand/chopstick overlap causes temporary coverage loss/uncertainty, followed by visible recovery |
| Fried chicken | 853 / 10 / 0 | Good: main pieces remain associated with the same mask/ID; brief warnings occur during manipulation |

Visual checks covered source frames 330, 450, 540, 660, 780, 810, 820 and 862, plus initialization and the earlier short-run images. They are spot checks, not hand-annotated accuracy measurement or a claim that every pixel was reviewed. The source labels and IDs never change.

The actual remaining failures are partial/disconnected broccoli loss during manipulation, a single positive correction point selecting only the small piece, and temporary occlusion-related coverage loss. Diagnostics expose substantial changes but do not guarantee detection of every missing small region. Whole-mask correction addresses the demonstrated broccoli failure; no automatic re-segmentation or physical split inference was added.

The next single bottleneck is **M1 inference throughput**: roughly 1.3 FPS remains far below 30-FPS playback, despite the material short-run speedup. Actual CUDA performance/compile stability still needs validation when that hardware becomes available.

Artifacts (local, ignored): `sam2_optimized/tracking.mp4`, its `summary.json` and `tracking_diagnostics.csv`, `sam2_before_after.mp4`, and `sam2_optimization_validation.json`. Both movies passed native macOS AVFoundation playability checks at 30 FPS / 28.767 seconds. All 863 mask archives and 3,452 CSV rows passed ID/label, geometry and timestamp checks. The original `sam2_reviewed/tracking.mp4` checksum is unchanged. The correction proposal needs researcher review before study use.

Validation also passed all **104 tests** (including 12 added optimization/comparison tests), AST parsing of 80 Python files, CLI help and local documentation-link checks. No further full-model run was performed to validate exports. No training, new model/dataset downloads, commits or pushes were performed.

Exact full command (the existing reviewed-mask and correction files must be present):

```bash
caffeinate -i python -m tools.track_food \
  --config configs/lunch_sam2_study.yaml \
  --initial-masks results/real_videos/lunch_IMG_2807/reviewed/initial_tracking_masks \
  --max-frames 863 \
  --corrections configs/lunch_sam2_corrections.yaml \
  --output results/real_videos/lunch_IMG_2807/sam2_optimized
```

The output MP4 remains visualization only: semantic labels, stable IDs, original background content at the selected tracking resolution, masks, source frame/time and TRACKING/UNCERTAIN/LOST status. No segmentation or sample event is inferred during rendering.


An optional before/after comparison uses existing movies only. Caption the original **SAM** baseline explicitly (the helper's backward-compatible default left caption is optical flow):

```bash
python -m tools.compare_tracking \
  --old results/real_videos/lunch_IMG_2807/sam2_reviewed/tracking.mp4 \
  --new results/real_videos/lunch_IMG_2807/sam2_optimized/tracking.mp4 \
  --old-title "ORIGINAL SAM 2 | NO CORRECTION" \
  --new-title "OPTIMIZED SAM 2 | CORRECTED AT 820" \
  --output results/real_videos/lunch_IMG_2807/sam2_before_after.mp4
```

This compares different resolution/precision settings and an explicitly corrected run; it does not isolate an autonomous model-quality improvement.
