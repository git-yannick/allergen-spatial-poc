# SAM 2 tracking: measured study preset

This guide covers the retained recorded-video SAM2 path. The current webcam study uses CUTIE; its setup is in [Getting started](GETTING_STARTED.md). Measurements below retain their original scope.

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

## Operation and stage profile

**Temporal memory attention is the largest measured stage, and long-memory scaled-dot-product attention is the largest individual operation.** The image encoder is the next largest stage. Memory transfers, decoding, CPU preprocessing and MP4 export do not dominate these two short runs.

The 2026-11-23 profile uses the unchanged study preset, checkpoint, four reviewed/cached food masks and original MP4 source: frames **0–119** and **740–859**, at **360×640**, with a **640×640** encoder. Fresh uninstrumented reference runs measured **1.271 / 1.306 FPS**, or **94.430 / 91.875 active tracking seconds**. The earlier comparison measurements remain unchanged. All runs stayed on MPS float16 with `PYTORCH_ENABLE_MPS_FALLBACK=0`; no alternative backend ran.

The detailed pass synchronizes MPS before and after named stages, including individual attention calls. Nested exclusive timings avoid counting child work twice; asynchronous worker preprocessing is reported separately. Two warmed frames per clip additionally measure selected ATen operations, draining previously queued work separately before timing each operation. The installed PyTorch 2.9 profiler exposes only CPU activity, so CPU enqueue times are not presented as GPU execution times. These are completed operation latencies including runtime/host overhead, rather than pure Metal kernel occupancy or a hardware compute/bandwidth diagnosis. PyTorch documents [MPS synchronization](https://docs.pytorch.org/docs/2.9/generated/torch.mps.synchronize.html) and its [profiler activities](https://docs.pytorch.org/docs/2.9/profiler.html).

**Instrumentation changes scheduling and is expensive:** detailed runs measured **0.760 / 0.750 FPS**, increasing processing time by **67% / 74%**. Consequently, the following percentages describe the synchronized diagnostic pass, not exact fractions of normal runtime. Each column averages **102 steady frames**: relative frames 16–119, excluding operator-probe frames 90 and 91.

| Stage | Primary ms/frame | Difficult ms/frame | Share of synchronized update, primary / difficult |
| --- | ---: | ---: | ---: |
| Temporal memory attention | **605.6** | **623.0** | **46.94% / 47.33%** |
| Image encoder and feature projection | 279.9 | 287.6 | 21.69% / 21.85% |
| Prompt encoding, mask decoding and head postprocessing | 212.4 | 212.3 | 16.46% / 16.13% |
| New memory encoding | 148.7 | 150.1 | 11.52% / 11.41% |
| Memory gathering, transfer and positional preparation | 20.3 | 20.7 | 1.57% / 1.57% |
| CPU mask-health diagnostics | 15.8 | 14.9 | 1.23% / 1.14% |
| State offload and remaining per-object bookkeeping | 2.3 | 2.4 | 0.18% / 0.18% |
| Output transfer and CPU mask conversion | 2.4 | 2.2 | 0.18% / 0.17% |
| Feature-cache transfer, output resizing and other update work | 3.0 | 3.1 | 0.23% / 0.24% |

At the steady-state memory size, each object has **1,600 current tokens** and attends to **11,264 memory tokens**: seven 40×40 spatial memories plus 64 object-pointer tokens. The official predictor runs **four separate object slices**, each through **four temporal-attention layers**. With the existing 512-query chunks, this produces **64 cross-attention calls plus 64 self-attention calls per frame**. These are PyTorch attention calls, not Metal kernel counts. All memory keys remain present.

On sampled source frames **90, 91, 830 and 831**, the 64 long-memory calls to `aten.scaled_dot_product_attention.default` took **321–337 ms per frame** in total. Forty-eight calls use 512 queries; sixteen use the final 64 queries, all with 11,264 keys and 256 channels in float16. This operation is the largest completed ATen cost in every sample. The image encoder ran once per frame; temporal attention, mask heads and memory encoding ran per object. A smaller image backbone alone would therefore leave the principal repeated temporal work in place. The call count does not establish that removing query chunking would solve the problem; chunking protects MPS memory, and the earlier unbounded configuration failed.

In the uninstrumented references, CPU frame-preprocessing work totals only **1.107 / 1.042 seconds**, overlapping propagation. In the synchronized steady profile, waiting for the prefetched tensor averages about **0.03 ms per frame**. Disk-mask persistence totals **0.288 / 0.280 seconds** and validated MP4 export **1.664 / 1.765 seconds** for 120 frames. Model loading is **1.584 / 1.493 seconds**, and initial state/prompt creation **1.108 / 1.151 seconds**. These costs cannot account for the steady tracking delay.

Sampled peak MPS live allocation is **0.613 GB**, with **2.313 GB** of driver allocation in both references and no cache-pressure collection or CPU migration. The host was actively paging during profiling: over a 120-second system-wide sample, 10,629 pages were swapped in and 49,216 out (16,384-byte pages). A target-process snapshot showed about 2.75 GB footprint, including approximately 0.48 GB compressed; its page-in count did not increase across that two-second observation. These observations do not attribute all system paging to SAM2, and the measured FPS is not an isolated hardware ceiling.

Source, initialization, effective settings, production implementation hashes and the actual loaded checkpoint hash match between the reference and diagnostic passes. Outputs are **not bitwise identical**: mean prediction-mask IoU is **0.995 primary / 0.992 difficult**; the worst difficult comparison is **0.589 for broccoli at frame 798**. Differences already occur before the operator-probe frames. Historical versus fresh uninstrumented difficult outputs also differ (mean 0.948, minimum 0.303), so this profile does not isolate the cause of numerical/run variability. These are comparisons between predictions, not ground-truth accuracy. Diagnostic movies should not replace the existing study-quality reference.

The next performance investigation should target the current temporal-attention implementation and its repeated long-key operations. No architecture, model parameters, memory selection, chunk size, precision, offload option or study logic was changed in this profiling task. A fused-kernel, batching or transfer-policy improvement has **not** been established by these measurements.

Raw results are under `results/sam2_mps_profile/`: each segment has an uninstrumented `reference/`, a diagnostic `stages/`, `stage_breakdown.csv`, and cached masks/videos. `profile_report.json` combines timings and output comparisons; `stages/stage_profile.json` records nesting, call counts and attention shapes, and `stages/operators_000090.json` / `operators_000091.json` contain operation samples. `system_memory_samples.json` retains the paging observations. Original benchmark artifacts are preserved separately.

Run a new diagnostic pass with the existing local weights and masks:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m tools.profile_sam2_mps \
  --segment primary --output results/sam2_mps_profile/new_run

PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m tools.profile_sam2_mps \
  --segment difficult --output results/sam2_mps_profile/new_run
```

The tool refuses to overwrite successful measurements. It selects the existing ranges and masks automatically. To reproduce the complete comparison, first use `tools.track_food` with the same study config and 120-frame bounds to create `<output>/primary/reference` from the reviewed initial masks and `<output>/difficult/reference` using `--start-frame 740 --initial-state-from results/real_videos/lunch_IMG_2807/sam2_optimized`. The read-only command below summarizes the completed reference/diagnostic artifacts without inference:

```bash
.venv/bin/python -m tools.profile_sam2_mps --summarize
```

Two model-free tests cover nested timing/completion accounting and separation of worker preprocessing from the main critical path.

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

# Temporal memory optimization

**Recommendation: ADOPT REDUCED MEMORY SETTINGS through the separate opt-in study config.** The selected setting uses **2 spatial memories, evaluation stride 2, at most 1 conditioning frame in attention, and 4 object pointers**. It measured **1.773 FPS primary / 1.900 FPS difficult**, approximately **45% faster** than this task's fresh baseline on both clips. It retained the relocated broccoli at 840 and 859, with all four IDs and nonempty masks throughout. The original study config remains the default.

The 2–3+ FPS target was not reached. Grades below are assistant visual judgments from a single pass, not researcher sign-off or ground-truth accuracy. Temporary overcoverage during manipulation remains visible and is described below. All timing runs used the same SAM 2.1 Tiny checkpoint and MPS float16; no other model/backend ran.

## Active configuration before changes

The actual predictor and state were inspected before implementing overrides, including 18 original frames. The full audit is saved in `results/sam2_memory_optimization/inspection/runtime.json` and `configuration_origins.json`.

| Setting or state | Actual value | Origin |
| --- | --- | --- |
| `num_maskmem` | 7 | Installed `sam2.1_hiera_t.yaml`, line 87 |
| `memory_temporal_stride_for_eval` | 1 | Installed `SAM2Base.__init__` default; absent from model/project YAML |
| `max_cond_frames_in_attn` | -1, unlimited | Installed constructor default; absent from model/project YAML |
| `use_obj_ptrs_in_encoder` | true | Installed model YAML |
| `max_obj_ptrs_in_encoder` | 16 | Installed constructor default |
| Pointer temporal encoding / projection / signed distance | true / true / true | Installed model YAML |
| `only_obj_ptrs_in_the_past_for_eval` | true | Installed model YAML |
| `add_all_frames_to_correct_as_cond` | true | Existing project Hydra override |
| `clear_non_cond_mem_around_input` | false | Existing project Hydra override |
| `non_overlap_masks_for_mem_enc` | false | Installed constructor default |
| Training mode | false | Official builder's evaluation mode |
| Conditioning outputs stored | One per object, relative frame 0 | Observed runtime state after preflight |
| Non-conditioning outputs stored at frame 17 | 17 per object | Observed state; storage is not limited to attended memories |
| Steady spatial memories attended | 1 conditioning + 6 recent non-conditioning | Observed 11,200 spatial tokens per object |
| Steady pointer tokens | 64, from up to 16 pointers | Observed runtime attention arguments |
| Object propagation | Four independent `batch_size=1` slices | Installed official predictor loop; shared image-feature cache |

The installed predictor has no active `clear_non_cond_mem_for_multi_obj` attribute. No similarly named setting was invented. The current project config had no overrides for these memory parameters. Its image size, precision, offload flags, 512-query chunking and cache-pressure policy were held constant.

The immediate previous frame is always selected. Stride applies only to older non-conditioning slots. Therefore C's stride of 2 has no additional selection effect with only one non-conditioning slot. Limiting conditioning frames to one also provides no token saving in these uncorrected clips because they have only one conditioning frame to begin with.

## Isolated overrides

`tracking.sam2.memory_overrides` is an optional, validated mapping. Omitting it leaves the original defaults dictionary and tracker selection unchanged. The separate [candidate config](../configs/lunch_sam2_memory_candidate.yaml) opts into a subclass of the existing SAM2 adapter; its backend remains `sam2_video`. The official installed SAM2 source and production tracking algorithm are not forked.

The full seven-position checkpoint loads strictly before reducing the bank. Directly building a two-position parameter would conflict with the checkpoint's seven-row `maskmem_tpos_enc`. The experimental adapter retains trained recent-rank rows and the original conditioning row: A uses `[0,1,2,6]`, B `[0,1,6]`, C and the selected combination `[0,6]`. No values are trained or invented, and checkpoint files are unchanged.

The installed conditioning selector asserts a minimum cap of two once multiple conditioning frames exist. The opt-in adapter supplies a scoped cap-one compatibility rule: select the closest conditioning frame, preferring the newer frame on a tie, while retaining unselected history. This permits subsequent corrections without deleting stored states. Baseline selection retains the original implementation. A real 16-frame MPS check through `ConfiguredTracker` added a same-predicted-mask correction at frame 8, retained all four IDs and both stored broccoli conditioning frames, and reused the same inference state. This is a functional API check, not additional quality evidence or a new manual annotation.

## Benchmark results

All main runs process the existing **120-frame primary 0–119 and difficult 740–859 segments**, at **360×640**, with exactly the existing reviewed/cached masks and rice/broccoli/tofu/chicken IDs. No new clips, prompts, corrections or full-length run were used for this comparison. Each normal timing pass uses the existing frame-level synchronization and passive shape/state audits, without stage or operator timing probes. Active processing includes model/state initialization and updates, excludes persistence/export, and excludes machine sleep.

| Config | num_maskmem | stride | max_cond | Primary FPS | Difficult FPS | Rice | Broccoli | Tofu | Chicken |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| Baseline, fresh | 7 | 1 | -1 | 1.222 | 1.307 | ACCEPTABLE | POOR in this pass | ACCEPTABLE | GOOD |
| A | 4 | 1 | 1 | 1.476 | 1.538 | ACCEPTABLE | POOR | ACCEPTABLE | GOOD |
| B | 3 | 2 | 1 | 1.748 | 1.732 | ACCEPTABLE | POOR | ACCEPTABLE | GOOD |
| C | 2 | 2 | 1 | 1.847 | 1.749 | ACCEPTABLE | POOR | ACCEPTABLE | GOOD |
| **C + four pointers, selected** | **2** | **2** | **1** | **1.773** | **1.900** | **ACCEPTABLE** | **ACCEPTABLE** | **ACCEPTABLE** | **GOOD** |

The first four rows retain 16 object pointers; the final row uses four. Grades summarize the worse of the two clips. Primary rice/broccoli are GOOD for all rows; tofu is ACCEPTABLE and chicken GOOD. The fresh baseline's missed relocated broccoli is an observed failure of this pass, not a retrospective change to older favorable measurements.

Only one extra combination was tested after A–C: the requested pointer-only diagnostic retained the moved broccoli but gave no speed gain, while C gave the largest speed gain but lost the piece. That specific result justified testing C with four pointers on both existing clips. The optional stride-three D setting was not tested, and no further combinations were searched.

| Config | Active processing s, primary / difficult | Model load s, primary / difficult | Peak RSS GB, primary / difficult | Sampled peak MPS driver GB, primary / difficult |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 98.162 / 91.842 | 1.466 / 1.317 | 0.661 / 0.885 | 2.313 / 2.313 |
| A | 81.298 / 78.001 | 1.227 / 1.307 | 0.890 / 0.848 | 2.094 / 2.094 |
| B | 68.649 / 69.275 | 1.362 / 1.133 | 0.905 / 0.936 | 1.919 / 1.919 |
| C | 64.958 / 68.623 | 1.172 / 1.210 | 0.899 / 0.883 | 1.850 / 1.850 |
| Selected C + four pointers | 67.685 / 63.161 | 1.176 / 1.226 | 0.802 / 0.904 | 1.696 / 1.696 |

GB is decimal. RSS is a process lifetime high-water mark, not a model-only allocation. MPS live/driver memory is sampled at completed frames, not an exact intra-kernel peak, and is not additive with RSS. Every run stayed on MPS: no CPU fallback, unsupported-operation error or cache-pressure collection was observed. All eleven full-segment runs, including the single pointer-only diagnostic, retained all four ID keys and nonempty masks; ID presence alone did not establish adequate food coverage.

## Best configuration and speedup

```yaml
tracking:
  sam2:
    memory_overrides:
      num_maskmem: 2
      memory_temporal_stride_for_eval: 2
      max_cond_frames_in_attn: 1
      max_obj_ptrs_in_encoder: 4
```

Object pointers remain enabled. The selected configuration attends to **3,216 tokens per object**: two 1,600-token spatial memories plus sixteen pointer tokens. Baseline uses 11,264. This is a **71.45% reduction in attended tokens**, not a claim of equal reduction in total compute. Self-attention, projections, image encoding, mask decoding and new-memory encoding still run.

Observed FPS speedup is **1.450× primary / 1.454× difficult**, saving **30.48 / 28.68 active seconds** per 120 frames. The selected setting is chosen for relocation behavior as well as speed; C alone was slightly faster on primary but failed the relocation check. These are single runs with unequal system paging, so they are practical observations rather than a clean causal or hardware-ceiling estimate.

## Temporal attention reduction

A separate, matched diagnostic uses the same first **48 original frames**, with only the temporal module synchronized before/after its call. Relative frames **16–47** provide 32 warmed frames and 128 per-object module calls. These diagnostic FPS values are excluded from the main comparison.

| Diagnostic | Temporal attention ms/frame | Attended tokens/object |
| --- | ---: | ---: |
| Baseline | 468.9 | 11,264 |
| C | 226.3 | 3,264 |
| Selected C + four pointers | **219.2** | **3,216** |

The selected temporal module cost fell **53.3%**. The smaller reduction than token count is consistent with unchanged self-attention and other work inside the module; it does not isolate their kernel costs. These matched module timings should not be compared directly with the earlier 606/623 ms figures from the much more heavily synchronized whole-stage profiler.

## Object-count scaling

Baseline memory settings were used on the identical **0–47 range**. The one-object run uses reviewed rice; two objects use rice and broccoli; four use all foods. This is diagnostic only; the study still uses four objects.

| Objects | Active processing s | FPS | Propagation s |
| ---: | ---: | ---: | ---: |
| 1 | 16.938 | 2.834 | 14.906 |
| 2 | 24.534 | 1.956 | 22.184 |
| 4 | 37.431 | 1.282 | 34.138 |

Initialization is included and masks differ by object subset, so this is not a pure linear-cost fit. Together with the observed per-object calls and shared image cache, it confirms that independent per-object temporal work is a substantial scaling cost. These runs were not separately synchronized at the temporal-module level.

## Object-pointer diagnostic

Exactly one pointer-only diagnostic used baseline seven-memory settings on the full difficult segment, reducing `max_obj_ptrs_in_encoder` from 16 to 4 while retaining pointer usage. It measured **1.305 FPS / 91.953 active seconds**, compared with **1.307 FPS / 91.842 seconds** for baseline. Model load was 1.176 seconds; peak RSS 0.723 GB; sampled peak driver allocation 1.937 GB. Paging was active and no fallback occurred.

This removes only **48 of 11,264 tokens, 0.43%**, and produces no meaningful measured speed gain. Peak driver allocation declined, but that is not an isolated measurement of pointer tensor storage. Both broccoli regions were represented at 859, with comparable identity/tofu recovery in inspected frames. Changing pointer count also changes normalization of temporal pointer positions; this was not a test of token count alone, and one pass does not isolate causality from run variability. The combined confirmation was therefore needed rather than assuming quality would transfer to C.

## Broccoli stress case

Fresh baseline and A–C all retained the main broccoli group but excluded the relocated piece at **859**. B and C temporarily represented more of the moving piece near 811, then lost it. They are rated POOR for the difficult broccoli check despite retaining nonempty IDs. This shared failure also illustrates the variability already found in the earlier profiling task; the new runs do not prove that reducing spatial memory caused the failure.

The selected combination retains both portions at **840 and 859**, without an inserted correction. Rice remains stable, tofu has temporary uncertainty during hand/chopstick interaction and recovers on clean frames, and chicken remains associated with its original food region. No whole-food ID switch or empty mask occurred.

The selected mask **temporarily bridges visible plate/rice space between the main and lifted broccoli around 796–805**, and includes some chopstick support. This clears after manipulation; it is why broccoli is ACCEPTABLE rather than GOOD. The worst inspected selected frame is **798** for this overcoverage; tofu boundary uncertainty is also visible at 820. Researcher review/correction remains part of the controlled workflow. These results do not validate unattended tracking or guarantee correct local provenance during manipulation.

Evidence under `results/sam2_memory_optimization/review/` includes `difficult_baseline_c_c_ptr4_1.png` through `_3.png`, `primary_baseline_c_ptr4_1.png`, and the focused `temporary_bridge_796_805.png`. `assistant_visual_review.json` records per-clip grades and worst frames. Per-frame `stability.csv`/JSON are consistency diagnostics, not accuracy scores.

## Memory pressure

Only one learned-model process ran at a time, in separate processes that released MPS state before the next run. Other user applications were left running. System-wide VM/swap counters were sampled every five seconds, including model setup and export. **Every timing run observed some active paging**, so no hardware ceiling is claimed.

| Config | Swap-in MiB, primary / difficult | Swap-out MiB, primary / difficult |
| --- | ---: | ---: |
| Baseline | 83.1 / 79.1 | 0 / 0 |
| A | 174.5 / 101.3 | 122.4 / 226.1 |
| B | 23.6 / 27.7 | 0 / 0 |
| C | 7.9 / 34.1 | 0 / 0 |
| Selected C + four pointers | 17.6 / 0.9 | 0 / 0 |

These are system-wide deltas, not page faults attributed solely to SAM2. Sequential order, paging and application activity can affect the FPS ratios. The matched temporal-module measurement and runtime token counts support the intended compute reduction independently of simply comparing the two headline FPS values.

## Production safety and exact commands

The original `configs/lunch_sam2_study.yaml` remains byte-identical and the global defaults do not select reduced memory. The new `configs/lunch_sam2_memory_candidate.yaml` works through the existing `tools.track_food` entry point. Rollback consists of selecting the original config. Sampling, sensors, Condition A/B, study logging, UI and camera work are unchanged.

Exact baseline command, retaining the same timing/audit wrapper used above:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m tools.benchmark_sam2_memory \
  --variant baseline --segment primary \
  --output results/sam2_memory_optimization/reproduce
```

Exact selected-candidate command through the existing tracking pipeline:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m tools.track_food \
  --config configs/lunch_sam2_memory_candidate.yaml \
  --initial-masks results/real_videos/lunch_IMG_2807/reviewed/initial_tracking_masks \
  --benchmark --start-frame 0 --max-frames 120 \
  --output results/sam2_memory_optimization/reproduce/selected/primary
```

For difficult benchmarking, use `--segment difficult` with the benchmark wrapper, or replace the tracking command's reviewed-mask argument with `--initial-state-from results/real_videos/lunch_IMG_2807/sam2_optimized` and use `--start-frame 740`. Keep the same 120-frame bound. Existing results are retained; use a new output directory for fresh timings.

All artifacts are under `results/sam2_memory_optimization/`. Main videos are `<variant>/<primary|difficult>/tracking.mp4`; `measurements.json` and `diagnostic_measurements.json` contain the raw comparison and scaling/profile results. The named variants are `baseline`, `a`, `b`, `c`, and `c_ptr4`; `pointers4/difficult` is the single pointer-only diagnostic. Prior benchmark measurements and videos were not overwritten.

Nineteen relevant model-free tests pass, covering original tracking/correction behavior, default factory/config preservation, memory validation, trained-position row selection, cap-one correction selection, and profiling accounting. The real MPS opt-in/correction check is retained in `production_opt_in_validation.json`. No stride-three sweep, full 863-frame tuning run, new model search, hybrid tracker or optimization of another stage was performed.

## Recommendation

**ADOPT REDUCED MEMORY SETTINGS** as the explicit candidate preset for the existing researcher-operated workflow. The measured gain is material, both broccoli regions survive the final clean-frame stress check, and tofu recovers after occlusion. Keep review/correction for transient manipulation artifacts and retain the original config as rollback. This task stops at this configuration and its validation.
