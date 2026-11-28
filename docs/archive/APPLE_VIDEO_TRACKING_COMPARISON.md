> **Historical research record.** Measurements and implementation statements below describe that recorded stage, not current installation instructions. Use [Getting started](../GETTING_STARTED.md) and [Project overview](../PROJECT_OVERVIEW.md) for the live CUTIE study. Referenced local results are not included in Git.

# Apple video tracking comparison

**Recommendation: KEEP CURRENT SAM2 MPS.** Native EdgeTAM CoreML completed both clips on the Apple M1 at **1.88 / 2.17 FPS**, faster than the existing 1.38 / 1.42 FPS reference, but its tracking quality is substantially worse. Its point-only initializer selects individual pieces rather than the complete broccoli/tofu groups; the relocated broccoli is missing at frame 859, and chicken coverage is poor in the difficult clip. The CoreML early-stop gate has been removed. Only native EdgeTAM CoreML ran in this follow-up; all other measurements and outputs were retained unchanged. No backend was optimized after comparison.

Apple M1 MacBookPro17,1, 16 GB unified memory, macOS 27.0.1. Working images are **360×640, width×height**. Every completed run contains 120 frames and the same four semantic IDs. Visual grades below are provisional **assistant inspection**, not researcher sign-off, calibrated accuracy or ground truth.

| Backend | FPS Primary | FPS Difficult | Memory, primary peak process RSS | Rice | Broccoli | Tofu | Chicken | Integration Risk |
|---|---:|---:|---:|---|---|---|---|---|
| Current SAM2 MPS | 1.38 | 1.42 | 0.68 GB | GOOD | ACCEPTABLE | ACCEPTABLE | GOOD | LOW |
| EdgeTAM MPS | 1.01 | 1.05 | 0.93 GB | ACCEPTABLE | **POOR** | ACCEPTABLE | GOOD | MEDIUM |
| EdgeTAM CoreML, native CPU_AND_GPU | 1.88 | 2.17 | 0.435 GB | ACCEPTABLE | **POOR** | **POOR** | **POOR** | HIGH |
| EfficientTAM ONNX, published Apple provider policy | 0.89 | 0.93 | 2.76 GB* | GOOD | ACCEPTABLE | ACCEPTABLE | GOOD | HIGH |

Memory is decimal GB and measures process lifetime RSS, not total unified memory. *ONNX includes profiling buffers and trace analysis; it is not a clean model-only memory comparison.* Difficult-run RSS was 0.84 / 0.98 / 2.21 GB for SAM2 / EdgeTAM MPS / EfficientTAM respectively. CoreML service/GPU allocations are not fully represented by RSS.

Native EdgeTAM CoreML peak process RSS was **434,503,680 / 416,481,280 bytes** (primary/difficult). CoreML's physical CPU/GPU split was not observed; the configuration excludes the Neural Engine. The headline food grades use the worse of the two clip reviews.

## Matched inputs and cache policy

- Primary: **source frames 0–119**, original researcher-reviewed frame-zero masks.
- Difficult: **740–859**, the existing hand/chopstick, broccoli relocation and food-repositioning segment. Seeds are the same cached frame-740 masks used in the preceding benchmark: visually inspected predictions from the existing full `sam2_optimized` run, not new human annotations or restored SAM memory.
- IDs: `component_01` rice, `component_02` broccoli, `component_03` tofu, `component_04` fried chicken.
- Every backend starts from the same unchanged reviewed/cached masks and lossless RGB frames. There is no semantic recognition, detector, hand-selected per-model prompt or new correction. The native CoreML initializer accepts exactly one point per object, so it receives the maximum-distance interior positive point derived deterministically from each mask, as permitted by the benchmark's original initialization policy. These points exactly match the existing `deterministic_prompts.json`; its saved boxes cannot be passed to this fixed interface. This is equivalent source evidence, **not equivalent full-mask conditioning**: single-point initialization cannot encode all disconnected food pieces.
- Shared prepared RGB is from `results/lightweight_comparison/inputs/`. Every frame was checked byte-for-byte in the ONNX environment against the existing baseline hashes. Source hashes, initialization-mask fingerprints, ranges, resolution and IDs match across the completed backends; see [input_fairness.json](../../results/apple_tracking_comparison/input_fairness.json).
- **SAM2 uses cached outputs and its original uncached measured performance**, 1.3837 / 1.4208 FPS. Its original measurement hashes were checked and its video copied. No cached replay time was represented as inference speed. EdgeTAM and EfficientTAM ran new inference once per segment after setup.
- These are single-run comparisons, not a controlled hardware leaderboard or statistical estimate. The baseline was measured in the preceding task, not concurrently with the new candidates. All model runs were serial; dependency/model downloads were outside timed inference. No complete 863-frame run or parameter/provider sweep was performed.
- The CoreML follow-up rechecked all 240 prepared frame hashes at 360×640 and matched both initialization fingerprints, source hashes, frame ranges and IDs against the saved SAM2 records. Twenty-four existing non-CoreML summary, stability and video artifacts remain byte-identical; non-CoreML rows in `comparison.json` are unchanged. See `coreml_only_integrity.json`. No SAM2, EdgeTAM MPS, EfficientTAM ONNX, MobileSAM or additional model inference ran in this follow-up.

`tools.compare_apple_tracking` reuses the production `run_continuous_tracking`, active-time clock, mask cache, source transforms and renderer, with isolated adapters in `src/apple_tracking_backends.py` and `src/coreml_tracking_backend.py`. The production source/algorithm, study suite and defaults are unchanged. The experimental source adapter reads the shared lossless images, retaining the original native initialization reference, source hash, timestamps and absolute frame numbering. **Frame zero in the movies shows the reviewed initialization; later frames are model outputs. For CoreML, this first display is not its predicted initialization mask.** The ONNX runtime can refine its mask prompt when constructing initial memory.

## Measurements

All processing ran locally with idle sleep inhibited. `CLOCK_UPTIME_RAW` excludes machine sleep. Effective FPS is `120 / active_processing_seconds`, including model/state initialization and per-frame processing, excluding rendering. Propagation phase boundaries differ: SAM2 reports its nested model phase, while the experimental adapters include their per-frame preprocessing, synchronous inference and output conversion. Use common active processing time/FPS for comparisons; these are not pure GPU-kernel timings. Model loading is already included in processing, so do not add it again. Total active time also includes persistence, cleanup, metadata/profile export and MP4 rendering.

| Clip | Backend | Load s | Active propagation s | Active processing s | Total active s | Frames | Input W×H | Cache used for these outputs |
|---|---|---:|---:|---:|---:|---:|---|---|
| 0–119 | SAM2 MPS | 1.498 | 81.993 | 86.724 | 89.054 | 120 | 360×640 | Yes; original fresh timing retained |
| 0–119 | EdgeTAM MPS | 3.260 | 110.247 | 118.680 | 121.808 | 120 | 360×640 | No |
| 0–119 | EdgeTAM CoreML | 1.651 | 55.301 | 63.975 | 67.172 | 120 | 360×640 | No |
| 0–119 | EfficientTAM ONNX | 6.858 | 121.100 | 134.148 | 149.083 | 120 | 360×640 | No |
| 740–859 | SAM2 MPS | 1.041 | 80.562 | 84.457 | 87.011 | 120 | 360×640 | Yes; original fresh timing retained |
| 740–859 | EdgeTAM MPS | 3.063 | 109.679 | 113.965 | 117.061 | 120 | 360×640 | No |
| 740–859 | EdgeTAM CoreML | 1.630 | 53.116 | 55.365 | 58.421 | 120 | 360×640 | No |
| 740–859 | EfficientTAM ONNX | 6.432 | 121.777 | 128.491 | 143.446 | 120 | 360×640 | No |

The supplied native internal encoder sizes differ: SAM2 study preset **640**, both EdgeTAM exports **1024**, EfficientTAM bundle **512**. The external meal view and initialization evidence are identical. No encoder rescaling, checkpoint alteration or tuning was performed to favor a candidate.

Source masks, videos, per-frame `stability.csv`, raw `summary.json`, provider profiles and [comparison.json](../../results/apple_tracking_comparison/comparison.json) are retained under `results/apple_tracking_comparison/`. Exact runtime/package versions and model revisions are recorded in `environment_mps.txt`, `environment_onnx.txt` and `versions.json`. ONNX profiling was enabled to establish actual provider placement; its overhead is included in the measured integration, so the numbers are not an uninstrumented ONNX ceiling.

## Current SAM2 baseline

The reference implementation is unchanged SAM 2.1 Tiny / PyTorch 2.9.0 / MPS float16 autocast with the existing 360×640 study view, 640 encoder, bounded source/attention adapter and offload settings. The two existing short-run measurements are reused transparently. Their movies and masks are re-read for identical diagnostic calculations and visual review.

Both broccoli regions are represented by the end of this cold-start difficult segment. This does not erase the prior full-video result: that run needed one complete broccoli-mask correction at source frame 820. No extra correction was inserted into these short tests. Starting fresh at 740 has a different temporal memory history from tracking from frame zero.

Risk is **LOW**: the current stable-ID, correction and SampleEvent connections are already in the study pipeline. The full-lunch reference and existing correction validation remain relevant; no new backend migration is required.

## EdgeTAM MPS

Used the actual [yonigozlan/EdgeTAM-hf](https://huggingface.co/yonigozlan/EdgeTAM-hf) checkpoint, revision `c266ce53b3fc00f0f495b583f6a116c4e57f53bb`, through the supported Transformers `EdgeTamVideoModel` and `Sam2VideoProcessor` streaming APIs. The [video API documentation](https://huggingface.co/docs/transformers/model_doc/edgetam_video) covers mask/point session inputs and video propagation. Local parameter count is **13,895,794**.

Runtime: existing Python 3.12 / Transformers 4.57.1 / PyTorch 2.9.0, with isolated `timm` 1.0.22. Four full masks enter the processor's supported mask-input API; each returned object is mapped back to its fixed semantic ID. MPS float16 inference completed with `PYTORCH_ENABLE_MPS_FALLBACK=0`; there was **no CPU backend fallback**. Pre/postprocessing and state storage on CPU are declared parts of the adapter.

An initial offline load failed before inference because Transformers configuration serialization requests the default RepViT backbone config. Caching that metadata at pinned revision `55e64695f26bb1711730f916e557b464fb46478d` and installing the required timm package resolved setup. No separate backbone model or additional model family was evaluated. The prior setup error is archived separately from the successful run.

Results: **1.011 / 1.053 FPS**, slower than the reference on both clips. Primary masks looked broadly comparable at inspected frames. In the difficult clip the main broccoli group remains tracked, but the moved piece on rice is no longer in the broccoli mask at **859**. Keeping the same nonempty ID therefore does not preserve local semantic provenance. Rice labeling over that moved piece is correspondingly unreliable. No missing/renamed ID key or empty mask was detected; the failure is spatial content, not bookkeeping.

Peak sampled MPS live allocation was approximately **0.548 GB**, sampled driver allocation **3.015 GB**. These completed-frame samples are not exact intra-kernel peaks and are not additive with RSS.

Risk is **MEDIUM**: the framework mostly matches the study stack and same-ID correction APIs exist, but the processor/session adapter, mask correction behavior, status diagnostics and study integration would need validation. This benchmark does not switch application backend selection.

## EdgeTAM CoreML

**RUN SUCCESSFUL — native Core ML, both 120-frame segments completed.** The previous early-stop policy has been removed from dispatch and its historical records are archived as `superseded_coreml_early_stop.json` and per-clip `superseded_early_stop.json`. They no longer prevent inference. No other backend was rerun.

Used the actual [AhmadYarAI/EdgeTAM-CoreML-Video](https://huggingface.co/AhmadYarAI/EdgeTAM-CoreML-Video) packages at revision `6bfdd4765e42508c7707566fff52e65add8b8e3a`, unchanged. The image encoder, point initializer, memory encoder and propagator all loaded as native `_MLModelProxy` instances with compiled `.mlmodelc` paths. Each clip made **120 encoder, 4 initializer, 4 memory-encoder and 476 propagator calls** through `coremltools.models.MLModel.predict`. No PyTorch, ONNX Runtime or MLX module was imported in either inference process; no learned substitute or optical flow was used. `summary.json`, `runtime_audit.json` and `environment_coreml.json` retain the evidence, package hashes and versions.

Runtime: isolated Python 3.12, coremltools **9.0**, published float16 ML Program tensors, **CPU_AND_GPU**, as recommended by the package author. This configuration allows Apple's CPU and GPU and **excludes the Neural Engine**. Successful native prediction proves Core ML execution; it does **not** establish per-operation GPU placement or a CPU/GPU time split. Those physical execution details were not observable from the synchronous prediction API, and no utilization claim is made. CPU operations inside Core ML are allowed by this configuration; there was no switch to a different inference runtime.

The first setup load failed with `NSCocoaErrorDomain Code=4`, `Failed to modify path .../weights/weight.bin/ during compilation`, because the downloaded Hugging Face packages contained relative cache symlinks. Copying the four packages with dereferenced files resolved this. All model and weight bytes were checked against the pinned snapshot. A load-only preflight compiled/loaded the four packages before measurement; no inference warmup was performed. After that setup fix, **no prediction errors, nonfinite tensors or unsupported-operation failures occurred in either clip**. This is an asset-layout issue, not evidence of an unsupported model operator.

The minimal experimental adapter shares one frame encoder across four independent object banks, preserving the canonical ID mapping. Each bank holds one conditioning entry, six recent spatial memories and up to sixteen object pointers; unused fixed tensor slots are attention-masked. Host preprocessing, memory assembly and output resizing are included in processing time. The repository supplies the four graphs and interface documentation, rather than a runnable Python temporal orchestrator; this adapter is an untuned integration, not a parity-certified reproduction of the author's demo. No conversion, retraining, point sweep, recovery logic or optimization was attempted.

| Metric | Primary 0–119 | Difficult 740–859 |
|---|---:|---:|
| Model load, including runtime import | 1.651 s | 1.630 s |
| State initialization, including initial predictions | 7.018 s | 0.616 s |
| Active propagation | 55.301 s | 53.116 s |
| Active processing, including model/state load | 63.975 s | 55.365 s |
| Effective FPS | **1.8757** | **2.1674** |
| Total active time, including export | 67.172 s | 58.421 s |
| Peak process RSS | 434,503,680 B | 416,481,280 B |
| Missing/renamed ID keys | 0 / 0 | 0 / 0 |
| Empty broccoli masks | 0 | **4: frames 811–814** |
| Other empty food masks | 0 | 0 |

First-use runtime costs are included in the primary state-initialization phase; subsequent initialization was cheaper. These one-pass numbers include that difference rather than amortizing or excluding it. Relative to the existing historical SAM2 measurements, effective FPS is approximately **36% / 53% higher**, but remains below real-time playback and fails the required quality criterion. RSS excludes some Core ML service/GPU allocations.

**Exact integration limitation:** the initializer has fixed `point_coords [1,1,2]` and `point_labels [1,1]` inputs. It exposes no box, multi-point or mask-prompt input. Four object sessions can run, but a single positive point does not reliably initialize a whole food group. The resulting initializer-mask IoU against the unchanged seed masks is recorded only as an initialization diagnostic, **not ground-truth accuracy**:

| Clip | Rice | Broccoli | Tofu | Chicken |
|---|---:|---:|---:|---:|
| Primary | 0.946 | **0.099** | **0.092** | 0.910 |
| Difficult | 0.921 | **0.158** | **0.222** | **0.045** |

The primary broccoli track covers one stalk and tofu one piece. In the difficult clip broccoli disappears entirely for four frames, then recovers only part of the original group. The **relocated broccoli at frame 859 is completely absent from the broccoli mask**, while the rice mask extends across that location. Chicken retains only a small portion of its reviewed group. No large spurious broccoli region was evident in the inspected clean frames; severe missing coverage and rice covering relocated broccoli are the main failures. All four ID keys remain present, but **all four useful tracks do not survive**. Small confident masks are not proof of complete semantic-component coverage.

Risk is **HIGH**. Restoring equivalent full-food initialization and the study's complete-mask correction interface would require a supported mask/multi-point initializer and corresponding object-pointer path, likely graph re-export plus validation, rather than simply assigning four IDs. Feeding reviewed pixels only to the memory encoder while retaining a point-derived pointer was not used as an unvalidated workaround. That conversion/integration work was not undertaken. SampleEvent/correction integration remains unvalidated. These results reject this supplied untuned integration as a replacement; they do not prove that every CoreML conversion or EdgeTAM architecture must have the same quality problem.

Evidence: [primary review](../../results/apple_tracking_comparison/primary/edgetam_coreml/visual_review.png), [difficult review](../../results/apple_tracking_comparison/difficult/edgetam_coreml/visual_review.png), [relocated broccoli at 859](../../results/apple_tracking_comparison/difficult/edgetam_coreml/broccoli_859.png), [dropout at 811–814](../../results/apple_tracking_comparison/difficult/edgetam_coreml/broccoli_dropout_811_814.png). These are assistant visual judgments, not researcher sign-off.

## EfficientTAM ONNX

Used the actual requested [egordm/efficienttam-ti-512](https://huggingface.co/egordm/efficienttam-ti-512) **FP16** bundle, revision `ef8a773fc653fc46a2e87dd182cac0f8ef980cc1`, through its author's [Kubrick runtime](https://github.com/egordm/kubrick-tracking/tree/9f19858a7f06680cf818dbb0b4634667b56db740). No unrelated segmentation model substitutes for its five ONNX graphs. The provided runtime uses its default SAMURAI memory/lifecycle/Kalman policy; this is software orchestration around EfficientTAM, not another learned model or a new benchmark-specific recovery system.

Runtime: isolated Python 3.14.10, ONNX Runtime 1.32.0, `kubrick-tracking` 0.1.0 at the pinned commit, native 512 encoder. Full masks are passed as `MaskPrompt`; four returned internal subject IDs map to the same four meal IDs. Every frame is processed. No dummy warmup inference is excluded: `warmup_iters=0`, so initialization and first-use costs are measured. No provider/threshold/precision sweep was performed.

The available local providers include CoreML and CPU. The repository's published Apple-Silicon preset is used: image encoder, prompt encoder and memory attention are explicitly on CPU; mask decoding and memory encoding use CoreML with CPU partitions where needed. This is the supported local mixed-provider configuration, not a CUDA assumption. Profiling observed the following in **each clip**:

| Module | Observed provider kernel events |
|---|---|
| Image encoder | CPU: 91,920 |
| Prompt encoder | CPU: 765 |
| Memory attention | CPU: 458,388 |
| Mask decoder | CoreML: 960; CPU: 960 |
| Memory encoder | CoreML: 480 |

Counts establish placement, not FLOP shares, utilization or time percentages. CoreML provider events do not identify which physical compute unit CoreML chose. Whole-backend automatic fallback was disabled; **explicit CPU work/partitions did occur** and are reported. Simply listing CoreML as available would have overstated acceleration.

Results: **0.895 / 0.934 FPS** in this instrumented reference integration, slower than SAM2. The moved broccoli piece is represented at frame **859**, but the broccoli mask is completely absent for frame **801** despite visible broccoli, then recovers. At 859 the output also bridges the main and moved regions across some plate/rice space. These issues can disrupt or misplace current Condition B history; the backend is not graded GOOD for broccoli merely because it eventually recovers.

Peak RSS was **2.758 / 2.207 GB**. These figures include substantial ORT profiling buffers; primary trace analysis also loaded a large JSON trace, whereas the difficult run streamed analysis. The difficult run's pre-analysis high-water RSS was 2.206 GB. This is disclosed diagnostic overhead, not evidence that the neural network alone requires that much RAM. Profile recording overhead remains included in processing time; trace export/analysis contributes to total active time. Faster uninstrumented or custom provider configurations were not tested and are not ruled out.

Risk is **HIGH**: a new Python/runtime environment, five sessions, mixed-provider behavior and additional memory/lifecycle rules increase maintenance. The FoodComponent adapter works for this benchmark, but existing correction controls and SampleEvent use have not been validated with this backend. Re-seeding subjects is not assumed equivalent to the current in-place SAM2 correction workflow.

## Broccoli stress-test comparison

The [focused frame-859 image](../../results/apple_tracking_comparison/difficult/broccoli_859.png) shows RGB / SAM2 / EdgeTAM MPS / EfficientTAM without labels covering the food. These are visible output comparisons, not manual ground-truth masks.

| Backend | Main group at 859 | Moved piece at 859 | Important failure | Potential Condition B harm |
|---|---|---|---|---|
| SAM2 MPS | Present | Present | Temporary tofu uncertainty near 820; known prior full-run correction requirement | Requires normal clean-frame review |
| EdgeTAM MPS | Present | **Missing** | Broccoli ID excludes the moved piece at 859 | **Yes**, incorrect/missing local provenance |
| EdgeTAM CoreML | **Partial: one stalk** | **Missing completely** | Empty at 811–814; severe group under-coverage; moved piece also covered by rice ID | **Yes**, lost and misassigned local provenance |
| EfficientTAM ONNX | Present | Present | Broccoli absent at 801; extra connecting mask at 859 | **Yes**, temporary history loss and false region support |

For context, broccoli mask area at 859 is 16,631 / 11,976 / 18,560 pixels for SAM2 / EdgeTAM / EfficientTAM. Larger is not necessarily better: EfficientTAM includes a bridge. These areas are **not recall or accuracy**. Adjacent broccoli mask IoU on the difficult clip averages approximately 0.910 / 0.886 / 0.846; these are temporal consistency diagnostics, not accuracy metrics.

Identical per-frame diagnostics are retained for all completed backends: adjacent mask IoU, area ratios, centroid displacement, cross-food overlap, empty/missing-mask counts, abrupt area changes, and connected-region counts/largest-region fraction. All four ID keys are retained. All four masks are nonempty throughout SAM2 and EdgeTAM; ONNX has **one empty broccoli frame out of 120** on the difficult clip. Semantic correctness is assessed against RGB separately, not inferred from those keys.

Here “EdgeTAM” in the preceding diagnostic comparison refers to the earlier **MPS** run. Native CoreML has **four empty broccoli frames** on the difficult clip. Its frame-859 broccoli area is only **3,101 pixels**, versus its 14,992-pixel seed, and its difficult adjacent broccoli-mask IoU averages **0.791**. These describe missing coverage/consistency, not measured recall or accuracy.

## Provisional visual review and researcher checklist

Representative inspections: 0, 30, 60, 90, 119 and 740, 770, 800, 801, 820, 840, 859. These tables are assistant judgments from those images; they are not a human researcher's completed assessment. The [blank manual checklist](../../results/apple_tracking_comparison/researcher_review.md) and `assistant_visual_review.json` preserve that distinction. Potential Condition B harm is an inference from mask behavior; no participant study was run as part of this benchmark.

| Primary backend | Rice | Broccoli | Tofu | Chicken | Worst visible issue / frame | Material Condition B harm observed |
|---|---|---|---|---|---|---|
| SAM2 MPS | GOOD | GOOD | ACCEPTABLE | GOOD | Minor boundary differences / 119 | No |
| EdgeTAM MPS | GOOD | GOOD | ACCEPTABLE | GOOD | Minor boundary differences / 119 | No |
| EdgeTAM CoreML | GOOD | **POOR** | **POOR** | ACCEPTABLE | One stalk and one tofu piece rather than complete groups / 30–119 | Yes |
| EfficientTAM ONNX | GOOD | GOOD | ACCEPTABLE | GOOD | Minor boundary differences / 119 | No |

| Difficult backend | Rice | Broccoli | Tofu | Chicken | Worst visible issue / frame | Potential material Condition B harm |
|---|---|---|---|---|---|---|
| SAM2 MPS | GOOD | ACCEPTABLE | ACCEPTABLE | GOOD | Tofu boundary uncertainty during manipulation / 820 | No persistent clean-frame failure in this clip |
| EdgeTAM MPS | ACCEPTABLE | **POOR** | ACCEPTABLE | GOOD | Relocated broccoli missing from its mask / 859 | Yes |
| EdgeTAM CoreML | ACCEPTABLE | **POOR** | **POOR** | **POOR** | Relocated broccoli missing / 859; empty broccoli / 811–814; severe tofu/chicken under-coverage | Yes |
| EfficientTAM ONNX | GOOD | ACCEPTABLE | ACCEPTABLE | GOOD | Broccoli mask suppressed / 801; connecting false region / 859 | Yes |

Status/confidence warnings are backend-specific: SAM2 diagnostics, EdgeTAM's minimal adapter and Kubrick lifecycle gates differ. Their warning rates are not a common accuracy scale. Rice/chicken generally follow camera translation/rotation in the inspected clips; tofu changes under occlusion and recovers. This is a qualitative real-video check, not a controlled rotation/translation ground-truth test.

## Videos and reproducibility

There are eight per-backend `tracking.mp4` files, including the new native CoreML videos at `results/apple_tracking_comparison/primary/edgetam_coreml/tracking.mp4` and `results/apple_tracking_comparison/difficult/edgetam_coreml/tracking.mp4`. Both new movies were decoded through all 120 frames. The existing [difficult side-by-side movie](../../results/apple_tracking_comparison/difficult/side_by_side.mp4) is retained unchanged in its original SAM2 / EdgeTAM MPS / EfficientTAM order; use the separate CoreML evidence images above for the new comparison. Every movie uses the same semantic labels, stable-ID colors, opacity, source frame numbers and 30-FPS playback. MP4 encoding uses `mp4v`. No full-length comparison was rendered.

Inputs, weights, virtual environments and outputs are ignored local artifacts. Optional experimental packages are pinned separately in `benchmarks/requirements/requirements-apple-video-mps-eval.txt`, `benchmarks/requirements/requirements-apple-video-onnx-eval.txt` and `benchmarks/requirements/requirements-apple-video-coreml-eval.txt`. The study `.venv` and root dependency lists were not upgraded in this comparison. Model snapshots are pinned above; `.cache/apple_tracking_eval/models.json` records them, and each evaluated model's `path.txt` points at its local snapshot. RepViT metadata's `refs/main` cache entry points to the pinned config revision, preventing Transformers' incidental default-config serialization from attempting a network lookup.

Exact commands used for the evaluated alternatives, after local assets are available:

```bash
HF_HUB_CACHE=.cache/apple_tracking_eval/huggingface \
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 \
caffeinate -i .venv/bin/python -m tools.compare_apple_tracking \
  --backend edgetam_mps --segment primary

caffeinate -i .cache/apple_tracking_eval/onnx-venv/bin/python \
  -m tools.compare_apple_tracking --backend efficienttam_onnx --segment primary
```

Use `--segment difficult` for the identical 740–859 range. Existing successful measurements are retained without rerunning inference; `--force` requests a new bounded run explicitly. CoreML's CLI now dispatches native inference directly and ignores historical early-stop records. The following were the **only model-inference commands run in the CoreML follow-up**:

```bash
caffeinate -i .cache/apple_tracking_eval/coreml-venv/bin/python \
  -m tools.compare_apple_tracking --backend edgetam_coreml --segment primary
caffeinate -i .cache/apple_tracking_eval/coreml-venv/bin/python \
  -m tools.compare_apple_tracking --backend edgetam_coreml --segment difficult
```

For a fresh checkout, create that separate Python 3.12 environment from `benchmarks/requirements/requirements-apple-video-coreml-eval.txt`, download the pinned four packages, and copy the snapshot's `models/*.mlpackage` directories with symlinks dereferenced into `.cache/apple_tracking_eval/edgetam_coreml/materialized/`. Reuse the already prepared benchmark inputs and reviewed masks. No model conversion is required to reproduce this measured, point-initialized integration.

```bash
.venv/bin/python -m tools.compare_apple_tracking --summarize
```

This recomputes diagnostics from cached masks without running another model. It was **not invoked in the CoreML follow-up**, to keep all old artifacts unchanged; only the two new CoreML diagnostic files and corresponding comparison/review rows were added. Four model-free tests pass for deterministic prompts, baseline cache/timing honesty, streamed provider-profile parsing, and dispatch of native CoreML despite an old early-stop status. They run no learned model.

## Recommendation

**KEEP CURRENT SAM2 MPS.** Native CoreML is approximately 36% / 53% faster in these single primary/difficult runs, but fails the equally required comparable-quality criterion: whole food groups are severely under-covered, the moved broccoli region is lost, and broccoli has four empty frames. A major initializer/correction integration effort is not justified by this result. SAM2 preserves both broccoli regions in this stress check and already has the validated correction/SampleEvent integration. The earlier MPS and ONNX findings and measurements remain unchanged. No further backend was tested or optimized.

No default, tracking algorithm, study flow, sampling, sensor, logging, scenario, interview or Condition A/B behavior was changed. Previous MobileSAM results were retained and that model was not evaluated again. No additional learned model family, training, cloud inference or CUDA optimization was introduced.

## Study readiness

**Can the recommended backend support the current HCI experiment on this MacBook without NVIDIA CUDA? YES**, for the current controlled researcher-operated recorded-video workflow with initial mask review and occasional correction. This comparison does not establish real-time camera operation, external-camera capture support or external-camera latency. Those have not been validated here.

## Exact command

From the repository root, this reproduces a **fresh, bounded 120-frame** recommended-backend timing run in a separate output directory:

```bash
caffeinate -i .venv/bin/python -m tools.track_food \
  --config configs/lunch_sam2_study.yaml \
  --initial-masks results/real_videos/lunch_IMG_2807/reviewed/initial_tracking_masks \
  --benchmark --start-frame 0 --force \
  --output results/apple_tracking_comparison/reproduced_sam2_primary
```

It processes frames 0–119, not the whole recording. The reference measurements used in this report were reused from the preceding valid runs; this reproduction command was not executed again during the comparison.
