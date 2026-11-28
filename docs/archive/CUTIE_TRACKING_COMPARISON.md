> **Historical research record.** Measurements and implementation statements below describe that recorded stage, not current installation instructions. Use [Getting started](../GETTING_STARTED.md) and [Project overview](../PROJECT_OVERVIEW.md) for the live CUTIE study. Referenced local results are not included in Git.

# Cutie small tracking comparison

**Recommendation: SWITCH TO CUTIE-SMALL.** The zero-intervention runs measured **2.66 FPS primary / 3.08 FPS difficult**, versus the optimized SAM2 preset's existing **1.77 / 1.90 FPS**. This is approximately **50% / 62% faster**. All four foods remain at least ACCEPTABLE in assistant visual review, and both broccoli regions are retained through source frame 859. This is a benchmark decision: the production backend and experiment suite remain unchanged.

Primary performance remains below the preferred approximately 3 FPS, and neither clip reaches 5+ FPS. These are material gains, with comparable tracking quality, rather than a claim of real-time operation. The measurements are single runs on a shared Mac with active paging; they are not isolated hardware ceilings or calibrated accuracy results.

| Backend | Primary FPS | Difficult FPS | Memory | Rice | Broccoli | Tofu | Chicken | Integration Risk |
|---|---:|---:|---:|---|---|---|---|---|
| Optimized SAM2 MPS | 1.77 | 1.90 | 0.80 / 0.90 GB RSS | ACCEPTABLE | ACCEPTABLE | ACCEPTABLE | GOOD | LOW |
| Cutie-small | **2.66** | **3.08** | **0.63 / 0.76 GB RSS** | ACCEPTABLE | ACCEPTABLE | ACCEPTABLE | GOOD | **MEDIUM** |

Memory lists primary/difficult process lifetime high-water RSS in decimal GB. Cutie's sampled peak MPS driver allocation is **2.40 GB**, higher than SAM2's **1.70 GB**; lower process RSS therefore does not establish lower total unified-memory use. Allocator/RSS counters are not additive. Headline grades use the worse clip; primary Cutie rice and broccoli are GOOD. Visual review is by the assistant, not researcher sign-off.

## Matched inputs and reference reuse

- Primary: the same **0–119** source frames and researcher-reviewed initialization.
- Difficult: the same **740–859** source range, including hand/chopsticks, broccoli relocation and food repositioning. Initialization is the same cached frame-740 mask snapshot used previously, not new human ground truth or restored SAM memory.
- Same **360×640 width×height** RGB view and four canonical identities: `component_01` rice, `component_02` broccoli, `component_03` tofu, `component_04` fried chicken.
- Cutie receives all four complete binary masks as channels through `InferenceCore.step(..., idx_mask=False)`. Disconnected regions are retained; no clicks, boxes, detector, new segmentation prompts or initial recognition run substitute for those masks.
- Source hashes, initialization-mask fingerprints, bounds, frame counts and resolution match the optimized reference. The optimized SAM2 masks/videos and original fresh-run measurements were reused from `results/sam2_memory_optimization/c_ptr4/`. **No SAM2 inference was rerun**, and the older 1.3-FPS preset was not the comparison baseline.

Cutie keeps the input size and pads four pixels on each side to satisfy stride 16: **368×640 internally**, restored to **360×640** on output. There is no lower-resolution resize or crop. The reference SAM2 preset uses its existing 640×640 square internal encoder; that architecture-specific difference is disclosed rather than forcing Cutie to distort or downscale the meal view.

## Cutie runtime

Used the official [Cutie repository](https://github.com/hkchengrex/Cutie), pinned to commit **`ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a`**, and the official **`cutie-small-mega.pth`** from the [v1.0 pretrained-model release](https://github.com/hkchengrex/Cutie/releases/tag/v1.0). The [official small config](https://github.com/hkchengrex/Cutie/blob/ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a/cutie/config/model/small.yaml) uses a ResNet-18 pixel encoder. Only this small checkpoint was downloaded or evaluated; the convenience loader that selects the base checkpoint was not used.

Checkpoint size is **115,170,909 bytes**; SHA256 is `f8b52a9c68e7d84f26d52eb771613ad36f7c6ac46a193e093e12ca39f27dd48f`. All **359 state entries matched strictly**, with **28,747,578 learned parameters**. Redundant ImageNet initialization downloads were disabled during construction; every parameter was then replaced by the complete official checkpoint, with strict checking. No random missing parameters, training, fine-tuning, other Cutie checkpoint or substitute architecture were used.

Hardware/runtime: Apple M1 MacBookPro17,1, 16 GB unified memory, macOS 27.0.1, Python 3.12.4, PyTorch **2.9.0**, torchvision **0.24.0**, Hydra **1.3.8**, OmegaConf **2.3.1**. Only the missing inference dependency, **einops 0.8.1**, was installed into `.cache/cutie_eval/deps`; the study environment and root dependency lists were not upgraded. Source/model/runtime details are recorded in `environment.json` under the result directory.

The official scripting example uses CUDA mixed precision. The isolated adapter maps its autocast context API to **MPS float16 autocast**, preserving the original explicit float32 sections for sensory updates, summaries and decoding. This is a portability shim, not a source fork or memory-policy redesign. The upstream repository documents Ubuntu testing rather than claiming macOS support; compatibility here is established by these local runs. See the [scripting example](https://github.com/hkchengrex/Cutie/blob/ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a/scripting_demo.py).

**Actual placement:** all **267 parameter tensors**, **94 buffers**, and all **120 prediction outputs per main clip** were on `mps:0`. `PYTORCH_ENABLE_MPS_FALLBACK=0` was enforced throughout. **Unsupported-operation CPU fallbacks: zero.** No whole-model CPU substitution occurred. CPU video decoding, tensor preparation, checkpoint loading and returned-mask conversion remain normal host work. No Metal kernel-utilization or physical bandwidth claim is made.

A two-frame float32 compatibility smoke test preceded the measured runs. Main results use one mixed-precision configuration with no excluded dummy warmup. First-use costs are included in initialization. No precision/provider/parameter sweep or extensive optimization was performed.

## Multi-object behavior

There is **one `CUTIE` network and one `InferenceCore` for all four objects**, with `single_object=False` and the official `chunk_size=-1` setting. The image encoder/key computation is shared per frame. Objects first introduced together occupy one shared key bucket; visual values, sensory state and accumulated object summaries remain indexed by object ID. Object-specific model work is processed in grouped tensors, rather than launching four independent full trackers. The [memory manager](https://github.com/hkchengrex/Cutie/blob/ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a/cutie/inference/memory_manager.py) and [feature store](https://github.com/hkchengrex/Cutie/blob/ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a/cutie/inference/image_feature_store.py) implement this sharing.

The adapter maps real integer IDs 1–4 to the original semantic IDs and uses Cutie's official output-ID remapping. All four keys and nonempty masks survived all 120 frames of both main runs. No label reassignment or whole-food identity switch was observed in inspected frames. An existing ID is not treated as proof of complete coverage.

The published `dataset=generic` policy is retained: memory update every **5 frames**, staggered sensory updates **5**, long-term memory enabled, work-memory settings **10/5**, **128** consolidation prototypes, **10,000** long-term tokens, **2,000** buffer tokens, and top-k **30**. The first annotated memory is permanent. Every RGB frame still receives an inference step; memory-update frequency is not frame skipping. No memory or object-count tuning was applied.

## Broccoli stress case

The zero-intervention Cutie run **retains the main group and relocated piece at 840 and 859**, matching the optimized SAM2 reference's key clean-frame outcome. It does not completely lose either semantic track; there are **zero empty broccoli masks** in the 120-frame difficult sequence. Partial coverage shrinks during hand occlusion and recovers after manipulation.

Cutie is not artifact-free. There are temporary false connections/support on chopsticks while moving broccoli, notably a strip crossing the tofu region at **820**. The optimized reference also has its accepted temporary bridge during manipulation; Cutie's clean-frame relocation coverage is not materially worse in this review. There is no persistent hand/background takeover or false connecting region evident at 859. Broccoli is **ACCEPTABLE**, not GOOD, on the difficult clip.

The focused comparison is [broccoli_859.png](../../results/cutie_comparison/review/broccoli_859.png). Context is retained in `review/difficult_1.png` through `_3.png`. Inspection frames include 770, 798, 801, 811, 820, 840 and 859. These images compare predictions against RGB; they are not manual ground-truth masks or recall measurements.

## Occlusion behavior

Rice remains stable overall, with local boundary uncertainty around the moving broccoli and exposed plate. Tofu is partly occluded by the hand/chopsticks and loses visible coverage temporarily, then recovers on clean frames at 840/859. Chicken remains associated with its original region, with only small boundary differences. No entire tofu/chicken mask disappears.

| Clip | Rice | Broccoli | Tofu | Chicken | Worst inspected source frame / issue |
|---|---|---|---|---|---|
| Primary | GOOD | GOOD | ACCEPTABLE | GOOD | 119: small food/sauce boundary differences |
| Difficult | ACCEPTABLE | ACCEPTABLE | ACCEPTABLE | GOOD | 820: transient broccoli-on-chopstick support over tofu; partial occlusion boundaries |

Per-frame consistency proxies are saved as `stability.csv` and `stability.json`: adjacent mask IoU, area changes, centroid movement, overlap, empty/missing masks and sudden area jumps. All foods have zero empty/missing frames and zero label changes. Difficult adjacent mask IoU averages **0.970 rice / 0.902 broccoli / 0.945 tofu / 0.984 chicken**. These are **not accuracy metrics**. Cutie's categorical output is mutually exclusive after initialization, so low overlap is partly a property of its output representation, not evidence of superior segmentation accuracy. Confidence/status warnings also differ from SAM2's diagnostics.

## Permanent memory and correction support

The pinned [InferenceCore](https://github.com/hkchengrex/Cutie/blob/ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a/cutie/inference/inference_core.py) exposes `force_permanent=True`. The [official GUI commit path](https://github.com/hkchengrex/Cutie/blob/ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a/gui/main_controller.py) supplies a full object-mask stack. A researcher correction can replace the broccoli plane of the current complete state and commit the frame as permanent memory. The shared frame key and all four object values are stored; this is not an independently pinned broccoli-only state.

One secondary difficult-segment diagnostic injects the existing full broccoli correction proposal at **820**, with the other food channels taken from the main run's cached predictions at that same frame. There is no additional segmentation to construct those channels. It uses the official complete-stack call with `idx_mask=False` and `force_permanent=True`. Permanent storage grows from **920 to 1,840 tokens**, remains 1,840 at **859**, and both broccoli regions remain represented. The proposal is an existing local validation artifact, not fresh researcher annotation or ground truth.

The first attempt passed only the known broccoli ID and failed with a **one-mask-channel versus four sensory states** shape mismatch. In this pinned API, the known-ID subset does not enter the expected partial-prediction merge path. Using the official GUI's full-stack convention resolved the same diagnostic without changing upstream code. The error trace is retained as `partial_id_correction_failure.json`. This was not an unsupported MPS operation or CPU fallback.

The successful corrected movie and masks are under `correction_diagnostic/difficult/`, explicitly labeled as a diagnostic. **Neither corrected output nor its timing is used for the main comparison, grades or recommendation.** This verifies a useful correction primitive; it does not implement the application's correction UI or validate the entire SampleEvent workflow.

## Performance

| Metric | Primary 0–119 | Difficult 740–859 |
|---|---:|---:|
| Frames | 120 | 120 |
| Input / padded internal W×H | 360×640 / 368×640 | 360×640 / 368×640 |
| Model load | 1.982 s | 1.501 s |
| Initial state / first mask memory | 2.305 s | 0.464 s |
| Active propagation and output conversion | 40.844 s | 37.035 s |
| Active tracking, including model/state initialization | **45.135 s** | **39.001 s** |
| Effective tracking FPS | **2.659** | **3.077** |
| Total active time, including persistence/cleanup/export | 47.516 s | 41.746 s |
| Peak process RSS | 629,981,184 B | 760,217,600 B |
| Sampled peak MPS live allocation | 212,172,288 B | 212,172,288 B |
| Sampled peak MPS driver allocation | 2,401,124,352 B | 2,403,221,504 B |
| Automatic CPU fallback count | **0** | **0** |
| System swap-in / swap-out during run | 8.19 / 0 MiB | 1.63 / 0 MiB |

Timing uses the project's `CLOCK_UPTIME_RAW` active clock with idle sleep inhibited. Effective FPS is 120 divided by model/state initialization plus synchronous per-frame tracking calls; rendering is excluded. Pre/postprocessing remains in the adapter calls. No per-operation profiler ran during main timing. The larger primary state-initialization cost is included rather than amortized away.

The optimized SAM2 reference retains its original uncached timings: **67.685 / 63.161 active seconds**, **1.7729 / 1.8999 FPS**. Cutie saves approximately **22.55 / 24.16 active seconds per 120 frames**, or **1.500× / 1.619× FPS**. No cached replay time is represented as inference performance.

System-wide paging was sampled every five seconds. Both Cutie runs observed swap-ins, and prior SAM2 runs also had paging. Runs were serial, but the reference was measured earlier and other applications were not isolated; there is no claim that timing differences are exclusively caused by architecture. Main environment package versions match the reference. The observed improvement is large enough to favor Cutie, while the raw figures remain workload-specific rather than a hardware ceiling.

## Integration risk

**MEDIUM.** The same PyTorch/MPS framework, full-mask initialization, persistent semantic IDs and permanent-mask commit support make this a plausible fit. The experimental adapter returns the existing `FoodComponent` type at the same geometry. There are no automatic CPU fallbacks and only one new inference dependency.

The remaining work is a new tracker lifecycle/memory manager, maintaining the MPS autocast portability shim, handling complete-state correction commits, and validating SampleEvent/correction behavior end to end. The upstream repository does not certify this Mac stack. No claim is made that the study suite already runs Cutie, and no production selector, SAM2 implementation, study logic, sampling, sensor, BEFORE/AFTER detection, logging, UI or camera code was changed.

## Artifacts and reproduction

- [Primary Cutie video](../../results/cutie_comparison/cutie_small/primary/tracking.mp4)
- [Difficult Cutie video](../../results/cutie_comparison/cutie_small/difficult/tracking.mp4)
- [Difficult optimized SAM2 vs Cutie video](../../results/cutie_comparison/difficult_sam2_vs_cutie.mp4), with labeled left/right columns
- `results/cutie_comparison/comparison.json`, per-run `summary.json`, `paging.json`, cached masks and consistency files
- `results/cutie_comparison/assistant_visual_review.json`, `environment.json`, and the separate correction-diagnostic artifacts

Movies use the same project renderer, semantic labels, stable-ID colors, translucent masks, source frame numbers, 30-FPS playback and `mp4v` encoding. Each main/side-by-side movie decodes all 120 frames. No full 863-frame movie was rendered. Frame zero displays the reviewed initialization, as in the shared experimental harness.

The optional dependencies are pinned in `benchmarks/requirements/requirements-vision-cutie-eval.txt`; source and weights are ignored local cache artifacts. The checkpoint is loaded explicitly with `model=small`. `checkpoint_config_audit.json` records normalization of an initially unused eval-config default filename in metadata; the actual loaded path, strict key matching and checkpoint hash always identified the small checkpoint.

After the pinned source, checkpoint and isolated dependency are available, run from the repository root:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m tools.benchmark_cutie --segment primary

PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TQDM_DISABLE=1 \
caffeinate -i .venv/bin/python -m tools.benchmark_cutie --segment difficult

.venv/bin/python -m tools.summarize_cutie
.venv/bin/python -m tools.summarize_cutie --render
```

Existing successful measurements are retained without inference. Use a new `--output` root for fresh timing; the reference still points to the optimized SAM2 results. The optional secondary run is `python -m tools.benchmark_cutie --segment difficult --correction-diagnostic` with the same environment flags. Two model-free tests cover full-mask preservation/order and the MPS autocast scope/restore behavior.

## Final recommendation

**SWITCH TO CUTIE-SMALL.** It provides a clear practical speed gain over the optimized SAM2 preset and preserves acceptable four-food coverage in the difficult segment, including both broccoli regions. The preferred 5+ FPS target remains unmet, and transient manipulation artifacts require the existing researcher-operated review approach. This benchmark ends here; production remains unchanged, and no further model architecture is proposed or tested.
