> **Historical research record.** Measurements and implementation statements below describe that recorded stage, not current installation instructions. Use [Getting started](../GETTING_STARTED.md) and [Project overview](../PROJECT_OVERVIEW.md) for the live CUTIE study. Referenced local results are not included in Git.

# Keep

Audit date: 2026-11-15. This plan accompanies the authoritative [PROJECT_OVERVIEW.md](../PROJECT_OVERVIEW.md). The original audit made no runtime or configuration changes. The conservative follow-up on the same date shortened README, preserved benchmark instructions in [BENCHMARKS.md](../BENCHMARKS.md), added historical document headers, clarified CLI help/config comments, and extended ignore rules. No files were moved or deleted; runtime defaults, algorithms, config values and dependencies remain unchanged. No ML, video processing, downloads, or dataset evaluation were run.

**Deferred technical debt:** current SAM workflows still depend on helpers under `benchmarking`, including `DiskTrackingFrames`, prediction caches and rendering. No shared-helper extraction or runtime restructuring was performed. All structural consolidation and deletion proposals below remain unimplemented.

The current core is known-label initialization, explicit review, official SAM 2 video propagation, fixed semantic IDs, correction/diagnostics, and annotated export. The module/status inventory is in the overview. Classification uses exactly `CORE`, `SUPPORTING`, `LEGACY BUT USEFUL`, `EXPERIMENTAL`, `GENERATED`, `POSSIBLY OBSOLETE`, and `UNCLEAR`. A status describes purpose, not whether deleting a file is safe.

## Current source that is clearly needed

| Files / symbols | Classification | Why retain |
| --- | --- | --- |
| `tools/track_food.py` | CORE | Preferred CLI, review/headless branches, model-free proposal reuse, corrections and export |
| `src/app.py`, `config.py`, `models.py` | CORE | Shared desktop controller, config semantics and public records |
| `src/segmentation.py`, `proposal_selection.py`, `tracking_review.py` | CORE | Real initialization, duplicate filtering, explicit acceptance, semantic identity, verified reuse |
| `src/sam2_tracking.py`, `tracking_backends.py`, `sam2_timeline.py`, `continuous_tracking.py` | CORE | Official predictor adapter, sequential state, diagnostics, correction, interactive/headless runners |
| `src/tracking.py` as a file | CORE | `SAM2TrackingTimeline` inherits its snapshot implementation; the optical-flow class in the same file is legacy |
| `src/video_source.py`, `ui.py`, `mask_editor.py`, `data_logger.py` | CORE | Source decoding, researcher interaction, durable experiment records |
| `src/benchmarking/common.py`, `inference.py`, `visualization.py`, `tracking_rendering.py`, `metrics.py`, `real_video.py` as files | CORE | Current SAM code imports shared helpers, prediction/frame stores, rendering, semantic unions from here |
| Remaining `src/benchmarking/` modules; benchmark preparation/run/render CLIs | SUPPORTING | Active evaluation infrastructure, also transitive dependencies of some shared helpers |
| `tools/compare_tracking.py` | SUPPORTING | Compares completed outputs without running vision models |
| `scripts/check_models.py`, `scripts/make_demo.py`, `src/demo.py` | SUPPORTING | Documented standalone smoke/fixture tools, not dead code because they are outside main runtime |
| `tests/`, packaging/dependency files, `.gitignore`, `data/README.md` | SUPPORTING | Reproduction, regression coverage, artifact boundaries and input setup |

Do not remove the `benchmarking` directory as if it were only an optional experiment. Examples of actual imports:

- `continuous_tracking.py → benchmarking.real_video.DiskTrackingFrames`.
- `tools.track_food → benchmarking.inference.HeadlessInference` and `tracking_rendering.render_tracking_video`.
- `app.py`, `proposal_selection.py`, `tracking_review.py` use benchmark prediction/semantic-mask export helpers.
- `benchmarking.metrics → benchmarking.datasets.normalize_label`, while dataset loading also imports metric helpers inside methods.

This is the strongest organizational confusion after backend defaults. A later extraction of genuinely shared helpers could clarify ownership, but removing these files now breaks the current workflow.

## Configs: keep with explicit scope

| Config | Classification and current use | Cleanup recommendation |
| --- | --- | --- |
| `configs/lunch_sam2.yaml` | CORE; current lunch tracking, SAM Tiny, tracking-only, proposal filtering, MealStates off | Keep as the current worked example; source/weights must already exist locally |
| `configs/lunch_IMG_2807.yaml` | EXPERIMENTAL; same working video, fresh endpoint sampling, different tofu label | Keep as a separate experiment, not an old SAM config to overwrite |
| `configs/lunch_events.yaml` | EXPERIMENTAL; explicit 300→360 and 500→560 pairs | Keep provenance that these are supplied example endpoints, not auto-detected or certified clean frames |
| `configs/benchmark.yaml` | SUPPORTING; dataset/preparation/scoring/render settings | Keep; model defaults already come from app config, avoiding a second model stack |
| `configs/demo.yaml` | SUPPORTING; synthetic labels/sensor fixtures | Keep distinct from pretrained recognition; defaults still enable MealStates |
| `configs/example.yaml` | LEGACY BUT USEFUL; original general sampling example, duplicated model/flow/change settings | Later reduce duplicated defaults and label its workflow clearly; it is not a current SAM starter config |

No checked-in config is proven unused. Options generally still have consumers, but their scope is easy to misunderstand:

- Global defaults select optical flow and MealStates; the preferred tracking CLI unconditionally applies its `--backend` default of SAM, overriding YAML backend selection unless the user passes the flag explicitly.
- `tools.track_food --review` forces tracking-only/filtering and disables MealStates. Headless initialization trusts reviewed masks and does not use the exact same acceptance path.
- `tools.test_video` and `benchmarking.temporal` instantiate optical flow directly. Setting `tracking.backend` to SAM in their app config does not select SAM evaluation.
- `tracking.min_points`, `confidence_threshold`, and `max_motion_pixels` apply to optical flow. SAM has `tracking.sam2` and `tracking.diagnostics` settings. Do not present all tracking knobs as shared.
- `meal_states.playback_tracking: false` skips continuous playback masks in MealState mode; `true` enables the timeline while authoritative endpoint segmentation remains separate.
- `change_detection.align` is the older translation comparison setting; `meal_states.align` controls endpoint ECC/Euclidean alignment. They are not aliases.
- `model.local_files_only` governs recognition; video checkpoint resolution always requests local cached weights. Implicit Tiny video revision/cache settings are shared with image SAM; other sizes do not have an equivalent explicit revision field.
- Application paths resolve relative to YAML. Some tool prediction-cache roots are fixed at `.cache/benchmark_predictions` relative to the working directory, while the benchmark has a configurable cache root. CLI output roots also resolve from the working directory.

For a future config cleanup, keep common defaults in code and small mode-specific overrides in YAML. An `examples/` versus `experiments/lunch/` distinction inside `configs/` would help, but changing paths/defaults is outside this audit.

## Dependencies: retain, clarify their boundaries

| Definition | Current role | Finding |
| --- | --- | --- |
| `requirements.txt` / `pyproject.toml` base | NumPy, OpenCV, PyYAML | CORE runtime stack; duplicated definitions currently agree |
| `requirements-ml.txt` / `ml` extra | torch 2.9.0, torchvision 0.24.0, transformers 4.57.1, Pillow | Optional for real automatic initialization/endpoints; pins agree |
| `requirements-sam2.txt` | Official SAM-2 Git dependency pinned to `2b90b9f5ceec907a1c18123530e92e794ad901a4` | Required for uncached SAM video propagation; currently no matching `sam2` packaging extra |
| `requirements-benchmark.txt` | Includes ML requirements, datasets 4.0.0 and pyarrow 21.0.0 | Complete benchmark requirements path |
| `benchmark` extra in `pyproject.toml` | datasets, pyarrow and Pillow only | Unlike the requirements file, it does not include `ml`; installing only this extra does not provide the pretrained inference stack |
| `test` extra | pytest >=8,<10 | Development dependency; not listed as a separate requirements file |

No clearly unused declared dependency was established. `torchvision` and the official package's Hydra/OmegaConf/iopath helpers can be required by upstream code despite no direct project import. `pyarrow` is part of dataset compatibility, not dead weight merely because source does not import it directly. `huggingface_hub` is imported directly but presently obtained transitively; consider declaring that relationship explicitly in a future packaging change.

Keep `opencv-python`: the desktop UI needs its GUI build, and existing MP4 exports need codec support. Do not replace it with a headless build as an audit cleanup. Installation/build instructions for official SAM rely on the existing torch environment; retain their version-specific context. `scripts` is not in the packaged setuptools list, so those commands are checkout development utilities. The installed console command still targets the broad app rather than the preferred tracking wrapper.

## Tests: keep all current coverage

Static inspection parsed 77 Python files across `src`, `tools`, `scripts`, and `tests`. The suite was not executed: model-free tests still create/decode videos and generate trial artifacts, contrary to this audit's no-video-processing scope. Existing reports record a 92-test pass at the SAM stage; this audit does not renew that claim.

The documentation-cleanup follow-up ran 12 selected unit tests successfully (config, simulated sensor, metrics, fake-segmenter cache, CLI errors and NMS), with real model/download imports and OpenCV video I/O blocked. All seven relevant CLI help paths also passed those guards. AST comparison across 77 Python files confirmed only module docstrings and argparse help changed; all six YAML configs retain identical values. The full video-processing suite was deliberately not run.

| Test files | Coverage and architecture relationship |
| --- | --- |
| `test_sam2_tracking.py` | Fake official predictor, backend/size config, stable IDs/output ordering, missing IDs, diagnostic recovery, correction state, CPU migration, explicit fallback, filtering/review, timeline, tracking-only UI, output-cache and movie comparison integration |
| `test_segmentation.py`, `test_mask_editor.py`, `test_config.py`, `test_ui.py`, `test_video_source.py`, `test_logging.py` | Shared initialization/device utilities, editing/config, UI routing, source geometry/seeking, persistence |
| `test_tracking.py`, `test_real_video.py` | Legacy optical-flow/timeline and older real-video driver, plus frame-cache behavior that current code shares |
| `test_sampling.py`, `test_sensor.py`, `test_change_detection.py`, `test_workflow.py`, `test_demo.py` | Explicit events, simulation, earlier RGB comparison, scripted workflow; retain as research regression tests |
| `test_meal_states.py`, `test_meal_video.py` | Endpoint lifecycle/matching/ambiguity/change/origin and saved-state visualization without intermediate model analysis |
| `test_benchmark_data.py`, `test_benchmark_preparation.py`, `test_benchmark_benchseg.py` | Dataset preparation, annotation geometry, deterministic fixtures, local BenchSeg adapter |
| `test_benchmark_metrics.py`, `test_benchmark_runner.py`, `test_benchmark_temporal.py` | Metric arithmetic, prediction-before-GT boundaries, optical-flow temporal behavior |
| `test_benchmark_cache.py`, `test_benchmark_cli.py`, `test_tracking_rendering.py` | Cache fingerprints/corruption, CLI failures, sparse replay verification and full-cache rendering |

The flat test layout broadly reflects the accumulated prototype stages. Twenty-one MealState test functions and thirteen SAM test functions reflect different scopes, not feature priority or quality rankings. Older tests should not make optical flow appear to be the preferred backend. Some desktop tests explicitly disable MealStates to preserve the older sampling contract. Consider grouping tests by subsystem only during an approved restructuring; preserve all cases and their semantics. Fake-predictor tests do not validate real-checkpoint segmentation quality.

# Keep but mark as legacy

| Item | Classification / real consumers | Why still useful and how to describe it |
| --- | --- | --- |
| `OpticalFlowFoodTracker` in `src/tracking.py` | LEGACY BUT USEFUL symbol; used by app, backend wrapper, temporal runner, old real-video runner and sparse replay | CPU baseline and explicit fallback; label it “optical-flow baseline” wherever scores/videos are shown |
| `tools/test_video.py` and `run_video_test` in `benchmarking/real_video.py` | LEGACY BUT USEFUL entry point/symbol; documented and tested | Keeps earlier lunch comparisons and reviewed/raw proposal checks reproducible; not the SAM validator |
| `SampleController` position-based behavior and `RGBChangeDetector` | Older behaviors inside EXPERIMENTAL sampling subsystem | Original explicit-sample experiment and shared base methods; preserve immutable historical association and simulation boundaries |
| `configs/example.yaml` | LEGACY BUT USEFUL | Original sampling example; not obsolete merely because it lacks explicit SAM selection |
| Existing raw/reviewed optical-flow output runs | GENERATED evidence of LEGACY BUT USEFUL workflow | Keep curated comparisons/provenance while archiving redundant exports only after review |

MealState analysis is a separate EXPERIMENTAL research branch, not an obsolete tracker. Its IDs are state-local; matching does not promise persistent video identities. Its video exporter holds snapshots fixed and should be described that way despite the filename `event_based_tracking.mp4`.

`src/interfaces.py` is **UNCLEAR** as an actively maintained contract: its seven protocols are documented in the initial handoff, but AST searches found no importing code/tests and no active type-checker configuration. Duck typing works without explicit inheritance/imports, so that alone is not deletion evidence. The protocol lacks SAM correction/metadata methods now used by callers. Decide whether it is maintained extension documentation or stale scaffolding before changing it; retain it for this audit.

# Consolidate

These are later candidates, not implemented changes. Distinguish similar responsibilities from equivalent algorithms before unifying anything.

| Area and locations | Assessment | Safe scope to consider later |
| --- | --- | --- |
| Image recognition in `segmentation.py`, `HeadlessInference`, app adapter, endpoint adapter | LEGITIMATE | One real model implementation with direct/cached/test adapters. No evidence of two independent Grounding DINO/SAM pipelines to delete |
| Per-label detector NMS vs `proposal_selection.filter_proposals` | LEGITIMATE | Box suppression and semantic mask review ranking serve different stages; preserve both |
| Official SAM vs optical flow vs MealState correspondence | LEGITIMATE | Different algorithms/research questions. Select and label explicitly; do not combine their metrics/confidence or call state matching a third continuous backend |
| `ConfiguredTracker` versus callers using `tracker.tracker.correct` | CLEANUP CANDIDATE | Add a coherent correction capability boundary in a later refactor; current callers reach through wrapper internals |
| `FileVideoSource`, dataset frame adapters, `CPUVideoFrames` | LEGITIMATE | Dataset adapters reuse the source; SAM's second reader/2-frame RGB normalization adapter preserves bounded memory and upstream input expectations. Avoid “deduplicating” it into eager video loading |
| `TrackingTimeline` NPZ, `PredictionCache` NPZ, `DiskTrackingFrames`, MealState/PNG/index exports | CLEANUP CANDIDATE | Share low-level mask/metadata codec validation while preserving random access, fingerprints, schema compatibility and readable review artifacts. Timeline currently omits explicit `tracking_status` while other formats preserve it |
| `load_proposals`, `load_initial_masks`, renderer checkpoint PNG loading, `MealState.from_dict` | CLEANUP CANDIDATE | Share mask-read/shape/error helpers. Keep trusted reviewed initialization, pending review, and state-local records as distinct policies |
| `stable_initial_ids` vs ID normalization in `load_initial_masks` | CLEANUP CANDIDATE | One accepted-registry normalization routine with explicit validation policy. Current paths differ on overlap validation; don't silently change which masks are accepted |
| SAM object-ID mapping vs MealState correspondence IDs vs proposal IDs | LEGITIMATE | Mapping predictor integers to accepted strings differs from proposal numbering and state-local correspondence; document namespaces rather than erase them |
| `ResearchUI.render`, benchmark overlays/tracking annotation, MealState image/video painters | LEGITIMATE layouts, CLEANUP CANDIDATE primitives | Share colors/text/alpha blending and geometry helpers if behavior can be preserved; keep desktop panels, GT comparisons and held-state semantics separate |
| `render_tracking_video`, `render_meal_state_video`, `compare_videos`, synthetic/demo writers | CLEANUP CANDIDATE writer infrastructure; LEGITIMATE content logic | Share opened-writer checks, even dimensions, temporary publication, release and decoded frame/FPS validation where applicable. Preserve source timing and distinct provenance |
| `TrialLogger._json`, benchmark `write_json`, meal image/JSON exports | CLEANUP CANDIDATE low-level I/O; LEGITIMATE report schemas | Centralize atomic writes/image error checking. Keep immutable trial events separate from repeatable benchmark summaries; don't force one report schema |
| App config deep merge vs benchmark config section merge/path rules | LEGITIMATE separate schemas; CLEANUP CANDIDATE shared path/error utilities | Do not use one validator for unrelated modes or duplicate model defaults into benchmark YAML |
| Defaults in `src/config.py` vs full `configs/example.yaml`; dependency pins in TOML and requirements | CLEANUP CANDIDATE | Clarify source of truth and compare mirrored definitions; keep small reproducible examples and consistent install paths |
| SAM diagnostics, sticky flow uncertainty, MealState ambiguity/origin support | LEGITIMATE policies; CLEANUP CANDIDATE vocabulary/serialization | Document meanings and preserve status/reason through caches. They are not calibrated or interchangeable probabilities |
| `benchmarking.metrics` vs `meal_matching.pair_evidence` and `meal_analysis` ratios | LEGITIMATE | GT semantic metrics differ from heuristic matching/change evidence. Keep benchmark metric policy in one evaluator; no competing GT evaluator was found |
| General app `--segment-only` vs `scripts.check_models` | LEGITIMATE standalone tools | Similar smoke purpose with different output/setup paths. Consider documentation consolidation, not automatic script deletion |

The initial structural improvement should be modest: establish ownership for shared I/O, mask records, caches and rendering now imported from `benchmarking`. Do not redesign the predictor, replace the desktop interface, or merge independent research workflows as cleanup.

# Archive

The following are historical evidence worth preserving. Prominent historical headers now mark them in place, with links to current guides. No archive/move was performed; a future `docs/history/` directory is optional.

| Item | Classification | Why archive rather than present as current architecture |
| --- | --- | --- |
| `AGENT_HANDOFF.md` | LEGACY BUT USEFUL with historical header | Formerly misleading as live instructions: the initial 22-test handoff says SAM video tracking is not used. That is superseded. Its original setup/decisions remain useful history |
| `VALIDATION.md` | LEGACY BUT USEFUL | Records early staged validation, original sampling/flow assumptions and test counts; not the current system contract |
| `docs/archive/BENCHMARK_VALIDATION.md` | LEGACY BUT USEFUL | Earlier ten-case oracle-label static/synthetic results and 39-test stage; not SAM performance |
| `docs/archive/TRACKING_VIDEO_VALIDATION.md` | LEGACY BUT USEFUL | Benchmark-video exporter validation and 44-test stage; still useful evidence for that exporter, not a current complete test inventory |
| Selected `results/.../REPORT.md`, summaries and validation JSON | GENERATED | Run-specific provenance belongs to its run, not architecture instructions. Preserve important review decisions and curate durable evidence before discarding redundant runs |

Do not archive `docs/SAM2_TRACKING.md` as obsolete: it is the current specialized implementation/validation guide. Keep `docs/MEAL_STATES.md` and `docs/BENCHSEG.md` as scoped guides. `docs/archive/demo-change.png` remains referenced by the historical handoff; retain it as an explicitly synthetic historical asset. A historical document may accurately describe its own run even when it is misleading as current onboarding.

# Candidate for deletion

**No production Python module, config, test, or dependency has enough evidence for deletion.** No candidate below was deleted. The only strong candidates are operating-system/rebuildable caches and ad hoc validation leftovers already outside the source tree. Large downloaded models, expensive tracking caches, explicit decisions and curated reports are excluded.

Reference checks used static imports and searches across source, tests, configs, README and documentation. Shell history or external notebooks were not available, so “no references found” has that boundary. Self-references in these new audit documents do not constitute a runtime consumer.

| Path | Reason / references or imports found | Risk of removal | Verification before any later deletion |
| --- | --- | --- | --- |
| `.pytest_cache/` | Generated pytest run state; no source imports/explicit consumers found | Low; loses last-failed/test selection history | Ensure no active test run and accept loss of local pytest history |
| `**/__pycache__/`, `*.pyc` | Interpreter bytecode, already ignored | Low; regenerated on import | Verify these are only bytecode caches, no custom outputs stored there, and no active process depends on unusual cache-only modules |
| `results/real_videos/lunch_IMG_2807/.DS_Store` | Finder metadata; no project references found | Negligible application risk; Finder preferences lost | Confirm exact basename and location; do not broadly delete adjacent run artifacts |
| `.cache/check_tracking_assets.swift` | Ad hoc AVFoundation check with hardcoded five-second duration; no source/test/doc invocation found | Low to runtime; loses a native-playback reproduction helper | Preserve useful validation recipe in docs/a maintained test helper first, or explicitly decide only the recorded result is needed |
| `.cache/check_real_video_assets.swift` | Ad hoc AVFoundation check with hardcoded 863/30-second duration; no source/test/doc invocation found | Same as above | Check whether the native macOS playback check should become supported tooling before discarding its implementation |
| `.cache/tracking_render_baseline.json` | Temporary metric snapshot outside normal run structure; no source/test/doc consumers found | May lose the comparison baseline behind a historical unchanged-metrics assertion | Inspect its provenance against `docs/archive/TRACKING_VIDEO_VALIDATION.md` and durable validation JSON; retain evidence if unique |
| `.cache/tracking_video_preview.png` | Ad hoc preview; no source/test/doc consumers found | Low to runtime; could be unique visual evidence | Confirm equivalent saved output/contact sheet and no manuscript or external notebook reference |

The last four helper/baseline/preview rows require a research-evidence decision even though runtime removal is low risk. If preserving the evidence is useful, archive them rather than delete. Do not delete `.cache/vendor/` based on its name: it may be part of the locally installed official package's build/setup provenance. Likewise `.venv/` is reproducible environment data but actively useful, not an immediate cleanup recommendation.

# Generated artifacts

| Location | Contents / role | Retention and source-control treatment |
| --- | --- | --- |
| `.cache/huggingface/` | Grounding DINO weights, Transformers SAM image weights, official SAM original `.pt`, processors/configs | Ignore; costly/offline-critical. Image and video copies serve different APIs, not automatically redundant |
| `.cache/datasets/` | Hugging Face dataset download/cache | Ignore; preserve for offline reproducibility until explicitly approved to clear |
| `.cache/benchmark_predictions/` | Fingerprinted segmentation and sparse temporal NPZ predictions | Ignore; preserve useful inputs for no-inference reruns |
| `.cache/pip/`, `swift-modules/`, `vendor/` | Build/package/native-validation cache and local setup material | Ignore; inspect dependencies and provenance before clearing |
| `data/benchmarks/` | Prepared FoodSeg103 cases/manifests/GT/configs, synthetic videos, local BenchSeg data | Ignore generated/downloaded/private data; retain deterministic manifests for useful runs |
| `data/real_videos/` | Derived working lunch video and source provenance | Ignore; do not overwrite original recording or discard the only working copy |
| `data/demo/` | Synthetic MP4 and image sequence | Ignore generated fixtures; regenerate from demo source when needed |
| `outputs/` | Interactive `trial_###`: JSON/CSV/JSONL, reviewed masks, frames, MealStates, packed timeline cache, preview/movie | Ignore except `.gitkeep`; reviewed decisions are research data, not disposable cache |
| `results/foodseg103/`, `_smoke/` | Metric JSON/CSV, comparisons, predicted masks, synthetic tracking movies/full-frame archives | Ignore; curated comparisons/summaries may deserve a separate versioned evidence bundle later |
| `results/real_videos/` | Raw/reviewed flow and SAM runs, per-frame NPZ stores, movie/comparison exports, diagnostics/reports | Ignore; preserve reviewed initialization, processing provenance and expensive frame masks |
| `results/meal_states/` | Endpoint states, event exports/change masks, simulated results, held-state movie | Ignore; preserve event definitions, state snapshots and their provenance together |
| `.venv/`, `.pytest_cache/`, `__pycache__/`, `*.egg-info/` | Environment/test/build metadata | Ignore; not application source |
| `data/README.md`, `docs/archive/demo-change.png`, `outputs/.gitkeep` | Manually maintained input guide, intentionally referenced demo illustration, directory placeholder | Source assets; do not classify them as disposable just because of nearby generated material |

`.gitignore` already covers the major generated directories above, including all `results/`, all `.cache/`, generated benchmark/real/demo data, environments/bytecode, and `outputs/*` with the placeholder exception. Source docs link into ignored local results; those links will not resolve in a clean checkout without a separately supplied evidence bundle. Do not present those artifacts as guaranteed installed examples.

The follow-up adds `.DS_Store`, MP4/MOV patterns (including uppercase extensions), and checkpoint patterns (`*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`). This covers the manual `data/test_meal.mp4` path and stray videos/weights outside the normal generated directories. No data was removed or untracked. Inspection found no tracked videos/checkpoints or files over 5 MB; the intentionally tracked `docs/archive/demo-change.png` is a documentation asset.

Keep the existing broad convention: `data/` inputs, `.cache/` caches/weights, `outputs/` interactive trials, `results/` evaluation/export runs. Introducing both `models/` and another `cache/` now would duplicate the established Hugging Face cache layout without benefit. Directory cleanliness should come from clear ownership/retention and manifests, not moving expensive files for appearance.

# Documentation cleanup

| Document | Current assessment | Recommended role |
| --- | --- | --- |
| `docs/PROJECT_OVERVIEW.md` | New code-traced architecture, current defaults versus preferred direction | Single authoritative architecture overview; update when call paths/defaults change |
| `README.md` | Concise SAM-first landing page, setup, output locations and scoped guide links | Keep as navigation; deep implementation and benchmark detail live in the linked guides |
| `docs/BENCHMARKS.md` | Operating details preserved from the previous README; temporal/real-video tooling explicitly uses legacy optical flow | Supporting benchmark/validation guide, not current SAM evaluation |
| `docs/SAM2_TRACKING.md` | Most current specialized SAM handoff: official model, memory/device adapter, review, correction, recorded output/limits | Retain detailed implementation/setup and scoped validation; link from overview |
| `docs/MEAL_STATES.md` | Describes implemented explicit endpoint workflow and cached visualization | Retain secondary research guide; “default” describes general app defaults, not preferred SAM direction |
| `docs/BENCHSEG.md` | Local adapter format and access/licensing investigation | Retain benchmark-specific guide; distinguish fixture support from actual dataset evaluation |
| `AGENT_HANDOFF.md` | Superseded architecture clearly marked historical, with current guide links | Historical initial handoff, never primary onboarding |
| `VALIDATION.md`, `docs/archive/BENCHMARK_VALIDATION.md`, `docs/archive/TRACKING_VIDEO_VALIDATION.md` | Useful staged evidence with old test counts/workflow scope | Dated historical reports; preserve original run conditions and backend |
| `data/README.md` | Useful source/input/demo instructions | Keep and link; reconcile the unignored manual video location during a separate approved change |
| `docs/archive/CLEANUP_PLAN.md` | Audit recommendations and evidence, not an executed restructure | Maintenance plan, subordinate to overview for runtime truth |

Specific performance/documentation traps:

- The previous README’s “92 tests pass” was a recorded SAM-stage result; 22/39/44-test reports refer to earlier stages. README no longer claims a current full-suite pass, and the SAM guide labels its 92-test result as historical. Avoid undated pass claims without a new run.
- The historical ten-case static FoodSeg103 report has approximately 0.596 mean IoU. The currently inspected `results/foodseg103/summary.json` contains a later two-case summary (approximately 0.551). Reusing the same result root can overwrite the aggregate; do not compare these as one unchanged run.
- The temporal summary has ten trajectories from two source images and five transforms, approximately 0.496 mean IoU. That is not ten independent real meal videos and not a SAM evaluation.
- The lunch SAM report's 30 FPS describes the source/movie. Recorded processing is approximately 0.1777 FPS after MPS memory failure and CPU continuation. No real-time claim is supported.
- `sam2_automatic` reused identical reviewed initialization/tracking; it does not independently validate fully automatic recognition. The raw auto-review JSON can remain pending while a separate accepted-existing-decisions file documents reuse.
- Diagnostics can miss partial tracking loss. Preserve the reported small-broccoli-piece failure alongside positive main-component observations, and distinguish manual visual review from raw automatic counts.
- An event-based movie is a saved-state overlay, not motion tracking. The first saved lunch state is frame 300; later BEFORE refreshes need not be displayed as new confirmed AFTER states.
- Native QuickTime/AVFoundation checks are historical platform validation, not a guarantee independently rechecked by this audit. Current writers use OpenCV `mp4v`, source FPS, even dimensions and post-write decode validation.

For future run documentation, record backend, initialization/review source, model/package/checkpoint version, source geometry/FPS, processed/scored frames, cache/reuse status, device/fallback, and accuracy availability. Keep reports attached to their run instead of letting an old summary become the architecture specification.

# Proposed final repository structure

This is an organizational proposal only. Keep current import paths/commands until an approved, tested follow-up. It separates existing responsibilities rather than adding new services or changing algorithms. Names are illustrative; retaining `src` avoids an unrelated package rename.

```text
README.md                       # short setup/navigation/current command
pyproject.toml, requirements*.txt, .gitignore
src/
  app.py, config.py, models.py   # shared app and records
  video_source.py, ui.py, mask_editor.py, data_logger.py
  segmentation.py, proposal_selection.py, tracking_review.py
  tracking/                     # current flat tracking modules grouped later
    backends.py, sam2.py, timeline.py, continuous.py, optical_flow.py
  shared/                       # only helpers already shared today
    mask_io.py, prediction_cache.py, frame_store.py, file_io.py
  visualization/                # existing tracking/meal/movie primitives
  sampling.py, sensor_simulation.py, change_detection.py, demo.py
  meal_*.py                     # retain endpoint research as a clearly scoped group
  benchmarking/                 # datasets, preparation, transforms, metrics, runners
tools/                          # preserve documented CLI wrappers
scripts/                        # documented checkout smoke/fixture utilities
configs/
  examples/                     # general/demo examples
  experiments/lunch/            # tracking, endpoint and explicit-event configs
  benchmark.yaml
tests/                          # optional grouping by tracking/meal/benchmark/shared
docs/
  PROJECT_OVERVIEW.md, CLEANUP_PLAN.md
  SAM2_TRACKING.md, MEAL_STATES.md, BENCHMARKS.md, BENCHSEG.md
  history/                      # original handoff and staged validation records
  demo-change.png
data/README.md                  # maintained source guide
data/{benchmarks,real_videos,demo}/   # ignored inputs/derived fixtures
.cache/{huggingface,datasets,benchmark_predictions,...}/
outputs/                        # ignored interactive trial records
results/                        # ignored run-specific validation/evaluation exports
```

Before any such move, preserve artifact schemas and old readers, maintain all CLI wrappers, update packaging/docs/config-relative paths, and run the appropriate existing regression suite in a separately authorized implementation task. Shared-helper extraction is optional; backend/default clarity and tracking reliability take precedence over rearranging files.

## Minimum onboarding set

**If a new developer opened this repository today, what is the minimum set of files and concepts they need to understand in order to work on the current food-tracking prototype?**

Read [PROJECT_OVERVIEW.md](../PROJECT_OVERVIEW.md), then [SAM2_TRACKING.md](../SAM2_TRACKING.md). Follow these existing files in order:

1. [tools/track_food.py](../../tools/track_food.py), [configs/lunch_sam2.yaml](../../configs/lunch_sam2.yaml), and [src/config.py](../../src/config.py): CLI branches, current worked config, and the mismatch between preferred SAM CLI defaults and general app defaults.
2. [src/models.py](../../src/models.py), [src/video_source.py](../../src/video_source.py), [src/segmentation.py](../../src/segmentation.py), and [src/proposal_selection.py](../../src/proposal_selection.py): native-frame geometry, known labels, first-frame proposals, masks, and reviewed semantic identities. Consult [src/tracking_review.py](../../src/tracking_review.py) for explicit file acceptance and identical-run reuse.
3. [src/sam2_tracking.py](../../src/sam2_tracking.py) and [src/tracking_backends.py](../../src/tracking_backends.py): official predictor state, ID mapping, mask propagation, diagnostic limits, and CPU/fallback behavior. Read [requirements-sam2.txt](../../requirements-sam2.txt) and the ML dependency definitions before changing this integration.
4. [src/continuous_tracking.py](../../src/continuous_tracking.py) for headless execution; [src/app.py](../../src/app.py), [src/sam2_timeline.py](../../src/sam2_timeline.py), and [src/mask_editor.py](../../src/mask_editor.py) when working on review/correction. Note the shared timeline base in [src/tracking.py](../../src/tracking.py).
5. [src/benchmarking/inference.py](../../src/benchmarking/inference.py), `DiskTrackingFrames` in [src/benchmarking/real_video.py](../../src/benchmarking/real_video.py), and [src/benchmarking/tracking_rendering.py](../../src/benchmarking/tracking_rendering.py): caches, saved per-frame masks, and movie export are current runtime dependencies despite their folder names. Consult [src/data_logger.py](../../src/data_logger.py) for interactive artifacts.
6. [tests/test_sam2_tracking.py](../../tests/test_sam2_tracking.py): the core model-free behavioral contracts, plus existing rendering/source/config tests as the changed area requires.

The essential concepts are **known-label initialization versus video propagation; explicit review versus automatic filtering; stable IDs versus correct mask coverage; source FPS versus processing speed; cached output masks versus live SAM memory; and SAM continuous tracking versus optical-flow benchmarks or held MealState snapshots**. A developer can begin tracking work with this set; they do not need to master sensor simulation, sample-origin analysis, or dataset preparation first. Those subsystems remain intentional, separately scoped research functionality.
