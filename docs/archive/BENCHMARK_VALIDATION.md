> **Historical research record.** Measurements and implementation statements below describe that recorded stage, not current installation instructions. Use [Getting started](../GETTING_STARTED.md) and [Project overview](../PROJECT_OVERVIEW.md) for the live CUTIE study. Referenced local results are not included in Git.

# Automated benchmark implementation and validation

> **HISTORICAL — benchmark implementation-stage validation.** The counts and measurements below describe the recorded FoodSeg103/image-segmentation and legacy optical-flow runs, not SAM 2 video accuracy or the latest test suite. Current instructions: [BENCHMARKS.md](../BENCHMARKS.md). Architecture: [PROJECT_OVERVIEW.md](../PROJECT_OVERVIEW.md).

This extension preserves the original interactive prototype and wraps its existing pretrained segmentation and OpenCV tracking implementations. No new learned model or custom training was introduced.

## Actual data and model path

FoodSeg103 came from `EduardoPacheco/FoodSeg103` through the Hugging Face `datasets` and Hub APIs, at dataset revision `34e1208e14bc3595d544fc8c3f3c6673253fd9ef`. Only the validation split was materialized. Seed 42 selected ten cases with at least two annotated foreground classes. Candidate prompts came from the indexed annotations and the distribution's class map; GT pixels were not passed to inference or used to initialize/correct tracking.

The existing Grounding DINO Tiny + SAM 2.1 Tiny backend ran on MPS using the project's pinned checkpoints, PyTorch 2.9.0, torchvision 0.24.0, and Transformers 4.57.1. The final dataset stack is `datasets==4.0.0`, `pyarrow==21.0.0`. Partial remote streaming completed its work but hung during native Arrow thread-pool shutdown on this Mac; materializing the validation split through the maintained API fixed the exit path. Training shards were not downloaded. A split-only loader intentionally bypasses the card's expectation that a train split must also be generated; our own class, geometry, mask, and artifact checks remain enabled.

## Executed checks

```bash
python -m tools.prepare_test_data --dataset foodseg103 --num-cases 10 --synthetic-videos
HF_HUB_OFFLINE=1 python -m tools.run_benchmark --dataset foodseg103 --limit 10 --device auto --headless
HF_HUB_OFFLINE=1 python -m tools.run_benchmark --limit 2 --temporal --variants static pan zoom rotation occlusion --headless
HF_HUB_OFFLINE=1 python -m tools.run_benchmark --dataset foodseg103 --limit 10 --device auto --headless
HF_HUB_OFFLINE=1 python -m tools.run_benchmark --smoke --force --headless
python -m src.app --demo --headless --config configs/demo.yaml
python -m src.app --demo --config configs/demo.yaml --gui-smoke-frames 10
python -m pytest -q
```

The second ten-case run reused all ten prediction caches, reported identical metrics, and did not reload model weights. Data preparation also reused all ten checksum-verified prepared cases without network access. The final ten-case run restores the normal summary after the separate two-case temporal check; each invocation's static summary describes the cases evaluated in that invocation.

The fresh two-case smoke test bypassed prediction caches, loaded both actual model checkpoints, ran inference, wrote masks/comparisons/metrics, and exited 0. Interactive application headless sampling and native-window open/close checks both exited 0. Editable installation and `pip check` succeeded.

## Static results

The normal output is `results/foodseg103/summary.json` and `summary.csv`. All ten cases completed successfully; model-quality failures and missed classes are retained rather than treated as execution failures.

| Case | Dataset example ID | GT classes | Mean IoU | Mean Dice |
|---|---:|---:|---:|---:|
| case_001 | 877 | 2 | 0.612888 | 0.694302 |
| case_002 | 1603 | 2 | 0.488291 | 0.656163 |
| case_003 | 1806 | 3 | 0.782553 | 0.850051 |
| case_004 | 1482 | 3 | 0.791036 | 0.882344 |
| case_005 | 1826 | 4 | 0.854478 | 0.918156 |
| case_006 | 1483 | 7 | 0.231526 | 0.264783 |
| case_007 | 1337 | 5 | 0.691104 | 0.738617 |
| case_008 | 45 | 6 | 0.472090 | 0.587458 |
| case_009 | 1695 | 3 | 0.133714 | 0.190864 |
| case_010 | 900 | 3 | 0.899259 | 0.944536 |

Mean case IoU: **0.595694**. Mean case Dice: **0.672727**. Correctly labeled overlap occurred for **30/38** GT class occurrences. Missed labels were carrot, cheese butter, chicken duck, fish, ice cream, lettuce, potato, and tomato, once each. Unexpected class names were absent; this is unsurprising because the candidate lists were restricted to GT-present classes, and is not evidence of unrestricted recognition accuracy.

These are subset measurements using oracle candidate labels and explicit preparation/metric policies, not a standard full FoodSeg103 leaderboard result. The model is not guaranteed to identify all foods, and low per-class spatial precision can occur even when a prompted label has a nonempty prediction.

## Temporal and smoke results

Two cases across five variants produced ten evaluated trajectories and 110 scored frames. Every trajectory processed 50 frames sequentially; 11 frames per trajectory were evaluated at stride 5 plus the final frame. Average temporal IoU was **0.495524**, and mean Dice was **0.625094**. Per-frame scores, uncertainty/appearance/missing-class/drift diagnostics, and representative failure comparisons were saved under `results/foodseg103/case_###/temporal/`. These scores include frame-zero segmentation error and do not isolate tracker error from initialization quality. Internal IDs are algorithm diagnostics; instance-ID accuracy is unavailable/null.

| Case | Static repeat | Pan | Zoom | Rotation | Occlusion |
|---|---:|---:|---:|---:|---:|
| case_001 | 0.607728 | 0.573687 | 0.586336 | 0.599421 | 0.609730 |
| case_002 | 0.397629 | 0.386334 | 0.400619 | 0.397858 | 0.395894 |

The fresh 384-pixel smoke cases had mean IoU **0.546357** and mean Dice **0.671128**, with 0 execution failures. Their output is separate at `results/_smoke/foodseg103/`. The earlier development smoke used a different buffered-stream selection and is superseded by this final materialized-validation preparation.

Synthetic transformations are known image geometry and a neutral artificial occluder. They do not validate actual sampling, food removal/cutting, real hands/tools, or molecular sensing. Occluded pixels are excluded from visible-mask metrics.

## Tests and unsupported claims

The final automated suite contains **39 passing tests**, including the original 22 tests. The 17 benchmark tests cover label/class-mask extraction, maintained validation-only loader calls, MP4 generation/padding, explicit mask alignment, exact IoU/Dice values, same-class unions, strict semantic matching, failed-case aggregation, cache-key sensitivity/round trips/corruption, prediction-before-GT ordering, deterministic transforms, the existing tracker/cache, full temporal evaluation, the local BenchSeg format, and actionable CLI configuration errors. Large models are not loaded by these tests.

BenchSeg's official download redirected to Microsoft authentication. Its publicly inspectable evaluator establishes nonzero-pixel binary foreground masks and frame naming, but does not establish ingredient semantics or persistent instance identities. Accessible documentation did not establish dataset licensing terms. The implemented local adapter was tested with format fixtures only. Actual BenchSeg videos were not downloaded or evaluated. See [BENCHSEG.md](../BENCHSEG.md) for placement/access details. Windows/Linux desktop behavior and CUDA inference were not validated here.

## Files

Added: `tools/prepare_test_data.py`, `tools/run_benchmark.py`, their package initializer, `src/benchmarking/` modules, `configs/benchmark.yaml`, `requirements-benchmark.txt`, eight benchmark test modules, `docs/BENCHSEG.md`, and this report.

Modified: `README.md`, `VALIDATION.md`, `pyproject.toml`, `.gitignore`, and `src/video_source.py` (an ordered-image-list constructor for the real-video adapter). Existing application configs and segmentation/tracking algorithms were preserved. Generated dataset caches, prepared cases, and benchmark results are ignored by Git; there is no Git repository/commit in this project directory.
