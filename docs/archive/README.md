# Historical research archive

These documents preserve measurements, validation evidence and design decisions from earlier project stages. They are not installation instructions or a statement of the current application default. Measured values have not been replaced with new results. Referenced private recordings, cached predictions and generated reports are deliberately absent from Git.

For the current CUTIE live study, read [Getting started](../GETTING_STARTED.md), [Researcher workflow](../RESEARCHER_WORKFLOW.md) and [Project overview](../PROJECT_OVERVIEW.md).

| Record | Scope |
| --- | --- |
| [Initial handoff](AGENT_HANDOFF.md), [initial validation](VALIDATION.md) | Earlier desktop/optical-flow prototype |
| [Architecture cleanup audit](CLEANUP_PLAN.md) | Earlier audit and proposed work; superseded as an onboarding guide |
| [Benchmark validation](BENCHMARK_VALIDATION.md), [tracking-video validation](TRACKING_VIDEO_VALIDATION.md) | Earlier dataset/export validation stages |
| [Lightweight model comparison](LIGHTWEIGHT_TRACKING_COMPARISON.md) | MobileSAM/MLX and early model alternatives |
| [Apple video backend comparison](APPLE_VIDEO_TRACKING_COMPARISON.md) | SAM2, EdgeTAM MPS/CoreML and EfficientTAM ONNX |
| [CUTIE comparison](CUTIE_TRACKING_COMPARISON.md) | Initial CUTIE-Small versus SAM2 measurements |
| [CUTIE profiling baseline](CUTIE_PROFILING_BASELINE.md) | Stage-level bottleneck measurements |
| [Resolution sweep](CUTIE_RESOLUTION_SWEEP.md) | Fixed-resolution experiments |
| [ROI benchmark](CUTIE_ROI_BENCHMARK.md), [ROI/resolution comparison](CUTIE_ROI_RESOLUTION_COMPARISON.md) | Evidence behind the accepted fixed-ROI / internal-size candidate |
| [Cross-video validation](CUTIE_CROSS_VIDEO_VALIDATION.md) | Additional real meal recordings and researcher-reviewed initialization |
| [External camera validation](EXTERNAL_CAMERA_VALIDATION.md) | Recorded hardware checks on the study camera |
| [Initial sample-association plan](SAMPLE_ASSOCIATION_IMPROVEMENT_PLAN.md) | Plan superseded by the implemented [association update](../SAMPLE_ASSOCIATION_VALIDATION.md) |

The retained synthetic `demo-change.png` illustrates the original prototype only. Experimental code remains under `benchmarks/` and specialized modules; some shared helpers are also used by the current live application. Optional historical environment files live under `benchmarks/requirements/`. They do not replace `requirements-live.txt`.
