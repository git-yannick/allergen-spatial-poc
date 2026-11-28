> **Historical research record.** Measurements and implementation statements below describe that recorded stage, not current installation instructions. Use [Getting started](../GETTING_STARTED.md) and [Project overview](../PROJECT_OVERVIEW.md) for the live CUTIE study. Referenced local results are not included in Git.

# Tracking video export validation — 2026-11-12

> **HISTORICAL — optical-flow benchmark-video exporter validation.** These commands, counts, and playback checks record the implementation stage shown below; they do not describe current SAM 2 tracking quality or a newly run test suite. Current instructions: [BENCHMARKS.md](../BENCHMARKS.md). Preferred tracker: [SAM2_TRACKING.md](../SAM2_TRACKING.md).

Implemented visualization-only exports in `src/benchmarking/tracking_rendering.py`, the new `tools/render_tracking.py` CLI, and the `--render-videos` option in the existing benchmark CLI. README instructions and rendering tests were added. No tracking, segmentation/inference, temporal scoring, or metric implementation was modified.

Executed from the project directory using its existing virtual environment:

```bash
python -m tools.run_benchmark --temporal --limit 2 --render-videos
python -m tools.render_tracking --case case_001
python -m tools.render_tracking --case case_002
python -m pytest -q
```

The benchmark/export command completed successfully for two cases across all five prepared variants. All predictions were reused from the existing benchmark caches. Older caches contained 11 scored-frame snapshots per trajectory; the original tracker replayed the intervening frames, and masks, component IDs, semantic labels, confidence, and uncertainty matched every available checkpoint. Full 50-frame mask sequences were then persisted. Subsequent standalone exports reused those complete archives without running model inference or replaying tracking.

Generated files:

```text
results/foodseg103/case_001/temporal/static_tracking.mp4
results/foodseg103/case_001/temporal/pan_tracking.mp4
results/foodseg103/case_001/temporal/zoom_tracking.mp4
results/foodseg103/case_001/temporal/rotation_tracking.mp4
results/foodseg103/case_001/temporal/occlusion_tracking.mp4
results/foodseg103/case_002/temporal/static_tracking.mp4
results/foodseg103/case_002/temporal/pan_tracking.mp4
results/foodseg103/case_002/temporal/zoom_tracking.mp4
results/foodseg103/case_002/temporal/rotation_tracking.mp4
results/foodseg103/case_002/temporal/occlusion_tracking.mp4
```

All ten outputs have 50 readable frames, 10 FPS, and a five-second duration. FFprobe identified MPEG-4 Part 2 with the `mp4v` tag, `yuv420p` pixel format, and even dimensions. The exporter itself decodes every frame before publishing each MP4. macOS AVFoundation reported all ten files as playable, each with a five-second duration. A representative video was also opened and played in QuickTime Player: playback advanced from 0.5 seconds to approximately 1.197 seconds before it was stopped and closed. These native checks supplement the OpenCV/FFprobe checks; no FFmpeg or Swift dependency was added to the application.

The movie includes RGB frames, transparent masks, semantic labels/component IDs, consistent ID-based colors, zero-based frame/time/transformation annotations, and explicit UNCERTAIN/LOST states. Existing IoU is shown only on scored frames. Labels avoid overlap where possible, and source imagery is not cropped to make room for header/status text. LOST markers use the last known location, not an inferred new location.

SHA-256 comparisons confirmed that these files stayed byte-for-byte unchanged:

- `src/tracking.py`
- `src/benchmarking/temporal.py`
- `src/benchmarking/metrics.py`
- `src/benchmarking/inference.py`

Every saved per-frame temporal metric, per-class metric, event list, and trajectory aggregate exactly matched a baseline captured before this extension. The temporal mean IoU remained 0.495523596190675. The command's static summary covers the two selected cases, as it did before this extension; selecting two cases naturally differs from the earlier ten-case static aggregate.

The full suite passed **44 tests**. Five new tests cover readable MP4 output/status frames, intermediate-frame replay/checkpoint verification, standalone rendering with models/GT/tracker replay forbidden when complete masks are available, missing predictions/changed-source errors, and invalidation of persisted masks when a forced run replaces predictions under the same cache key. Standalone rendering leaves benchmark metric files unchanged. Per-video `tracking_render.json` records paths, codec/frame properties, colors, replay/cache provenance, and the full-frame archive location. `results/foodseg103/tracking_video_validation.json` records the codec/frame and unchanged-source/metric checks.

These files visualize existing benchmark predictions, including incorrect/uncertain masks. They do not improve tracking, introduce new scoring, or establish ground-truth instance-ID accuracy. No ground-truth masks are read by the renderer.
