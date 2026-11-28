# BenchSeg local adapter: verified scope

This optional dataset adapter is not required for the live camera study. Start with [Getting started](GETTING_STARTED.md) for that application.

The [authors' BenchSeg project](https://amughrabi.github.io/benchseg/) and [public repository](https://github.com/GCVCG/BenchSeg) were inspected during this implementation. The project links its dataset from a University of Barcelona SharePoint folder. That link redirected to Microsoft authentication in this environment, so unattended download was not available. FoodMem's project also links a SharePoint-hosted dataset; it did not provide a simpler verified automatic path. FoodSeg103 preparation remains fully independent of this restriction.

The accessible BenchSeg release pages/repository did not establish dataset licensing terms. Code availability does not establish redistribution permission for images or annotations. Obtain the download and applicable terms through the authors' distribution. No credentials, license acceptance, or dataset access are automated here.

The annotation support is based on actual public code, not an assumed DAVIS/COCO layout:

- The authors' [filename convention](https://github.com/GCVCG/BenchSeg/blob/dev/readme.md) is `<video_id>_<frame_number>.png` or `.jpg`, with frame numbers zero-padded. Video IDs may contain underscores; the adapter splits at the final numeric suffix.
- Their [evaluation implementation](https://github.com/GCVCG/BenchSeg/blob/dev/src/eval_map.py) pairs frame/mask stems and converts nonzero mask pixels to binary food foreground.
- That evaluator does **not** establish semantic ingredient names or persistent instance identities. Accordingly, this adapter uses candidate label `food`, evaluates foreground unions, and reports `evaluation_type: binary_food_foreground`. Instance ID accuracy and ID switches are unavailable/null. The original tracker's own ID/label-change events remain internal diagnostics only.

After obtaining the dataset, place or arrange the relevant files as:

```text
data/benchmarks/benchseg_raw/
  images/
    dish_a_001.jpg
    dish_a_002.jpg
    dish_b_001.png
  ground_truth/
    dish_a_001.png
    dish_a_002.png
    dish_b_001.png
```

These are the actual flat `images` and `ground_truth` conventions consumed by the authors' scripts. If the authenticated archive wraps these folders differently, point `dataset.benchseg_root` at the appropriate root or arrange the two folders there. The full archive could not be inspected, so its outer directory structure is not asserted.

Then run:

```bash
python -m tools.prepare_test_data --dataset benchseg
python -m tools.run_benchmark --dataset benchseg --device auto
```

Preparation indexes frames, groups and numerically sorts sequences, and records missing annotations. It does not copy/download the archive or initialize predictions from annotations. Tracking starts from the existing pretrained segmentation of frame zero. Masks are opened only after prediction/tracking. Missing annotated frames are explicitly logged as evaluation errors, not treated as empty ground truth. Aspect-preserving resolution changes use logged nearest-neighbor scaling; incompatible geometry is rejected.

Results are in `results/benchseg/`, including `summary.json`, `summary.csv`, `temporal_summary.json`, and per-sequence temporal metrics/failure comparisons. `benchmark.max_frames` limits processed frames (default 100); every frame is tracked sequentially, while `frame_stride` controls which frames are evaluated. Frame timestamps use a nominal 25 FPS because original capture timing was not verified; they must not be interpreted as true acquisition times or a speed benchmark.

The adapter was tested against small local fixtures following this verified format. Actual BenchSeg videos were **not downloaded or evaluated**. To support a future release with explicit class maps or instance IDs, inspect its real schema and implement that mapping separately; do not reinterpret arbitrary nonzero intensities as ingredient or instance labels.
