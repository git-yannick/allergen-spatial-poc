# Getting started

Follow this page on a new machine, then keep [Researcher workflow](RESEARCHER_WORKFLOW.md) open during a study. The normal path is the browser study application with a live camera and CUTIE-Small.

## Prerequisites

- Apple Silicon macOS, running a native arm64 terminal/Python. The current live adapter requires MPS; Intel Macs, Windows, Linux and CPU-only tracking are not validated live targets.
- Python **3.12**, available as `python3.12`, and Git. With Homebrew already installed: `brew install python@3.12 git`. Alternatively install an arm64 Python 3.12 distribution. If macOS prompts for Command Line Tools when running Git, finish that installation first.
- A connected camera, a browser and sufficient free disk space for Python packages, model downloads and optional recordings. Allow several GB for the initial installation; recording space grows with session duration.
- Internet access for the first package/model download. No account token or paid API is needed for the public models. A private GitHub repository still requires repository access to clone it.

## One-time installation

```bash
git clone https://github.com/git-yannick/allergen-spatial-poc.git
cd allergen-spatial-poc
./scripts/setup_study.sh
```

The script creates `.venv`, installs `requirements-live.txt`, and runs `tools.setup_study`. It uses the existing inference implementation, without changing model weights, precision, memory settings or resolution. It prepares:

| Asset | Location and version |
| --- | --- |
| CUTIE source | `.cache/cutie_eval/source`, commit `ec5cdd4cf16f75c73ad785a2f96fb97dbad4125a` |
| CUTIE-Small weights | `.cache/cutie_eval/weights/cutie-small-mega.pth`, SHA256 `f8b52a9c68e7d84f26d52eb771613ad36f7c6ac46a193e093e12ca39f27dd48f` |
| Grounding DINO + Transformers SAM2 | `.cache/huggingface`, model IDs/revisions from `src/config.py` |
| Environment | `.venv`, native Python 3.12 and pinned live dependencies |

Source and checkpoint pins are checked against the validated runtime. Downloads publish only after verification; rerunning setup reuses matching files. If an existing CUTIE checkout or checkpoint differs, setup stops and preserves it. Interrupted temporary downloads are cleaned up. Recognition weights use pinned Hugging Face revisions. These are setup downloads, not additional segmentation during tracking.

A successful setup prints **Live-study preflight passed**. It opens neither a camera nor a study server. Subsequent live launches check cached assets offline. Frozen-frame automatic recognition uses `configs/food_initialization.yaml`; no original lunch clip or reviewed study data is required.

## Launch a study

```bash
./scripts/start_study.sh
```

This is equivalent to an offline preflight followed by:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m tools.run_experiment \
  --config configs/study_live_meal.yaml --mode webcam --record-camera
```

The terminal prints the local researcher and participant URLs, including access tokens. The researcher page opens automatically. Clear samples complete automatically; only uncertain assignments need researcher review. There is no target-allergen input. Both participant links are available in the researcher interface; use the assigned condition on a second display attached to this computer. The server binds only to `127.0.0.1`; another computer/phone cannot use these loopback links. A uses sensor results only; B adds the camera, distinct food colors/names, sample markers and a side legend.

Grant macOS Camera access to the launching application when prompted. If needed, check System Settings → Privacy & Security → Camera. Close other applications that hold the camera. Use `--camera-index 1` if the external camera has a different index:

```bash
.venv/bin/python -m tools.camera_test --camera-index 0
./scripts/start_study.sh --camera-index 1
```

Configure participant ID, condition, food labels/count and sensor mode in the researcher page. **Normal** is the default and gives correct readings for the configured clean/contaminated regions. Optional **False Positive** sets a clean meal and makes only the first reading positive; **False Negative** makes only the first contaminated reading negative. Detect food on one frozen frame, review/edit every region, and Accept All. In Normal choose a clean meal or select the contaminated food region. FN requires a contaminated region; FP stays clean. Confirm ground truth, start tracking and begin the trial. Contamination follows its selected disconnected food region; uncertain tracking requires review. See [Moving ground truth](MOVING_GROUND_TRUTH.md). See the complete [operator checklist](RESEARCHER_WORKFLOW.md). No meal-specific code changes or private recordings are required.

## Recording, results and shutdown

The start script records by default. Disable it with `./scripts/start_study.sh --no-record-camera`. Recording stores the original tracking-view camera image without overlays; it is not a native-resolution or annotated export.

```text
results/study/<participant>/session_<id>/
  session.json
  trials/trial_###/
    ... trial, sample, mask and event evidence ...
    live_camera/recording/
      camera_raw.mp4
      camera_timestamps.csv
```

Use **Finish Trial** and complete decision/confidence. Stop with **Ctrl+C in the launching terminal** so capture and MP4 writing close cleanly. Closing a browser tab does not stop the server. Existing session directories are preserved. [Experiment suite](EXPERIMENT_SUITE.md) documents CSV export and interrupted-session resume.

## Model-free demo

To inspect the interface without a camera, models or MPS:

```bash
./scripts/setup_study.sh --demo
./scripts/start_study.sh --demo
```

The demo uses synthetic shapes with four fixed fixture regions and automatic sample completion. It does not download models or assess recognition. Other systems can try the base Python/OpenCV application, but the setup shell scripts require a POSIX shell and Python 3.12; only macOS is validated here.

A complete scripted A/B check, without opening a browser or server:

```bash
.venv/bin/python -m tools.run_experiment --config configs/study_live_meal.yaml \
  --participant DEMO --mode dry-run --headless-demo --output results/demo
```

## Troubleshooting

| Problem | Action |
| --- | --- |
| `python3.12` is missing | Install Python 3.12, reopen the terminal and rerun setup. |
| Existing `.venv` has another Python version | Keep the old environment under another name, then rerun setup to create a 3.12 environment. |
| A package, source checkout or checkpoint is missing | Rerun `./scripts/setup_study.sh` with internet access. |
| CUTIE source/hash mismatch | Preserve the old files elsewhere and rerun setup; do not bypass the integrity check. |
| MPS is unavailable | Check native arm64 Python/macOS and GPU access; the live path does not silently switch to CPU. |
| Camera is black/unavailable | Check permissions, competing camera apps, connection and index using `tools.camera_test`. |
| `Address already in use` | Stop the previous server in its terminal with Ctrl+C, or use `./scripts/start_study.sh --port 8766`. No process is killed automatically. |
| Old UI after an update | Stop the old server, run setup if dependencies changed, restart and reopen the newly printed links. |
| Automatic masks miss a food | Edit/draw the mask on the frozen frame and review all regions before acceptance. |
| Sample association is unclear | Use Change location and click the source in the captured BEFORE image, then Looks correct. See [guided review](GUIDED_SAMPLE_REVIEW.md). |
| Point is set but Looks correct is disabled | The original food-area identity is unresolved. Match the sampled area to A/B/etc. in the reference image shown on the card. Leave it pending if the physical source cannot be identified. |
| Initialization image or automatic food regions need a fresh start | In Food regions select **New frame & detect again**. A newer camera image is frozen and all foods are detected again. Review masks and allergen locations again; old approvals do not carry over. |

Run an offline installation check without opening the camera:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m tools.setup_study --check
```

For an optional real-runtime check, add `--smoke-test`. It runs two synthetic frames through the unchanged CUTIE MPS adapter with four object IDs. It performs no food recognition and saves no study data. Detailed camera/timing behavior is in [Live camera pipeline](LIVE_CAMERA_PIPELINE.md).
