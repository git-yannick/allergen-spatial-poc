# Local input data

The live camera study needs no prerecorded meal or dataset. Follow [Getting started](../docs/GETTING_STARTED.md); researchers enter the actual meal and review masks in the browser.

Private recordings, datasets and generated fixtures are intentionally excluded from Git. Store study outputs under `results/` and back them up separately. Model source/weights belong under `.cache/`, prepared by `scripts/setup_study.sh`.

For optional recorded-video workflows, supply your own MP4 or naturally sorted same-size PNG/JPEG sequence in a copied config. YAML paths resolve relative to the config. Example lunch configurations refer to local artifacts that are not included in a clone.

Generate synthetic desktop/video fixtures with `python -m scripts.make_demo --images`. This writes `data/demo/meal.mp4` and `data/demo/frames/`; shapes are not food-recognition evidence. The browser demo (`./scripts/start_study.sh --demo`) generates its fixture in memory and requires no input files.
