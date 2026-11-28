# Development and maintenance

For installation and operation, use [Getting started](docs/GETTING_STARTED.md). The supported live environment is native Apple Silicon macOS, Python 3.12 and the pinned CUTIE MPS runtime. No frontend package manager or build step is needed.

## Tests

The main suite is model-free and does not open the real camera or load model weights:

```bash
.venv/bin/python -m pip install 'pytest>=8,<10'
.venv/bin/python -m pytest -q
.venv/bin/python -m tools.check_docs
```

Some tests bind isolated loopback HTTP ports and encode/decode synthetic video. They need local socket/media permissions. Optional browser checks require Google Chrome on macOS:

```bash
RUN_RESEARCHER_BROWSER_TESTS=1 .venv/bin/python -m pytest -q
```

Validate the real CUTIE installation separately, without a camera or study server:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m tools.setup_study --check --smoke-test
```

A fully scripted synthetic study check is documented in [Getting started](docs/GETTING_STARTED.md#model-free-demo). Do not interrupt a real study server or start a camera merely to run software tests.

Sharing validation on 2026-11-28: **336 tests passed**, including the optional browser checks. A separate source-only checkout completed demo setup, both A/B trials and CSV export. Live dependencies installed into a fresh environment; asset preparation succeeded against empty caches, and offline CUTIE MPS inference retained four IDs on two synthetic frames. The setup/start scripts were also checked in the isolated checkout. This validates installation and software flow, not a new real-meal accuracy result.

## Dependency and model ownership

- `requirements.txt`: base model-free UI/runtime dependencies.
- `requirements-ml.txt`: shared recognition dependencies, including pinned torch/torchvision/Transformers.
- `requirements-live.txt`: exact direct-package versions for the validated live-study environment, including CUTIE's inference-only dependencies. Transitive dependencies are resolved by pip; this is not a cross-platform lockfile.
- `requirements-sam2.txt`: optional official SAM2 recorded-video package.
- `benchmarks/requirements/`: isolated historical alternative-backend environments; not part of normal setup.
- `pyproject.toml`: package metadata, base dependency ranges and optional generic extras. The documented pinned live setup uses `requirements-live.txt`.

CUTIE source/checkpoint constants belong to `src/live_cutie.py`; the camera YAML mirrors them and the runtime rejects mismatches. Grounding DINO/SAM2 model IDs/revisions belong to `src/config.py`. Setup reads these existing configurations rather than choosing newer model revisions. Do not change model weights, precision, memory policy, corrections or internal resolution as incidental maintenance.

## Documentation and data

Write maintained documentation, UI defaults and code comments in English. Food labels and researcher-entered notes may use any language. README is the short current entry point; Getting started owns installation/troubleshooting; Researcher workflow owns the operator checklist; Project overview owns current architecture.

Move dated measurements and superseded audits to `docs/archive/` with an explicit historical scope. Preserve their measured values and provenance; do not present an old recommendation as current application behavior. Specialized SAM2/MealState tools remain documented as optional research workflows.

Keep recordings, participant/session evidence, downloaded models and generated results out of Git. They are ignored by `.gitignore` and need separate storage/backups. Never delete reviewed masks or study data as source cleanup. Test fixtures and documentation images must be synthetic or deliberately cleared for sharing. Before committing, run `git diff --check` and inspect `git status` for accidental data files.
