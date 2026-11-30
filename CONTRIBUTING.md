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

The subsequent [local ground-truth update](docs/LOCAL_GROUND_TRUTH.md) passed **361 tests**, including browser checks. Its additional real-CUTIE MPS fixture check retained two disconnected tofu regions under one food ID, with no CPU fallback. The controlled sensor/override example is reproducible with `python -m tools.validate_local_ground_truth`; it is not a real-food localization evaluation.

The [moving ground-truth update](docs/MOVING_GROUND_TRUTH.md) passed **376 tests** on 2026-11-29, including browser checks. Its model-free controlled and cached IMG_3013 replay checks cover private subregion identity, old/new position results, uncertainty/reconfirmation, historical overrides and participant privacy. The replay uses real recorded RGB and existing CUTIE masks with simulated probes; a new physical real-food pilot remains outstanding. Reproduce the portable checks with `python -m tools.validate_moving_ground_truth`.

The [guided sample-review update](docs/GUIDED_SAMPLE_REVIEW.md) passed **389 tests** in the full regression, including browser checks. A subsequent targeted run passed **38 tests**, also covering the final trial-cancellation and duplicate-action recovery checks. Saved real potato-pilot evidence successfully exercised the manual fallback and deliberately wrong food/location proposals without model inference. Original recordings/logs were read only; this was scripted replay rather than a new physical pilot.

The subsequent **assisted acceptance** update passed **414 tests** on 2026-11-29, including browser checks. Clear assignments now release automatically; uncertain ones retain the compact fallback. The target-allergen input was removed, and the standard schema value is unspecified. A final preview-only Chrome check passed as well. Real-food replay cases A–E passed using saved RGB/CUTIE/association evidence, including actual cached automatic acceptance and scripted corrections; C/D deliberately inject incorrect proposals. No new model inference or physical pilot was performed. The server remains loopback-only.

The **fresh-frame detection restart** update passed **422 tests** on 2026-11-29, including browser checks. Its eight new fixture/browser cases cover new RGB/masks, invalidated approvals/truth, pending drawings, serial in-flight detection, superseded success/error results, latest-request coalescing, preserved reference images and rejection after tracking starts. The browser completes fresh mask/area review and initializes tracking from the final frame. These checks use synthetic camera input and model fixtures; no physical camera or running study server was used. See [researcher workflow](docs/RESEARCHER_WORKFLOW.md) for **New frame & detect again**.

The **original-area sample review** fix passed **429 tests** in the full regression, including browser checks. A subsequent **21-test** targeted run covered a stricter missing-area identity guard, including the new edge case. Looks correct now requires resolved truth; lost original-piece identity is matched to an archived A/B reference in the normal card. Live piece counters are hidden on that card, while internal IDs remain unchanged. Reference matching does not clear live tracking uncertainty. The actual saved sample-4 failure (marked ID 2 LOST, observed ID 8 TRACKING) was replayed read only: reference RGB/masks matched their recorded fingerprint, and a scripted match advanced the sensor measurement from 3 to 4 once. No new ML inference, physical identity claim or live-session change was made.

The **neutral reference / two sensor cases** update passed **458 tests** on 2026-11-30, including browser checks. That iteration offered False Positive (clean meal, first completed reading positive) and False Negative (first contaminated reading negative), with one error across each trial; Normal was subsequently restored as the default alongside both optional modes. Coverage includes different-food sequences, local clean/contaminated areas, cancellations, incompatible-truth rejection, historical correction snapshots, future attribution, and contamination-independent reference pixels/labels. Chrome verified three readings in both participant views for each error case, including the clean camera setup. Historical simulation plans remain supported by explicit configuration. The saved sample-4 replay also passed with neutral A/B references, without model inference or changes to its original session. No real camera or running study server was used.

The **mask area removal** update passed **466 tests** on 2026-11-30, including Chrome checks. A final standalone browser check also passed after clearing conflicting click modes when a food action starts. Eight new fixture tests cover subtraction of extra/connected regions, overlap isolation, empty masks with retained food IDs, cancellation/no-op protection, persisted masks, corrected tracking initialization and ground-truth invalidation. The browser removes an extra rice region, cancels/retries, then completes initialization and sampling. No additional recognition inference, model settings or tracking algorithm changes were made; camera input/tracker outputs were fixtures.

Restoring **Normal** as the default alongside optional FP/FN passed **67 targeted tests** on 2026-11-30, including Chrome. Four browser cases exercise Normal with clean/contaminated regions and both error modes, with three readings shared by participant A/B in each case. The change reuses the existing `correct` simulator and free ground-truth setup; no inference or tracking behavior was changed. The broader 466-test result above predates this small setup correction.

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
