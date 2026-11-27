# Advanced researcher diagnostics

The normal [researcher workflow](RESEARCHER_WORKFLOW.md) is in the staged interface. **Advanced / Diagnostics** is collapsed by default and retains the previous expert controls, raw state, preview/tracking rates, latency, ROI, object IDs, sample debug evidence, exact-frame mask loading and timestamped notes. Technical information and semantic labels remain researcher-only.

## Automatic initialization

`GroundedSAM2Segmenter` in `src/segmentation.py` is the existing pretrained initializer:

- Grounding DINO: `IDEA-Research/grounding-dino-tiny`, revision `a2bb814dd30d776dcf7e30523b00659f4f141c71`.
- SAM 2 image segmentation: `facebook/sam2.1-hiera-tiny`, revision `de431c4043854a71d8101e17995dfe596bf101a5`.

Earlier reviewed lunch masks retain `pretrained_grounded_sam2` provenance in their `index.json`; this pipeline was present but disconnected from the webcam adapter. The new `FrozenFoodDetector` invokes it only after an explicit initial Detect/Redetect request, on a copied frozen full-view RGB frame. It runs in a background thread while capture/preview remain responsive. The session owner applies/logs completed predictions. It does not run on intermediate video frames, during sampling or on a timer. After tracking starts, corrections retain the existing full-mask polygon path.

Expected food prompts come from the session's frozen **`components`** list. The researcher can edit its labels/count at setup; template suggestions remain optional. `initialization_config` optionally names an existing vision YAML; otherwise `tracking_config` supplies its model settings. Those paths resolve relative to the study YAML. Existing revisions, detector/NMS/area thresholds, model device selection and explicit fallback reporting are reused. Existing local cache settings apply. Missing/unavailable weights produce a visible error with manual fallback. Install/cache the project's existing ML requirements once; no new dependency or model family is introduced.

The detector returns `FoodComponent` instances with boolean full-frame masks, label, confidence, uncertainty and provenance. Existing proposal filtering removes same-label duplicates. Retained disconnected pieces of one expected food are combined into its mask. The ordered scenario registry remains `component_01` through `component_N`, including empty entries for missing foods. CUTIE receives this reviewed full-mask stack through its existing initializer. Accept All only records review; Accept & Start Tracking/A explicitly starts initialization. Detector models are released before CUTIE initialization.

## Expert setup and correction

| Action | Shortcut / control |
| --- | --- |
| Freeze setup / completed tracking correction | F / Freeze |
| Select a component | TAB |
| Replace a mask | C |
| Append a disconnected part | B |
| Save polygon with at least three vertices | ENTER during mask review |
| Cancel unfinished polygon | X |
| Accept full reviewed state | A |
| Pause/resume tracking | P |
| Freeze correction; preserve an already open review | E |
| Capture BEFORE / AFTER | SPACE / ENTER outside mask review |
| Confirm / reject sample | Y / N |
| Manual sample location | M, then click captured AFTER food |
| Cancel unconfirmed sample | ESC |

Step (.) and I/K point prompts remain available only on the existing recorded-video SAM2 path; their live CUTIE dependencies are explicit. Existing recorded-review label/new-component shortcuts remain supported. Resolve an active sample before editing tracking masks. Permanent corrections preserve the initial memory, known IDs/labels, fixed ROI and current settings.

A new F during initial review deliberately selects a new setup and can discard initial drawings. Use Edit/C/B for the current frozen frame. The workspace is optional and locks after first acceptance; changing it later requires a new trial. Loaded masks require matching IDs/labels/geometry and an `initial_frame.png` exactly equal to the current frozen RGB. Old masks cannot silently initialize a different live meal.

## Session and participant routing

The command's `--mode` supplies the browser setup default. Webcam mode can preview before a participant session exists; the same capture source transfers into the session without opening another camera. A new trial obtains its own source normally. Participant ID, condition, meal regions and simulation settings are normal setup controls; the source template, expert mode, output directory, notes and order override remain in Advanced. The configured order/counterbalancing is retained when Use configured study sequence is selected.

The authenticated researcher state exposes a participant path and its participant/session/trial/condition context. The browser constructs the full URL from its own origin. This link is absent from participant state. It continues to address the same active study host as trials advance. Open Participant View checks reachability and reports failure with Retry; Copy Link reports success or offers selection of the displayed URL if clipboard access is unavailable.

A/B rendering and actions are unchanged. A continues camera capture, CUTIE, spatial analysis/logging and researcher correction internally while its participant UI omits the spatial view. B now displays the RGB feed with named, categorically colored food regions, a legend and completed markers. Final decision/confidence remain in the participant interface.

## Corrections and provenance

No SampleEvent/CSV/schema-version changes were made. Additional audit details use the existing JSON metadata and sidecars:

- `trial.json`: `samples[].comparison_metadata.researcher_review` contains `automatic_component`, `final_component`, `component_source`, `automatic_position`, `final_position`, `position_source` and the override history. Components contain ID and label; positions use captured AFTER tracking-view pixels.
- `events.jsonl`: `researcher_sample_automatic_assignment` snapshots the original result before any edit; `researcher_sample_override` records subsequent explicit changes. Existing analyzed/correction/sample/UI events remain.
- `live_camera/setup/review.json`: `mask_initialization_source` is `automatic`, `automatic_corrected` or `manual`; exact RGB identity, final mask hashes, model metadata and ROI are retained.
- `live_camera/proposals/round_###/`: frozen `initial_frame.png`, original per-instance PNGs/`index.json` and `proposal_selection.json`. Original proposals remain available after correction.
- Existing CSV columns and exports retain their format. Read JSON/JSONL for the added automatic-versus-final details.

Changing a component currently requires an explicit point in that component's captured mask. The UI supplies food buttons from the active scenario, followed by a click; it does not silently invent a new position at the component centroid. Point selection uses the existing `manual_select` validation and confirmation/sensor behavior. It can adjust an uncertain/no-change sample for a technical test without asserting a detected food manipulation. In optional manual mode no result is drawn before Confirm; automatic mode completes/releases the sample after AFTER analysis.

## Validation

```bash
RUN_RESEARCHER_BROWSER_TESTS=1 .venv/bin/python -m pytest -q
```

Installed Chrome plus loopback access enables the optional real browser tests, without a physical camera or ML weights. They exercise the normal staged interface and retained expert keyboard/button routes. The new tests cover scenario prompts, immutable frozen inputs, proposal mapping, one-food fallback, redetection preserving other masks, exact masks delivered to CUTIE, participant routing, A/B behavior, corrections/provenance, hidden diagnostics and camera-source transfer.

The external AVerMedia PW310P test used camera 0 with the existing AVFOUNDATION settings: 1920×1080 native, 640×360 view. Actual Grounding DINO and SAM 2 ran on MPS and proposed all four foods. Rice/water spinach were retained; tofu/kimchi needed individual boundary corrections because of overlapping proposals. Detection thresholds were not tuned. Reviewed masks initialized the actual frozen CUTIE MPS backend, all four IDs survived and live propagation was observed. The participant link opened the correct session, Condition A omitted the image, and Begin/sample association/override/confirmation/Finish-to-decision worked. CPU fallback was disabled for CUTIE; camera read failures and browser errors were zero. The separate diagnostic run shut down cleanly without moving the meal for sampling validation.

Evidence under `results/guided_workflow_validation/` includes `validation.json`, setup/review/ready/trial screenshots, original and corrected mask review images, and the referenced complete diagnostic session logs. This validates workflow/integration, not unattended segmentation quality, allergen truth, tracking accuracy or throughput. The existing Transformers SAM 2 loader emitted its image/video-configuration warning but completed segmentation successfully with the pinned cached weights.

Final regression run on 2026-11-27: **254 passed**, including both optional Chrome researcher tests. Participant JavaScript was checked byte-for-byte against the pre-task version; CUTIE implementation/settings, sampling controller, sensor simulator, CSV/dataclass schema, camera backend/settings and the original pilot configuration were unchanged.

## Researcher-defined experiments, conditions and simulated truth

The setup now accepts an arbitrary nonempty list of uniquely named food regions. Each list entry becomes one stable component ID/mask. Disconnected parts can remain in the same mask through Add part. This is supported on the live webcam path; recorded/practice inputs retain their configured geometry/labels. A deep copy of the chosen template supplies model/camera settings, sensor defaults and study metadata; the entered meal replaces its components/name only in the saved session configuration. The source YAML is not edited. `researcher_meal_setup` records the region count and template.

The normal Condition selector creates one experiment in the explicitly chosen A or B condition. Choose **Use configured study sequence** to retain the original order/counterbalancing; an Advanced order override is available in that mode. The selected condition is stored in the real trial/session order and exports, rather than being only a display switch.

Two authenticated participant paths render fixed A and B presentations of that same session. A does not request camera images and its view token cannot fetch them. B receives the named, colored masks and completed markers even when the assigned trial is A. Both use the same sampling controller, pending-request guard, confirmation, sensor cursor and final-decision flow. They do not create separate trials or duplicate sensor draws. The original assigned-view token remains compatible. Participant action events record `presentation_condition`, while the configured trial condition stays unchanged when a link is opened. Researcher links/truth/error plans remain absent from participant state.

`food_truth` stores explicit allergen presence per food and `target_allergen` identifies the simulated target. The reference `ground_truth_decision` is DO_NOT_EAT if any region is configured as contaminated, otherwise EAT. It is independent of the simulated sensor's errors. The participant sees neither contamination flags nor the error plan.

`FoodRegionSensorSimulator` is used only for this new explicit configuration. The original predefined/random simulator and source templates remain supported unchanged. Available `sensor_plan` modes:

- `correct`: positive for a contaminated region, negative for a clean region.
- `scheduled`: invert the truth at the positive, one-based global confirmed-measurement numbers in `error_measurements`; all other measurements are correct. A cancelled/rejected sample does not advance this plan.
- `probabilistic`: use `false_negative_rate` only for contaminated foods and `false_positive_rate` only for clean foods. Rates are stored as fractions in [0,1], entered as percentages. Draws use the saved seed and are reproducible.

The simulator never receives an image. Each confirmed sample includes `comparison_metadata.simulated_sensor`: target, region, allergen truth, expected/observed result, true/false-positive/negative classification, measurement number, mode, probability/draw where applicable and seed. `simulated_sensor_evaluation` events retain the same audit data. An unknown region yields INVALID. Automatic mode releases that uncertain result without blocking; an optional late association correction replays the original measurement. Manual mode still requires association before Confirm. Automatic versus researcher-corrected locations remain separately recorded. Existing sample/CSV schemas are unchanged; the new details live in JSON metadata and the frozen scenario.

Additional tests cover free region counts (1/3/5), actual single-condition assignment, contamination-derived reference decisions, deterministic first-measurement errors, 0/100 percent boundaries, seeded intermediate probabilities, cancellation/rejection semantics, both authenticated views and normal browser setup through a confirmed sample. UI-only example screenshots under `results/custom_experiment_ui_validation/` use synthetic regions, not new real-meal inference.

Final regression run for the configurable experiment setup on 2026-11-27: **283 passed**, including real Chrome tests of both planned/probabilistic errors and both participant views. Tracking, mask-inference implementation, sampling controller and camera settings remained unchanged; no running researcher camera session was stopped for these model-free checks.

## Automatic completion and cached late corrections

`sample_review_mode: automatic` is the default in the live-meal template and normal webcam setup. Advanced can retain manual confirmation. Automatic completion records its release mode instead of claiming researcher confirmation. The subsequent [association update](SAMPLE_ASSOCIATION_VALIDATION.md) adds synchronized evidence and separate food/location status; an identified food does not require an invented point. Completed samples can be corrected from original AFTER RGB/component snapshots independently of a new pending sample. The study queue serializes changes. Food-dependent sensor replay evaluates the saved measurement number, error plan and probability draw without advancing RNG/cursors or changing the latest evaluation. Corrections append original/final evidence and results to JSON history and preserve the sample ID and CSV layout.

The participant renderer now uses stable categorical food colors and names in B, with an HTML legend. A remains sensor-only. No contamination truth/error plan is exposed through either participant view. Recognition improvements are explicitly deferred to [the evidence-based plan](SAMPLE_ASSOCIATION_IMPROVEMENT_PLAN.md).
