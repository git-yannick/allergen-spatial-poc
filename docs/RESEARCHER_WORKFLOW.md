# Run a meal experiment

On a new machine, follow [Getting started](GETTING_STARTED.md) once. For daily operation, run `./scripts/start_study.sh` from the project directory. This checks cached models, disables MPS CPU fallback, opens the researcher page and records the camera. Add `--no-record-camera` to disable recording.

The underlying CLI remains available:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m tools.run_experiment \
  --config configs/study_live_meal.yaml --mode webcam --record-camera
```

The file supplies camera/model defaults and initial suggestions. Food labels, region count, contamination and condition can now be defined in the researcher page. Restart the server after installing a code update; the page reports when an older server cannot handle the new setup.

1. **Define the experiment.** Enter the participant ID and choose **A · Without camera** or **B · Camera & masks**. This choice is stored as the actual condition for this single experiment. Name the meal and target allergen. For each food region, enter a unique label; **Add food region / Remove** changes the number of masks. Mark **Simulated allergen present** for contaminated regions. These are study ground-truth settings, never camera predictions.
2. **Choose sensor behavior.** Select **Correct results**, **Errors at specific measurements** (for example `1, 4`), or **Error probabilities** with separate false-negative/false-positive percentages. Planned errors invert the correct result: contaminated food produces a false negative, clean food a false positive. Completed samples count as measurements; cancellation before completion consumes no result. Corrections reuse the original measurement. Keep or change the simulation seed for reproducible probability draws.
3. **Prepare the meal.** Click **Start Session**, position the meal and select **Prepare Masks** to freeze a clear frame.
4. **Detect and review.** Click **Detect Food Components**. Inspect every colored region and label. Use **Accept**, **Edit**, **Redetect** or **Draw manually** for the food that needs attention. Draw boundary points and select **Save region**; **Add part** includes disconnected pieces in that food's mask. Other regions are retained.
5. **Start tracking.** After reviewing the complete state, select **Accept All → Accept & Start Tracking**. The latter also accepts all regions directly. Wait for **Tracking active** and check the live masks.
6. **Open the participant view.** The Participant Interfaces card has separate **Open / Copy Link** controls for A and B. Both use this session and share samples/results. Use the assigned condition for the actual participant run. Both show the waiting screen until Begin Trial.
7. **Begin trial.** Click **Begin Trial**. A has no camera view; B shows the live meal with distinct colored masks, food names, a legend and completed sample markers. Internal tracking remains active in both.
8. **Let sampling run.** The participant finishes each sample and receives its result automatically, then can continue. Unclear associations are recorded as unassigned/uncertain. Use **Override** in the completed sample history only when needed: select the food/correct point on its captured AFTER image. Changes update immediately, including the simulated result using the same measurement number/draw. **Done** closes correction; it does not block a new sample. Manual confirmation remains optional in Advanced.
9. **Finish.** Select **Finish Trial**. The participant completes Eat / Do Not Eat and confidence. The reference decision uses the configured contamination, independently of sensor errors. Stop with Ctrl+C to close capture and recordings cleanly.

Food identity and the exact sample location are now separate: a known food may show “location uncertain” and still release its normal simulated result without a marker or required override. Ask participants to move hands/utensils away before Finish Sample. Analysis uses a completed tracking frame with its own masks; paused tracking must resume before a later AFTER can be captured. See [recognition validation](SAMPLE_ASSOCIATION_VALIDATION.md).

**Optional surface appearance:** Set **Show possible surface changes** during setup or with the current trial's switch. After accepting the masks, keep the meal still until the researcher status says **Observing surface appearance**. B's side legend explains food masks, sample-result colors and the neutral hatching. A remains sensor-only. The annotation is descriptive and independent of measurements. Off/on or a reviewed mask correction starts a new reference; setting transitions and confirmed evidence are logged. See [surface visualization](SURFACE_CHANGE_VISUALIZATION.md) for validation and limits.

Automatic masks still need visual review. Advanced / Diagnostics retains the original expert controls and an optional configured multi-trial study sequence. The initial template does not need editing for a different meal. See [Advanced researcher diagnostics](RESEARCHER_DIAGNOSTICS.md) for provenance and outputs.
