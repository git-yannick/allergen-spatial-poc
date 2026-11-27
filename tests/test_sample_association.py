"""Association regressions use independent, model-free actions and controls."""
from copy import deepcopy
import json

import cv2
import numpy as np
import pytest

from src.config import DEFAULTS, validate
from src.data_logger import TrialLogger
from src.models import Frame
from src.tracked_change import BeforeAfterChangeDetector
from src.tracked_sampling import TrackedSamplingController
from tests.test_tracked_sampling import Sensor
from tools.demo_sampling import scene, controlled_case, run_demo
from tools.replay_sampling import load_cases, load_cached_controls, run


def compare(before, after, bc, ac, strategy='owned_change_v2', history=None):
    settings = deepcopy(DEFAULTS['sampling']); settings['association_strategy'] = strategy
    if history is None: history = [(Frame(after, 1, .1), ac), (Frame(after, 2, .2), ac)]
    return BeforeAfterChangeDetector(settings).compare(Frame(before, 0, 0.), Frame(after, 3, .3), bc, ac, history)


def removal_case(two=False):
    before, bc, background = scene(); after = before.copy(); ac = [c.copy() for c in bc]
    after[45:80, 65:100] = background[45:80, 65:100]; ac[0].mask[45:80, 65:100] = False
    if two:
        after[155:190, 65:100] = background[155:190, 65:100]; ac[2].mask[155:190, 65:100] = False
    else: after[155:183, 65:93] = (195, 205, 215)  # A competing neighbour's appearance changes.
    return before, after, bc, ac


def test_removed_food_and_appearance_resolve_competing_neighbour_evidence():
    args = removal_case()
    assert compare(*args, strategy='legacy').status == 'AMBIGUOUS'
    result = compare(*args)
    assert result.component_id == 'component_01' and result.status == 'DETECTED'
    assert result.metadata['decision_reason'] == 'persistent_removal_and_appearance'
    assert result.metadata['location_status'] == 'ESTIMATED'


def test_two_actual_removals_stay_unassigned():
    result = compare(*removal_case(two=True))
    assert result.status == 'AMBIGUOUS' and result.component_id is None
    assert result.metadata['decision_reason'] == 'competing_food_changes'


def test_single_pair_removal_can_identify_food_but_does_not_invent_a_point():
    result = compare(*removal_case(), history=[])
    assert result.status == 'FOOD_IDENTIFIED' and result.component_id == 'component_01'
    assert result.metadata['persistence_observations'] == 1
    assert result.metadata['decision_reason'] == 'removal_and_appearance'
    assert result.selected_region_index is None


def test_gained_after_region_does_not_steal_another_foods_removed_pixels():
    before, after, bc, ac = removal_case()
    after[155:183, 65:93] = before[155:183, 65:93]
    ac[1].mask[45:80, 65:100] = True
    result = compare(before, after, bc, ac)
    assert result.component_id == 'component_01'
    assert next(c for c in result.candidates if c['component_id'] == 'component_02')['score'] == 0


@pytest.mark.parametrize('noise', [0, 1])
def test_mask_area_jitter_without_image_change_is_not_sampled(noise):
    before, bc, _ = scene(); ac = [c.copy() for c in bc]; ac[0].mask[45:80, 65:100] = False
    jitter = np.random.default_rng(2).integers(-noise, noise+1, before.shape)
    after = np.clip(before.astype('int16')+jitter, 0, 255).astype('uint8')
    result = compare(before, after, bc, ac)
    assert result.status == 'NO_VISIBLE_CHANGE' and result.component_id is None
    assert result.metadata['alignments']['component_01']['method'] == 'identity_appearance_verified'


@pytest.mark.parametrize('brightness', [8, 20, 30])
def test_camera_exposure_changes_do_not_select_a_food(brightness):
    before, bc, _ = scene(); after = np.clip(before.astype('int16')+brightness, 0, 255).astype('uint8')
    assert compare(before, after, bc, bc).component_id is None


def test_broad_change_releases_food_result_without_precise_location(tmp_path):
    before, bc, _ = scene(); after = before.copy(); after[140:200, 180:275] = (180, 210, 235)
    sensor = Sensor(); logger = TrialLogger(tmp_path, {})
    controller = TrackedSamplingController(sensor, logger, deepcopy(DEFAULTS['sampling']))
    controller.start(Frame(before, 0, 0.), bc)
    for i in (1, 2): controller.observe(Frame(after, i, i/10), bc)
    result = controller.complete(Frame(after, 3, .3), bc)
    assert result.status == 'FOOD_IDENTIFIED' and result.selected_region_index is None
    event = controller.accept(automatic=True)
    assert event.food_component_label == 'fried chicken' and sensor.calls == ['fried chicken']
    assert event.x is event.y is event.change_region is event.changed_region_mask_reference is None
    assert event.review_decision == 'automatic' and not event.researcher_confirmed
    assert event.comparison_metadata['location_status'] == 'UNCERTAIN'
    saved = json.loads((logger.path/'trial.json').read_text())['samples'][0]
    assert saved['food_component_id'] == 'component_04' and saved['sample_x'] is None


def test_thin_change_around_whole_food_does_not_supply_a_precise_marker():
    before, bc, _ = scene(); after = before.copy()
    cv2.rectangle(after, (181, 141), (273, 203), (180, 210, 235), 4)
    result = compare(before, after, bc, bc)
    assert result.status == 'FOOD_IDENTIFIED' and result.component_id == 'component_04'
    assert result.selected_region_index is None
    assert result.candidates[0]['relative_area'] < DEFAULTS['sampling']['max_localized_fraction']
    assert result.candidates[0]['location_extent_fraction'] > DEFAULTS['sampling']['max_localized_fraction']


def test_low_registration_iou_keeps_location_uncertain_with_dominant_food():
    before, bc, _ = scene(); after = before.copy(); ac = [c.copy() for c in bc]
    after[140:200, 180:275] = (180, 210, 235); ac[3].mask[140:177, :] = False
    result = compare(before, after, bc, ac)
    assert result.status == 'FOOD_IDENTIFIED' and result.component_id == 'component_04'
    assert not result.metadata['alignments']['component_04']['valid']
    assert result.metadata['location_status'] == 'UNCERTAIN' and result.selected_region_index is None
    assert result.metadata['warnings'] and not result.metadata['blocking_warnings']


def test_common_mask_translation_cannot_replace_verified_background_for_invalid_alignment(monkeypatch):
    before, bc, _ = scene(); after = before.copy(); ac = [c.copy() for c in bc]
    after[140:205, 180:275] = (180, 210, 235)
    ac[3].mask[140:205, 204:251] = False  # Symmetric removal preserves its centroid.
    monkeypatch.setattr('src.tracked_change.align_states', lambda *args: (np.eye(2, 3, dtype='float32'), dict(status='failed', method='OpenCV ECC Euclidean')))
    result = compare(before, after, bc, ac)
    assert result.metadata['global_motion']['method'] == 'common tracked-mask translation'
    assert not result.metadata['background_registration_verified']
    assert result.status == 'AMBIGUOUS' and result.component_id is None


def test_missing_competitor_or_uncertain_selected_identity_still_blocks_release():
    before, bc, after, ac, _ = controlled_case('A_chicken')
    ac[2].mask[:] = False
    result = compare(before, after, bc, ac)
    assert result.status == 'AMBIGUOUS' and result.component_id is None
    ac = [c.copy() for c in bc]; ac[3].uncertain = True
    result = compare(before, after, bc, ac)
    assert result.status == 'AMBIGUOUS' and result.component_id is None


def test_live_frame_gaps_preserve_distinct_real_observations_and_backward_seek_resets(tmp_path):
    before, bc, _ = scene(); logger = TrialLogger(tmp_path, {})
    controller = TrackedSamplingController(Sensor(), logger, deepcopy(DEFAULTS['sampling']))
    controller.start(Frame(before, 0, 0.), bc)
    for i in (10, 20, 30): controller.observe(Frame(before, i, i/30), bc, allow_frame_gaps=True)
    assert [s.frame.index for s in controller.recent] == [10, 20, 30]
    controller.observe(Frame(before, 5, .1), bc, allow_frame_gaps=True)
    assert [s.frame.index for s in controller.recent] == [5]


def test_old_or_duplicate_history_does_not_claim_current_persistence():
    before, bc, after, ac, _ = controlled_case('A_chicken')
    settings = deepcopy(DEFAULTS['sampling'])
    result = BeforeAfterChangeDetector(settings).compare(Frame(before, 0, 0.), Frame(after, 100, 10.), bc, ac,
        [(Frame(before, 1, .1), bc), (Frame(before, 2, .2), bc)])
    assert result.status == 'DETECTED' and result.metadata['persistence_observations'] == 1
    duplicate = (Frame(after, 99, 9.9), ac)
    result = BeforeAfterChangeDetector(settings).compare(Frame(before, 0, 0.), Frame(after, 100, 10.), bc, ac, [duplicate, duplicate])
    assert result.metadata['persistence_observations'] == 2


@pytest.mark.parametrize('option,value', [('association_strategy', 'typo'), ('max_localized_fraction', 1.1), ('persistence_max_age_seconds', float('nan'))])
def test_invalid_detection_options_fail_validation(option, value):
    config = deepcopy(DEFAULTS); config['sampling'][option] = value
    with pytest.raises(ValueError): validate(config)


def test_replay_reuses_cached_evidence_without_modifying_the_trial(tmp_path):
    demo = run_demo(tmp_path/'source'); trial = demo['trial_directory']
    from pathlib import Path
    original = (Path(trial)/'trial.json').read_bytes()
    cases, hashes = load_cases(trial, controls=True)
    assert cases and hashes
    result = run([trial], tmp_path/'report', controls=True)
    assert result['summary']['owned_change_v2']['correct_food'] == 2
    assert result['summary']['owned_change_v2']['false_control_associations'] == 0
    assert (Path(trial)/'trial.json').read_bytes() == original
    assert (tmp_path/'report'/'summary.csv').exists()


def test_external_video_controls_require_matching_cached_predictions(tmp_path):
    from src.benchmarking.common import file_hash
    from src.benchmarking.real_video import DiskTrackingFrames
    image, components, _ = scene()
    video = tmp_path/'clip.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 10., (320, 240))
    assert writer.isOpened()
    for _ in range(4): writer.write(image)
    writer.release()
    directory = tmp_path/'cache'; directory.mkdir()
    context = dict(source_sha256=file_hash(video))
    store = DiskTrackingFrames(directory/'tracking_frames', context)
    for i in range(4): store.save(i, components)
    store.flush(complete=True)
    summary = dict(context=context, start_frame=0, resolution=[320, 240])
    (directory/'summary.json').write_text(json.dumps(summary))
    config = tmp_path/'controls.yaml'
    config.write_text('sources:\n  - name: stable\n    video: clip.mp4\n    tracking: cache\n    pairs: [[0, 3]]\n    review_note: Synthetic static video control\n')
    cases, sources = load_cached_controls(config)
    assert len(cases) == 1 and len(cases[0].history) == 2
    assert sources[0]['video_sha256'] == context['source_sha256']
    summary['context']['source_sha256'] = 'mismatched source'
    (directory/'summary.json').write_text(json.dumps(summary))
    with pytest.raises(ValueError, match='does not match'): load_cached_controls(config)
