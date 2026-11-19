"""Model-free tracked-sampling demo: six explicit, controlled image/mask cases."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import cv2
import numpy as np

from src.config import DEFAULTS, validate
from src.data_logger import TrialLogger
from src.models import FoodComponent, Frame
from src.sensor_simulation import ConfigurableSensorSimulator
from src.tracked_sampling import TrackedSamplingController


def scene():
    rng = np.random.default_rng(19)
    background = rng.integers(65, 80, (240, 320, 3), dtype='uint8')
    image = background.copy()
    components = []
    for i, (label, box, color) in enumerate([
        ('rice', (30, 30, 125, 95), (185, 195, 205)),
        ('broccoli', (180, 30, 275, 95), (45, 135, 60)),
        ('tofu', (30, 140, 125, 205), (65, 110, 175)),
        ('fried chicken', (180, 140, 275, 205), (40, 85, 140)),
    ], 1):
        x0, y0, x1, y1 = box
        mask = np.zeros(image.shape[:2], bool); mask[y0:y1, x0:x1] = True
        texture = rng.integers(-8, 9, (y1-y0, x1-x0, 1), dtype='int16')
        image[y0:y1, x0:x1] = np.clip(np.array(color)+texture, 0, 255).astype('uint8')
        components.append(FoodComponent(f'component_{i:02d}', label, mask, .99,
                                       provenance='synthetic_tracked_mask_fixture', tracking_status='TRACKING'))
    return image, components, background


def move_components(image, components, background, movements):
    result, copied = image.copy(), [c.copy() for c in components]
    for c in copied:
        if c.component_id in movements: result[c.mask] = background[c.mask]
    for c in copied:
        if c.component_id not in movements: continue
        dx, dy = movements[c.component_id]
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        moved = cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]))
        c.mask = cv2.warpAffine(c.mask.astype('uint8'), matrix, (image.shape[1], image.shape[0]), flags=cv2.INTER_NEAREST).astype(bool)
        result[c.mask] = moved[c.mask]
    return result, copied


def controlled_case(name):
    before, components, background = scene()
    after, tracked = before.copy(), [c.copy() for c in components]
    expected = 'NO_VISIBLE_CHANGE'
    if name == 'A_chicken':
        after[160:184, 210:234] = (180, 210, 235); expected = 'DETECTED'
    elif name == 'B_tofu':
        after[160:182, 62:86] = (195, 205, 215); expected = 'DETECTED'
    elif name == 'D_multiple_foods':
        after, tracked = move_components(before, components, background, {'component_03': (16, 0), 'component_04': (-16, -5)})
        expected = 'AMBIGUOUS'
    elif name == 'F_movement_only':
        after, tracked = move_components(before, components, background, {'component_04': (18, -8)})
    elif name not in {'C_transient_chopsticks', 'E_no_difference'}:
        raise ValueError('Unknown controlled demo case')
    return before, components, after, tracked, expected


def run_demo(output):
    config = deepcopy(DEFAULTS)
    config['sampling']['enabled'] = True
    config['tracking']['tracking_only'] = True
    config['meal_states']['enabled'] = False
    config['food_labels'] = ['rice', 'broccoli', 'tofu', 'fried chicken']
    config['sensor'].update(mode='predefined', sequences={'fried chicken': ['NEGATIVE'], 'tofu': ['POSITIVE'], '*': ['INVALID']*4})
    validate(config)
    logger = TrialLogger(output, config, {'backend': 'synthetic_tracking_fixtures', 'notice': 'No model or real-food validation'})
    logger.state['source'] = {'path': 'synthetic://sampling-cases', 'width': 320, 'height': 240, 'fps': 10}
    controller = TrackedSamplingController(ConfigurableSensorSimulator(config['sensor']), logger, config['sampling'])
    rows = []
    try:
        for number, name in enumerate(['A_chicken', 'B_tofu', 'C_transient_chopsticks', 'D_multiple_foods', 'E_no_difference', 'F_movement_only']):
            before, bc, after, ac, expected = controlled_case(name)
            index = number*10
            controller.start(Frame(before, index, index/10), bc)
            for step in [1, 2, 3]:
                image = after.copy()
                if name == 'C_transient_chopsticks' and step == 1:
                    cv2.line(image, (170, 155), (285, 190), (190, 190, 190), 4)
                controller.observe(Frame(image, index+step, (index+step)/10), ac)
            analysis = controller.complete(Frame(after, index+4, (index+4)/10), ac)
            event = controller.accept()  # Explicit scripted researcher acceptance, including UNKNOWN cases.
            row = {'case': name, 'expected': expected, 'actual': analysis.status, 'component': event.food_component_label,
                   'sensor_result': event.sensor_result, 'sample_id': event.sample_id,
                   'debug': str((logger.path/f'sampling/sample_{event.sample_id:03d}/debug.png').resolve())}
            rows.append(row)
            print(f'{name}: {analysis.status}; {event.food_component_label}; simulated {event.sensor_result}')
        report = {'notice': 'Synthetic explicit-start/complete/review fixture demo; no model inference or automatic sampling',
                  'cases': rows, 'all_cases_passed': all(r['expected'] == r['actual'] for r in rows), 'trial_directory': str(logger.path.resolve())}
        logger._json(logger.path/'demo_summary.json', report)
        print(f'Trial: {logger.path.resolve()}')
        print(f'Log: {(logger.path/"events.jsonl").resolve()}')
        if not report['all_cases_passed']: raise RuntimeError('A controlled case failed; inspect demo_summary.json and debug images')
        return report
    finally:
        controller.abort_pending('Demo stopped before researcher confirmation')
        logger.close('sampling_demo_completed' if len(rows) == 6 else 'sampling_demo_interrupted')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='outputs/sampling_demo')
    args = parser.parse_args(argv)
    run_demo(args.output)


if __name__ == '__main__':
    main()
