"""Replay saved sampling evidence without camera access, model or sensor calls."""
import argparse
from copy import deepcopy
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import yaml

from src.config import DEFAULTS
from src.experiment_presentation import labelled_component_regions
from src.models import FoodComponent, Frame
from src.tracked_change import BeforeAfterChangeDetector
from src.benchmarking.real_video import DiskTrackingFrames
from src.benchmarking.common import file_hash
from src.tracking_source import TrackingSource


@dataclass
class ReplayCase:
    name: str
    before: tuple
    after: tuple
    history: list
    expected: str | None
    provenance: dict


def load_cases(trial, endpoint_source='captured', controls=False):
    """Read immutable trial captures. Labels are evaluation-only, never detector input."""
    trial = Path(trial)
    trial_raw = (trial/'trial.json').read_bytes()
    state = json.loads(trial_raw)
    snapshots = {s['kind']: s for s in state['component_snapshots']}
    inputs = {'trial.json': hashlib.sha256(trial_raw).hexdigest()}
    def read_image(reference, mask=False):
        path = trial/reference
        raw = path.read_bytes()
        inputs[reference] = hashlib.sha256(raw).hexdigest()
        value = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE if mask else cv2.IMREAD_COLOR)
        if value is None: raise ValueError(f'Unreadable cached image: {path}')
        return value > 0 if mask else value
    def endpoint(sample, kind):
        key = f"sample_{sample['sample_id']:03d}_{kind}"
        snap = snapshots[key]
        components = [FoodComponent(c['component_id'], c['label'], read_image(c['mask_reference'], True),
            c.get('confidence', 1.), c.get('uncertain', False), c.get('provenance', 'cached_tracking'),
            c.get('reason', ''), c.get('tracking_status')) for c in snap['components']]
        reference = f"sampling/sample_{sample['sample_id']:03d}/{kind}.png"
        index = snap['frame_index']
        lo, hi = sample['frame_index'], sample['after_frame_index']
        start, end = sample['timestamp_start'], sample['timestamp_complete']
        timestamp = start+(end-start)*(index-lo)/max(hi-lo, 1)
        if endpoint_source == 'tracking' and kind in {'before', 'after'}:
            meta_path = trial/f"live_camera/samples/sample_{sample['sample_id']:03d}_{kind}.json"
            if meta_path.exists():
                raw = meta_path.read_bytes(); inputs[str(meta_path.relative_to(trial))] = hashlib.sha256(raw).hexdigest()
                meta = json.loads(raw)
                reference = meta['tracking_rgb_reference']
                index, timestamp = meta['tracking']['source_frame_id'], meta['tracking']['source_seconds']
        frame = Frame(read_image(reference), index, timestamp)
        if any(c.mask.shape != frame.image.shape[:2] for c in components):
            raise ValueError('Cached RGB/mask geometry differs')
        return frame, components
    cases = []
    for sample in state['samples']:
        if sample.get('status') != 'completed' or not sample.get('after_frame_reference'): continue
        before, after = endpoint(sample, 'before'), endpoint(sample, 'after')
        windows = sorted((s for key, s in snapshots.items() if key.startswith(f"sample_{sample['sample_id']:03d}_window_")), key=lambda s: s['frame_index'])
        history = [endpoint(sample, s['kind'].split(f"sample_{sample['sample_id']:03d}_", 1)[1]) for s in windows]
        name = f"{trial.parent.parent.name}_{trial.name}_sample_{sample['sample_id']:03d}"
        recorded = sample.get('comparison_metadata', {}).get('automatic_detection_status')
        provenance = dict(trial=str(trial), sample_id=sample['sample_id'], endpoint_source=endpoint_source,
            reference_source='stored researcher-confirmed/corrected food' if sample.get('researcher_confirmed') else 'unreviewed; excluded from accuracy',
            recorded_status=recorded, cached_window_frames=len(history),
            window_timestamps='interpolated between saved endpoints; ordering and short-window age only')
        # Historical live windows stored button-time RGB with older masks and no
        # exact per-window mask-source metadata. Do not claim they are aligned.
        if endpoint_source == 'tracking':
            provenance['excluded_unsynchronized_window_frames'] = len(history)
            history = []
        expected = sample['food_component_label'] if sample.get('researcher_confirmed') and sample['food_component_id'] != 'UNKNOWN' else None
        cases.append(ReplayCase(name, before, after, history, expected, provenance))
        if controls:
            if windows:
                window = endpoint(sample, windows[-1]['kind'].split(f"sample_{sample['sample_id']:03d}_", 1)[1])
                captured_after = endpoint(sample, 'after') if endpoint_source == 'captured' else None
                if captured_after and 0 < captured_after[0].timestamp-window[0].timestamp < .3:
                    cases.append(ReplayCase(name+'_short_static_control', window, captured_after, [], None,
                        dict(trial=str(trial), role='control', control='short real post-event interval; verify montage',
                             endpoint_source='captured', sample_id=sample['sample_id'])))
            cases.append(ReplayCase(name+'_identical_control', after, after, [], None,
                dict(trial=str(trial), role='control', control='identical RGB and masks', endpoint_source=endpoint_source)))
    return cases, inputs


def load_cached_controls(config_path):
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text())
    cases, sources = [], []
    for entry in config['sources']:
        video = (config_path.parent/entry['video']).resolve()
        directory = (config_path.parent/entry['tracking']).resolve()
        summary = json.loads((directory/'summary.json').read_text())
        video_hash = file_hash(video)
        if video_hash != summary['context']['source_sha256']:
            raise ValueError('Control video does not match the cached tracking source')
        cache = DiskTrackingFrames(directory/'tracking_frames', summary['context'])
        if not cache.complete: raise ValueError('A complete matching tracking cache is required; no inference fallback is allowed')
        source = TrackingSource(video, start_frame=summary['start_frame'], max_dimension=max(summary['resolution']))
        input_hashes = {}
        def frame(index):
            key, _ = cache._identity(index)
            reference = directory/'tracking_frames'/f'{key}.npz'
            input_hashes[str(reference)] = file_hash(reference)
            result = source.read(index), cache[index]
            if any(c.mask.shape != result[0].image.shape[:2] for c in result[1]):
                raise ValueError('Control RGB/mask geometry differs')
            return result
        try:
            for first, last in entry['pairs']:
                if first >= last: raise ValueError('Control interval must advance forward')
                before, after = frame(first), frame(last)
                history = [frame(i) for i in range(max(first+1, last-2), last)]
                cases.append(ReplayCase(f"{entry['name']}_{first:03d}_{last:03d}", before, after, history, None,
                    dict(role='control', split='independent recording negative', control=entry['review_note'],
                         video=str(video), tracking=str(directory), frame_range=[first, last], endpoint_source='cached synchronized tracking')))
        finally: source.close()
        sources.append(dict(control_config=str(config_path), control_config_sha256=file_hash(config_path),
                            video=str(video), video_sha256=video_hash, prediction_sha256=input_hashes))
    return cases, sources


def draw_case(case, result, path):
    left = labelled_component_regions(case.before[0].image, case.before[1])
    right = labelled_component_regions(case.after[0].image, case.after[1])
    for mask, region in zip(result.region_masks, result.regions):
        if region.component_id == result.component_id:
            right[mask] = (right[mask]*.55+np.array([190, 70, 220])*.45).astype('uint8')
    component = next((c.label for c in case.after[1] if c.component_id == result.component_id), 'UNASSIGNED')
    band = np.full((62, left.shape[1]*2, 3), 28, np.uint8)
    cv2.putText(band, f'{case.name} | {result.status}: {component}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1)
    cv2.putText(band, 'BEFORE | AFTER | location: '+result.metadata.get('location_status', 'legacy'), (8, 47), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
    cv2.imwrite(str(path), np.vstack([band, np.hstack([left, right])]))


def run(trials, output, endpoint_source='captured', controls=False, strategies=('legacy', 'owned_change_v2'), control_configs=()):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    cases, sources = [], []
    for trial in trials:
        added, hashes = load_cases(trial, endpoint_source, controls)
        cases.extend(added); sources.append(dict(trial=str(trial), sha256=hashes))
    for path in control_configs:
        added, info = load_cached_controls(path); cases.extend(added); sources.extend(info)
    rows, detailed = [], []
    for case in cases:
        for strategy in strategies:
            settings = deepcopy(DEFAULTS['sampling']); settings['association_strategy'] = strategy
            detector = BeforeAfterChangeDetector(settings)
            started = time.perf_counter()
            result = detector.compare(*[case.before[0], case.after[0], case.before[1], case.after[1]], history=case.history)
            seconds = time.perf_counter()-started
            actual = next((c.label for c in case.after[1] if c.component_id == result.component_id), None)
            row = dict(case=case.name, strategy=strategy, role=case.provenance.get('role', 'sample'), expected_food=case.expected,
                actual_food=actual, correct=actual == case.expected if case.expected is not None or case.provenance.get('role') == 'control' else None,
                status=result.status, location_status=result.metadata.get('location_status', 'legacy'),
                observations=result.metadata['persistence_observations'], seconds=seconds)
            rows.append(row)
            image = output/f'{case.name}_{strategy}.jpg'; draw_case(case, result, image)
            detailed.append(dict(**row, provenance=case.provenance, candidates=result.candidates, metadata=result.metadata,
                                 regions=[asdict(r) for r in result.regions], image=str(image)))
            print(f"{strategy:16} {case.name}: {result.status:17} {actual or 'UNASSIGNED'} ({seconds:.3f}s)")
    aggregates = {}
    for strategy in strategies:
        positives = [r for r in rows if r['strategy'] == strategy and r['role'] == 'sample' and r['expected_food'] is not None]
        negatives = [r for r in rows if r['strategy'] == strategy and r['role'] == 'control']
        aggregates[strategy] = dict(reviewed_samples=len(positives), correct_food=sum(r['correct'] for r in positives),
            unassigned=sum(r['actual_food'] is None for r in positives), wrong_food=sum(r['actual_food'] is not None and not r['correct'] for r in positives),
            controls=len(negatives), false_control_associations=sum(r['actual_food'] is not None for r in negatives))
    report = dict(schema_version=1, endpoint_source=endpoint_source, settings=DEFAULTS['sampling'],
        notice='Offline replay; no model/sensor calls or original trial changes. Same-clip positive examples are development evidence, not held-out accuracy.',
        detector_sha256=hashlib.sha256(Path('src/tracked_change.py').read_bytes()).hexdigest(),
        sources=sources, summary=aggregates, cases=detailed)
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    with (output/'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ['case'])
        writer.writeheader(); writer.writerows(rows)
    comparisons = []
    for case in cases:
        if case.provenance.get('role') == 'control': continue
        images = [cv2.imread(str(output/f'{case.name}_{strategy}.jpg')) for strategy in strategies]
        if all(image is not None for image in images):
            height = min(image.shape[0] for image in images)
            images = [cv2.resize(image, (round(image.shape[1]*height/image.shape[0]), height)) for image in images]
            row = np.hstack(images)
            header = np.full((30, row.shape[1], 3), 28, np.uint8)
            offset = 0
            for strategy, image in zip(strategies, images):
                cv2.putText(header, strategy, (offset+10, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
                offset += image.shape[1]
            comparisons.append(np.vstack([header, row]))
    if comparisons:
        width = min(row.shape[1] for row in comparisons)
        cv2.imwrite(str(output/'comparison.jpg'), np.vstack([cv2.resize(row, (width, round(row.shape[0]*width/row.shape[1]))) for row in comparisons]))
    print(json.dumps(aggregates, indent=2))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--endpoint-source', choices=['captured', 'tracking'], default='captured')
    parser.add_argument('--include-controls', action='store_true')
    parser.add_argument('--controls-config', type=Path, action='append', default=[])
    args = parser.parse_args(argv)
    run(args.trial, args.output, args.endpoint_source, args.include_controls, control_configs=args.controls_config)


if __name__ == '__main__': main()
