"""Cache-only Cutie/SAM2 comparison, diagnostics and short visual evidence."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.benchmarking.common import write_json, file_hash
from src.benchmarking.real_video import DiskTrackingFrames
from tools.compare_lightweight_tracking import stability
from tools.benchmark_cutie import ROOT, REFERENCE

COLORS = [(230, 190, 40), (60, 215, 60), (40, 130, 240), (200, 60, 190)]


def load(directory):
    report = json.loads((directory/'summary.json').read_text())
    frames = DiskTrackingFrames(directory/'tracking_frames', report['context'])
    if not frames.complete or len(frames) != 120:
        raise ValueError(f'Incomplete tracking output: {directory}')
    return report, frames


def comparison_video(paths, output):
    captures = [cv2.VideoCapture(str(path)) for path in paths]
    writer = None; count = 0
    try:
        fps = captures[0].get(cv2.CAP_PROP_FPS)
        while True:
            decoded = [capture.read() for capture in captures]
            if not any(ok for ok, _ in decoded):
                break
            if not all(ok for ok, _ in decoded):
                raise ValueError('Comparison clips have different lengths')
            panels = []
            for (_, frame), title in zip(decoded, ['OPTIMIZED SAM2 MPS', 'CUTIE-SMALL MPS']):
                frame = cv2.copyMakeBorder(frame, 28, 0, 0, 0, cv2.BORDER_CONSTANT)
                cv2.putText(frame, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(frame)
            image = np.hstack(panels)
            if writer is None:
                writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps, image.shape[1::-1])
                if not writer.isOpened():
                    raise OSError('Cannot create comparison MP4')
            writer.write(image); count += 1
    finally:
        for capture in captures:
            capture.release()
        if writer:
            writer.release()
    check = cv2.VideoCapture(str(output)); verified = 0
    while check.read()[0]:
        verified += 1
    check.release()
    if verified != count or count != 120:
        raise ValueError('Comparison MP4 did not decode all 120 frames')
    return {'path': str(output.resolve()), 'frames': count, 'codec': 'mp4v', 'titles': ['Optimized SAM2 MPS', 'Cutie-small MPS']}


def summarize(root=ROOT):
    measurements = []
    for segment in ['primary', 'difficult']:
        reference, _ = load(REFERENCE/segment)
        directory = root/'cutie_small'/segment
        report, frames = load(directory)
        for key in ('source_sha256', 'initialization', 'count', 'start_frame', 'resolution'):
            if reference['context'][key] != report['context'][key]:
                raise ValueError(f'Input mismatch: {segment} / {key}')
        rows, proxy = stability(frames)
        for row in rows:
            row['frame_index'] += report['start_frame']
        with (directory/'stability.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        write_json(directory/'stability.json', {'notice': 'Consistency diagnostics, not ground-truth accuracy or semantic identity proof', 'components': proxy})
        p, t = report['performance'], report['tracking']
        measurements.append({'segment': segment, 'cutie': {'fps': p['effective_tracking_fps'],
            'active_processing_seconds': p['tracking_active_seconds'], 'total_active_seconds': p['total_active_seconds'],
            'model_load_seconds': t['timings']['model_initialization_seconds'],
            'peak_process_rss_bytes': p['peak_process_rss_bytes'], 'memory': t['memory'],
            'device': t['device'], 'cpu_fallback_count': t['cpu_fallback_count'],
            'parameter_devices': t['parameter_devices'], 'output_devices': t['prediction_output_devices'],
            'stability': proxy, 'paging': report['cutie_benchmark']['paging']},
            'optimized_sam2_reference': {'fps': reference['performance']['effective_tracking_fps'],
                'original_summary': str((REFERENCE/segment/'summary.json').resolve()),
                'sha256': file_hash(REFERENCE/segment/'summary.json'), 'new_inference': False,
                'notice': 'Original uncached optimized-preset timing retained; cached replay is not timed as inference'},
            'speedup': p['effective_tracking_fps']/reference['performance']['effective_tracking_fps']})
    comparison = comparison_video([REFERENCE/'difficult/tracking.mp4', root/'cutie_small/difficult/tracking.mp4'],
                                  root/'difficult_sam2_vs_cutie.mp4')
    write_json(root/'comparison.json', {'measurements': measurements, 'side_by_side': comparison,
        'order': ['Optimized SAM2 MPS', 'Cutie-small'], 'new_sam2_inference': False,
        'notice': 'Single-run comparison under recorded paging; visual review is separate from consistency diagnostics'})
    print(json.dumps([{k: v for k, v in row.items() if k != 'cutie'} | {'cutie_fps': row['cutie']['fps']} for row in measurements], indent=2))


def render(root=ROOT, corrected=False):
    destination = root/'review'; destination.mkdir(parents=True, exist_ok=True)
    for segment in ['primary', 'difficult']:
        if corrected and segment != 'difficult':
            continue
        reports = {}; stores = {}
        paths = {'optimized_sam2': REFERENCE/segment, 'cutie_small': root/'cutie_small'/segment}
        if corrected:
            paths['cutie_corrected'] = root/'correction_diagnostic'/segment
        for name, directory in paths.items():
            reports[name], stores[name] = load(directory)
        indices = [30, 60, 90, 119] if segment == 'primary' else [770, 798, 801, 811, 820, 840, 859]
        rows = []
        offset = 0 if segment == 'primary' else 740
        for absolute in indices:
            index = absolute-offset
            rgb = cv2.imread(f'results/lightweight_comparison/inputs/{segment}/frames/{index:06d}.png')
            panels = []
            for name in ['RGB', *paths]:
                image = rgb.copy()
                if name != 'RGB':
                    for c in stores[name][index]:
                        color = COLORS[int(c.component_id[-2:])-1]
                        image[c.mask] = (.62*image[c.mask]+.38*np.array(color)).astype('uint8')
                        contours, _ = cv2.findContours(c.mask.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        cv2.drawContours(image, contours, -1, color, 1)
                image = image[130:465, 20:350]
                image = cv2.copyMakeBorder(image, 26, 0, 0, 0, cv2.BORDER_CONSTANT)
                cv2.putText(image, f'{absolute} {name}', (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .47, (255, 255, 255), 1, cv2.LINE_AA)
                panels.append(image)
            rows.append(np.hstack(panels))
        for i in range(0, len(rows), 3):
            path = destination/f'{segment}{"_corrected" if corrected else ""}_{i//3+1}.png'
            cv2.imwrite(str(path), np.vstack(rows[i:i+3])); print(path)
        if segment == 'difficult':
            index = 119; rgb = cv2.imread('results/lightweight_comparison/inputs/difficult/frames/000119.png'); panels = []
            for name in ['RGB', *paths]:
                image = rgb.copy()
                if name != 'RGB':
                    c = next(c for c in stores[name][index] if c.label == 'broccoli')
                    image[c.mask] = (.5*image[c.mask]+.5*np.array(COLORS[1])).astype('uint8')
                    contours, _ = cv2.findContours(c.mask.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(image, contours, -1, COLORS[1], 1)
                image = image[150:440, 20:350]
                image = cv2.copyMakeBorder(image, 26, 0, 0, 0, cv2.BORDER_CONSTANT)
                cv2.putText(image, f'859 {name}', (4, 18), cv2.FONT_HERSHEY_SIMPLEX, .47, (255, 255, 255), 1, cv2.LINE_AA); panels.append(image)
            path = destination/f'broccoli_859{"_corrected" if corrected else ""}.png'
            cv2.imwrite(str(path), np.hstack(panels)); print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--corrected', action='store_true')
    args = parser.parse_args()
    if args.render:
        render(args.output, args.corrected)
    else:
        summarize(args.output)


if __name__ == '__main__':
    main()
