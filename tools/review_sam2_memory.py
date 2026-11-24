"""Cache-only diagnostics and contact sheets for the bounded SAM2 memory grid."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.benchmarking.common import write_json
from src.benchmarking.real_video import DiskTrackingFrames
from tools.compare_lightweight_tracking import stability

ROOT = Path('results/sam2_memory_optimization')
COLORS = [(230, 190, 40), (60, 215, 60), (40, 130, 240), (200, 60, 190)]


def summary(root=ROOT):
    table = []
    for variant in ['baseline', 'a', 'b', 'c', 'pointers4', 'c_ptr4']:
        for segment in ['primary', 'difficult']:
            directory = root/variant/segment
            if not (directory/'summary.json').exists():
                continue
            report = json.loads((directory/'summary.json').read_text())
            if 'memory_optimization' not in report:
                continue  # The common harness writes a preliminary summary before export.
            frames = DiskTrackingFrames(directory/'tracking_frames', report['context'])
            if not frames.complete or len(frames) != 120:
                raise ValueError(f'Incomplete run: {directory}')
            reference = json.loads((root/'baseline'/segment/'summary.json').read_text())
            for key in ('source_sha256', 'initialization', 'checkpoint_sha256', 'resolution', 'count', 'start_frame'):
                if report['context'][key] != reference['context'][key]:
                    raise ValueError(f'Mismatched {key}: {directory}')
            rows, proxy = stability(frames)
            for row in rows:
                row['frame_index'] += report['start_frame']
            with (directory/'stability.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            write_json(directory/'stability.json', {'notice': 'Temporal consistency, not ground-truth accuracy', 'components': proxy})
            p, t = report['performance'], report['tracking']
            memory = t['memory_experiment']
            table.append({'variant': variant, 'segment': segment, 'fps': p['effective_tracking_fps'],
                'active_processing_seconds': p['tracking_active_seconds'],
                'model_load_seconds': t['timings']['model_initialization_seconds'],
                'peak_process_rss_bytes': p['peak_process_rss_bytes'],
                'peak_mps_driver_bytes': t['memory']['peak_accelerator_reserved_or_driver_bytes'],
                'peak_mps_live_bytes': t['memory']['peak_accelerator_allocated_bytes'],
                'cpu_fallback': t['fallback_reason'], 'effective_memory': memory['effective'],
                'attention_samples': memory['attention_samples'], 'stability': proxy,
                'paging': report['memory_optimization']['paging'],
                'reference_fps': reference['performance']['effective_tracking_fps'],
                'speedup': p['effective_tracking_fps']/reference['performance']['effective_tracking_fps'],
                'all_four_ids_present': len(proxy) == 4 and all(v['missing_id_frames'] == 0 for v in proxy.values()),
                'all_four_nonempty': len(proxy) == 4 and all(v['empty_frames'] == 0 for v in proxy.values())})
    write_json(root/'measurements.json', {'measurements': table, 'quality': 'Visual review required; stable IDs and consistency are not accuracy'})
    print(json.dumps([{k: v for k, v in row.items() if k in {'variant', 'segment', 'fps', 'speedup', 'active_processing_seconds', 'all_four_nonempty'}} for row in table], indent=2))


def render(root=ROOT, variants=('baseline', 'a', 'b', 'c'), segment='difficult'):
    stores = {}
    for variant in variants:
        directory = root/variant/segment
        report = json.loads((directory/'summary.json').read_text())
        stores[variant] = DiskTrackingFrames(directory/'tracking_frames', report['context'])
    source_indices = [30, 60, 119] if segment == 'primary' else [770, 798, 801, 811, 820, 840, 859]
    offset = 0 if segment == 'primary' else 740
    rows = []
    for source_index in source_indices:
        index = source_index-offset
        rgb = cv2.imread(f'results/lightweight_comparison/inputs/{segment}/frames/{index:06d}.png')
        panels = []
        for variant in ['RGB', *variants]:
            image = rgb.copy()
            if variant != 'RGB':
                for component in stores[variant][index]:
                    color = COLORS[int(component.component_id[-2:])-1]
                    image[component.mask] = (.62*image[component.mask]+.38*np.array(color)).astype('uint8')
                    contours, _ = cv2.findContours(component.mask.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(image, contours, -1, color, 1)
            image = image[130:465, 20:350]
            image = cv2.copyMakeBorder(image, 26, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(image, f'{source_index} {variant}', (5, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(image)
        rows.append(np.hstack(panels))
    output = root/'review'; output.mkdir(exist_ok=True)
    # Separate small sheets keep occluded food regions visible at native size.
    for i in range(0, len(rows), 3):
        path = output/f'{segment}_{"_".join(variants)}_{i//3+1}.png'
        cv2.imwrite(str(path), np.vstack(rows[i:i+3])); print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--segment', choices=['primary', 'difficult'], default='difficult')
    parser.add_argument('--variants', nargs='+', default=['baseline', 'a', 'b', 'c'])
    args = parser.parse_args()
    if args.render:
        render(args.output, args.variants, args.segment)
    else:
        summary(args.output)


if __name__ == '__main__':
    main()
