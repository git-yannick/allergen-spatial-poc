"""Only official Cutie-small, compared with the cached optimized SAM2 reference."""
import argparse
import json
import logging
import os
from pathlib import Path
import subprocess
import traceback
import yaml

from src.benchmarking.common import file_hash, write_json
from src.config import load_config
from src.continuous_tracking import run_continuous_tracking
from src.cutie_tracking_experiment import CutieSmallTracker
from tools.benchmark_sam2_memory import observe_memory

ROOT = Path('results/cutie_comparison')
REFERENCE = Path('results/sam2_memory_optimization/c_ptr4')


def load_roi(path):
    if path is None:return None
    data=yaml.safe_load(Path(path).read_text())
    roi=data.get('roi',data) if isinstance(data,dict) else None
    if not isinstance(roi,dict) or type(roi.get('enabled')) is not bool:
        raise ValueError('ROI YAML must contain enabled: true/false and integer x/y/width/height when enabled')
    allowed={'enabled','x','y','width','height'}
    if set(roi)-allowed:raise ValueError('Unknown ROI geometry key')
    if roi['enabled']:
        if any(type(roi.get(k)) is not int for k in ['x','y','width','height']):raise ValueError('ROI geometry must use integer input-frame pixels')
    return roi


def run(segment, root=ROOT, correction=False, roi_config=None):
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0':
        raise ValueError('Start with PYTORCH_ENABLE_MPS_FALLBACK=0; unsupported operations must fail explicitly')
    if correction and segment != 'difficult':
        raise ValueError('The optional correction diagnostic is only on the difficult clip')
    output = root/('correction_diagnostic' if correction else 'cutie_small')/segment
    roi=load_roi(roi_config)
    if (output/'summary.json').exists():
        requested=roi or {'enabled':False}
        saved=json.loads((output/'summary.json').read_text())['tracking'].get('roi',{'enabled':False})
        keys=['enabled','x','y','width','height'] if requested['enabled'] else ['enabled']
        if any(saved.get(k)!=requested.get(k) for k in keys):
            raise ValueError('Cached run has different ROI geometry; choose a new --output directory')
        print('Existing measurement retained; no inference:', output)
        return json.loads((output/'summary.json').read_text())
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = json.loads(Path('.cache/cutie_eval/checkpoint.json').read_text())
    source = Path('.cache/cutie_eval/source').resolve()
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    config = load_config('configs/lunch_sam2_study.yaml')
    settings = {'source': str(source), 'source_commit': commit,
        'dependencies': str(Path('.cache/cutie_eval/deps').resolve()), 'checkpoint': checkpoint['path'],
        'checkpoint_sha256': checkpoint['sha256'], 'amp': True,
        'adapter_sha256': file_hash(Path('src/cutie_tracking_experiment.py'))}
    if roi is not None:settings['roi']=roi
    if correction:
        mask = Path('results/real_videos/lunch_IMG_2807/optimization_review/broccoli_full_f820.png').resolve()
        settings['correction'] = {'frame_index': 820, 'mask': str(mask), 'sha256': file_hash(mask),
            'cached_predictions': str((root/'cutie_small/difficult').resolve())}
    config['tracking']['backend'] = 'cutie_small'
    config['tracking']['cutie_experiment'] = settings
    try:
        with observe_memory(output):
            report = run_continuous_tracking(config,
                'results/real_videos/lunch_IMG_2807/reviewed/initial_tracking_masks' if segment == 'primary' else None,
                output, max_frames=120, tracker_factory=CutieSmallTracker,
                start_frame=0 if segment == 'primary' else 740,
                initial_state_from='results/real_videos/lunch_IMG_2807/sam2_optimized' if segment == 'difficult' else None)
        reference = json.loads((REFERENCE/segment/'summary.json').read_text())
        for key in ('source_sha256', 'initialization', 'resolution', 'start_frame', 'count'):
            if report['context'][key] != reference['context'][key]:
                raise ValueError(f'Cutie input mismatch: {key}')
        assert report['processed_frames'] == 120 and report['tracking']['sequence_steps'] == 120
        report['cutie_benchmark'] = {'scope': 'Secondary corrected diagnostic; not the main benchmark' if correction else 'Zero-intervention main benchmark',
            'paging': json.loads((output/'paging.json').read_text()),
            'sam2_reference': str((REFERENCE/segment/'summary.json').resolve()),
            'sam2_reference_sha256': file_hash(REFERENCE/segment/'summary.json'),
            'sam2_new_inference': False}
        write_json(output/'summary.json', report)
        print(json.dumps({'segment': segment, 'performance': report['performance'],
            'tracking': report['tracking'], 'cutie_benchmark': report['cutie_benchmark']}, indent=2))
        return report
    except Exception as exc:
        write_json(output/'failure.json', {'status': 'failed', 'segment': segment, 'error': str(exc),
            'type': type(exc).__name__, 'traceback': traceback.format_exc(), 'whole_model_cpu_fallback': False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--segment', choices=['primary', 'difficult'], required=True)
    parser.add_argument('--correction-diagnostic', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--roi-config',type=Path,help='Optional fixed ROI YAML, in full tracking-view pixels; no crop resizing')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    run(args.segment, args.output, args.correction_diagnostic,args.roi_config)


if __name__ == '__main__':
    main()
