"""Bounded SAM2 MPS memory grid, using the existing reviewed lunch inputs."""
import argparse
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import threading
from unittest.mock import patch

import yaml

from src.benchmarking.common import file_hash, write_json
from src.config import load_config
from src.continuous_tracking import run_continuous_tracking, load_initial_masks
from src.sam2_tracking import resolve_checkpoint
from src.sam2_memory_experiments import MemoryExperimentTracker, OVERRIDES, validate_memory
from src.tracking_backends import ConfiguredTracker
from src.tracking_performance import active_time

ROOT = Path('results/sam2_memory_optimization')
INITIAL = 'results/real_videos/lunch_IMG_2807/reviewed/initial_tracking_masks'
CACHED = 'results/real_videos/lunch_IMG_2807/sam2_optimized'


def memory_sample():
    raw = subprocess.check_output(['/usr/bin/vm_stat'], text=True)
    counters = {k: int(v) for k, v in re.findall(r'^([^:\n]+):\s+(\d+)\.', raw, re.M)}
    return {'active_time': active_time(), 'page_size': int(re.search(r'page size of (\d+)', raw)[1]),
        'counters': counters,
        'swap': subprocess.check_output(['/usr/sbin/sysctl', 'vm.swapusage'], text=True).strip()}


@contextmanager
def observe_memory(directory):
    rows, stopped = [], threading.Event()
    def sample():
        try:
            rows.append(memory_sample())
        except (OSError, subprocess.CalledProcessError) as exc:
            rows.append({'error': str(exc), 'active_time': active_time()})
    def worker():
        while not stopped.wait(5):
            sample()
    sample()
    thread = threading.Thread(target=worker, daemon=True); thread.start()
    try:
        yield
    finally:
        stopped.set(); thread.join(); sample()
        report = {'scope': 'System-wide paging, not attributed solely to SAM2', 'samples': rows}
        if 'counters' in rows[0] and 'counters' in rows[-1]:
            first, last = rows[0], rows[-1]
            report['active_seconds'] = last['active_time']-first['active_time']
            report['deltas'] = {k: last['counters'][k]-first['counters'][k]
                for k in ('Swapins', 'Swapouts', 'Pageins', 'Pageouts', 'Compressions', 'Decompressions')}
            report['active_paging'] = bool(report['deltas']['Swapins'] or report['deltas']['Swapouts'])
        write_json(directory/'paging.json', report)


def recipe(path):
    document = yaml.safe_load(Path(path).read_text())
    if isinstance(document, dict) and 'tracking' in document:
        config = load_config(path)
        memory = config['tracking']['sam2'].get('memory_overrides')
        if not memory:
            raise ValueError('Dedicated study config must specify memory_overrides')
        return Path(path).stem, config, memory
    if not isinstance(document, dict) or set(document) != {'name', 'base_config', 'memory'}:
        raise ValueError('Dedicated config requires name, base_config and memory')
    if not re.fullmatch('[a-z][a-z0-9_]*', document['name']):
        raise ValueError('Invalid experiment name')
    validate_memory(document['memory'])
    base = (Path(path).resolve().parent/document['base_config']).resolve()
    return document['name'], load_config(base), document['memory']


def run(args):
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0':
        raise ValueError('Set PYTORCH_ENABLE_MPS_FALLBACK=0 before Python starts')
    if args.config:
        label, config, memory = recipe(args.config)
    else:
        label = args.variant or 'baseline'
        config, memory = load_config('configs/lunch_sam2_study.yaml'), OVERRIDES[label].copy()
    if args.objects != 4 and (label != 'baseline' or args.segment != 'primary'):
        raise ValueError('Object-count diagnostics use the primary baseline only')
    if not 16 <= args.frames <= 120:
        raise ValueError('This bounded experiment permits only 16–120 existing frames')
    if args.objects != 4:
        label = f'scaling_{args.objects}'
    elif args.scaling:
        label = 'scaling_4'
    if args.profile_memory:
        label += '_memory_profile'
    directory = args.output/label/args.segment
    if (directory/'summary.json').exists():
        existing = json.loads((directory/'summary.json').read_text())
        requested = existing['tracking']['memory_experiment']['requested']
        if (requested['memory'] != memory or requested['objects'] != args.objects
                or requested['profile_memory'] != args.profile_memory or existing['processed_frames'] != args.frames):
            raise ValueError('Existing measurement uses different settings; choose a new --output directory')
        print('Existing measurement retained; no inference:', directory)
        return existing
    directory.mkdir(parents=True, exist_ok=True)
    config['tracking']['sam2']['checkpoint'] = str(resolve_checkpoint(config))
    config['tracking']['memory_experiment'] = {'memory': memory, 'objects': args.objects,
        'profile_memory': args.profile_memory, 'adapter_sha256': file_hash(Path('src/sam2_memory_experiments.py'))}
    def factory(config, source, device):
        return ConfiguredTracker(config, source, device, sam_factory=MemoryExperimentTracker)
    def subset(*a, **kw):
        components, mapping = load_initial_masks(*a, **kw)
        return components[:args.objects], mapping[:args.objects]
    start = 0 if args.segment == 'primary' else 740
    with observe_memory(directory), patch('src.continuous_tracking.load_initial_masks', subset):
        report = run_continuous_tracking(config, INITIAL if start == 0 else None, directory,
            max_frames=args.frames, tracker_factory=factory, start_frame=start,
            initial_state_from=CACHED if start else None)
    assert report['tracking']['device'] == 'mps' and report['tracking']['fallback_reason'] is None
    assert report['processed_frames'] == args.frames and report['resolution'] == [360, 640]
    assert report['performance']['inference_benchmark_valid']
    report['memory_optimization'] = {'variant': label, 'segment': args.segment,
        'actual_checkpoint_sha256': file_hash(Path(report['tracking']['checkpoint'])),
        'timing_scope': 'Synchronized memory diagnostic' if args.profile_memory else 'Normal tracker timing; passive memory-shape audit only',
        'paging': json.loads((directory/'paging.json').read_text())}
    write_json(directory/'summary.json', report)
    print(json.dumps({'variant': label, 'segment': args.segment, 'performance': report['performance'],
        'memory': report['tracking']['memory_experiment'], 'paging': report['memory_optimization']['paging']}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--variant', choices=OVERRIDES)
    choice.add_argument('--config', type=Path, help='Dedicated experimental config, leaving production defaults unchanged')
    parser.add_argument('--segment', choices=['primary', 'difficult'], default='primary')
    parser.add_argument('--objects', type=int, choices=[1, 2, 4], default=4)
    parser.add_argument('--frames', type=int, default=120)
    parser.add_argument('--scaling', action='store_true', help='Label a short object-scaling diagnostic')
    parser.add_argument('--profile-memory', action='store_true', help='Separate diagnostic only; synchronizes the temporal module after frame 15')
    parser.add_argument('--output', type=Path, default=ROOT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    run(args)


if __name__ == '__main__':
    main()
