"""Download pinned live-study assets, or check an installation without a camera."""
import argparse
import hashlib
from importlib import metadata
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
CUTIE_URL = 'https://github.com/hkchengrex/Cutie.git'
WEIGHTS_URL = 'https://github.com/hkchengrex/Cutie/releases/download/v1.0/cutie-small-mega.pth'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def git(source, *args):
    return subprocess.check_output(['git', '-C', str(source), *args], text=True).strip()


def check_source(source, commit):
    if not (source / '.git').exists():
        raise ValueError(f'Missing CUTIE checkout: {source}. Run ./scripts/setup_study.sh')
    if git(source, 'rev-parse', 'HEAD') != commit:
        raise ValueError('CUTIE source commit differs from the validated version; existing files were preserved')
    if git(source, 'diff', '--name-only', 'HEAD'):
        raise ValueError('CUTIE source has modified tracked files; existing files were preserved')


def ensure_source(source, commit):
    if source.exists():
        check_source(source, commit)
        return
    source.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='cutie-source-', dir=source.parent))
    try:
        subprocess.run(['git', 'init', '-q', str(temporary)], check=True)
        subprocess.run(['git', '-C', str(temporary), 'remote', 'add', 'origin', CUTIE_URL], check=True)
        subprocess.run(['git', '-C', str(temporary), 'fetch', '--depth', '1', 'origin', commit], check=True)
        subprocess.run(['git', '-C', str(temporary), 'checkout', '-q', '--detach', 'FETCH_HEAD'], check=True)
        check_source(temporary, commit)
        temporary.rename(source)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def ensure_weights(path, expected):
    if path.exists():
        if sha256(path) != expected:
            raise ValueError(f'CUTIE checkpoint checksum mismatch: {path}. Existing file was preserved')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix='cutie-weights-', suffix='.partial', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, 'wb') as output, urlopen(WEIGHTS_URL, timeout=60) as response:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if sha256(temporary) != expected:
            raise ValueError('Downloaded CUTIE checkpoint failed SHA256 verification')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def pinned_packages(path):
    pins = {}
    for line in path.read_text().splitlines():
        line = line.split('#', 1)[0].strip()
        if line.startswith('-r '):
            pins.update(pinned_packages(path.parent / line[3:].strip()))
        elif '==' in line:
            name, version = line.split('==', 1)
            pins[name] = version
    return pins


def check_environment():
    if platform.system() != 'Darwin' or platform.machine() != 'arm64':
        raise ValueError('Live study requires native Apple Silicon macOS; use the --demo launcher elsewhere')
    if sys.version_info[:2] != (3, 12):
        raise ValueError('Use Python 3.12 for the validated live-study environment')
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0':
        raise ValueError('Set PYTORCH_ENABLE_MPS_FALLBACK=0 before starting Python')
    for package, expected in pinned_packages(ROOT / 'requirements-live.txt').items():
        try:
            actual = metadata.version(package)
        except metadata.PackageNotFoundError as exc:
            raise ValueError(f'Missing {package}; run ./scripts/setup_study.sh') from exc
        if actual != expected:
            raise ValueError(f'{package} is {actual}, expected {expected}; run ./scripts/setup_study.sh')
    import torch
    if not torch.backends.mps.is_available():
        raise ValueError('PyTorch cannot access MPS. Use a native arm64 Python session with GPU access')


def recognition_models(config, *, download):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoProcessor, Sam2Processor
    for role, processor in (('detector', AutoProcessor), ('segmenter', Sam2Processor)):
        model, revision = config[role], config[f'{role}_revision']
        print(f'{"Preparing" if download else "Checking"} {model} @ {revision[:12]}', flush=True)
        directory = Path(snapshot_download(repo_id=model, revision=revision, cache_dir=config['cache_dir'],
            local_files_only=not download, allow_patterns=['*.json', '*.txt', '*.safetensors']))
        # Read local processor/tokenizer files and the weight header without ML inference.
        processor.from_pretrained(model, revision=revision, cache_dir=config['cache_dir'], local_files_only=True)
        weights = list(directory.glob('*.safetensors'))
        if not weights:
            raise ValueError(f'Missing {role} weights; rerun ./scripts/setup_study.sh')
        for weight in weights:
            with safe_open(weight, framework='pt', device='cpu') as archive:
                if not list(archive.keys()):
                    raise ValueError(f'Empty model weights: {weight}')


def smoke_test(config):
    """Two synthetic frames through the actual adapter; no camera or recognizer."""
    import numpy as np
    from src.live_cutie import LiveCutieTracker
    from src.models import FoodComponent, Frame
    image = np.full((288, 384, 3), 100, dtype=np.uint8)
    components = []
    for number, (x, y) in enumerate(((24, 24), (216, 24), (24, 168), (216, 168)), 1):
        mask = np.zeros(image.shape[:2], dtype=bool)
        mask[y:y+72, x:x+120] = True
        components.append(FoodComponent(f'component_{number:02d}', f'test_region_{number}', mask))
    tracker = LiveCutieTracker(config, None)
    try:
        tracker.initialize(Frame(image, 0, 0.), components)
        result = tracker.update(Frame(image.copy(), 1, 1.))
        if {c.component_id for c in result} != {c.component_id for c in components}:
            raise ValueError('CUTIE smoke test changed the object-ID set')
        print('CUTIE smoke test passed: two synthetic frames, four IDs, actual MPS inference', flush=True)
    finally:
        tracker.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Offline preflight only; no downloads or camera access')
    parser.add_argument('--smoke-test', action='store_true', help='Also run two synthetic frames through CUTIE on MPS')
    parser.add_argument('--camera-config', type=Path, default=ROOT/'configs/live_camera.yaml')
    parser.add_argument('--initialization-config', type=Path, default=ROOT/'configs/food_initialization.yaml')
    args = parser.parse_args(argv)
    try:
        check_environment()
        from src.config import load_config
        from src.live_cutie import load_live_config
        config = load_live_config(args.camera_config)
        cutie = config['cutie']
        source, checkpoint = Path(cutie['source']), Path(cutie['checkpoint'])
        if not args.check:
            print('Preparing pinned CUTIE source and checkpoint (reuses matching files)', flush=True)
            ensure_source(source, cutie['source_commit'])
            ensure_weights(checkpoint, cutie['checkpoint_sha256'])
            # The existing adapter accepts this optional isolated dependency directory.
            Path(cutie['dependencies']).mkdir(parents=True, exist_ok=True)
        check_source(source, cutie['source_commit'])
        if not checkpoint.is_file() or sha256(checkpoint) != cutie['checkpoint_sha256']:
            raise ValueError('Missing or mismatched CUTIE checkpoint; run ./scripts/setup_study.sh')
        sys.path.insert(0, str(source))
        from cutie.model.cutie import CUTIE  # noqa: F401 -- verify actual upstream imports
        from cutie.inference.inference_core import InferenceCore  # noqa: F401
        recognition_models(load_config(args.initialization_config)['model'], download=not args.check)
        if args.smoke_test:
            smoke_test(config)
        print('Live-study preflight passed. No camera or study server was opened.', flush=True)
        return 0
    except (OSError, ValueError, ImportError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'Study setup failed: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
