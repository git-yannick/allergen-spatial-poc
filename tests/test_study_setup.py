"""Fresh-machine setup preserves existing assets and publishes verified downloads."""
from io import BytesIO
from pathlib import Path
import subprocess

import pytest

from tools import setup_study
from tools.check_docs import broken_links


def test_checkpoint_mismatch_preserves_existing_file(tmp_path, monkeypatch):
    checkpoint = tmp_path/'existing.pth'
    checkpoint.write_bytes(b'researcher-owned-checkpoint')
    monkeypatch.setattr(setup_study, 'urlopen', lambda *a, **k: pytest.fail('Must not download over an existing file'))
    with pytest.raises(ValueError, match='preserved'):
        setup_study.ensure_weights(checkpoint, 'wrong-hash')
    assert checkpoint.read_bytes() == b'researcher-owned-checkpoint'


def test_bad_download_never_publishes_checkpoint(tmp_path, monkeypatch):
    checkpoint = tmp_path/'weights/model.pth'
    monkeypatch.setattr(setup_study, 'urlopen', lambda *a, **k: BytesIO(b'wrong-download'))
    with pytest.raises(ValueError, match='SHA256'):
        setup_study.ensure_weights(checkpoint, 'expected-hash')
    assert not checkpoint.exists()
    assert list(checkpoint.parent.iterdir()) == []


def test_verified_download_is_reused_offline(tmp_path, monkeypatch):
    payload = b'checkpoint-bytes'
    expected = setup_study.hashlib.sha256(payload).hexdigest()
    checkpoint = tmp_path/'model.pth'
    calls = []
    def download(*args, **kwargs):
        calls.append(args)
        return BytesIO(payload)
    monkeypatch.setattr(setup_study, 'urlopen', download)
    setup_study.ensure_weights(checkpoint, expected)
    setup_study.ensure_weights(checkpoint, expected)
    assert len(calls) == 1 and checkpoint.read_bytes() == payload


def test_pinned_source_checkout_and_local_edits(tmp_path, monkeypatch):
    upstream = tmp_path/'upstream'
    upstream.mkdir()
    subprocess.run(['git', 'init', '-q', str(upstream)], check=True)
    (upstream/'source.py').write_text('original = True\n')
    subprocess.run(['git', '-C', str(upstream), 'add', 'source.py'], check=True)
    subprocess.run(['git', '-C', str(upstream), '-c', 'user.name=Setup Test', '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'fixture'], check=True)
    commit = setup_study.git(upstream, 'rev-parse', 'HEAD')
    monkeypatch.setattr(setup_study, 'CUTIE_URL', str(upstream))
    source = tmp_path/'cache/source'
    setup_study.ensure_source(source, commit)
    setup_study.ensure_source(source, commit)
    (source/'source.py').write_text('researcher_edit = True\n')
    with pytest.raises(ValueError, match='modified'):
        setup_study.ensure_source(source, commit)
    assert (source/'source.py').read_text() == 'researcher_edit = True\n'


def test_live_initialization_does_not_require_private_video():
    from src.config import load_config
    from src.experiment import load_study
    study = load_study('configs/study_live_meal.yaml')
    config = load_config(study['scenarios']['meal_01']['initialization_config'])
    assert config['video'] is None
    assert config['model']['local_files_only'] is True


def test_documentation_file_links():
    assert broken_links() == []
