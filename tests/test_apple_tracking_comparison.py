import json
from pathlib import Path

import numpy as np
import pytest

from src.models import FoodComponent
from src.apple_tracking_backends import mask_prompts,profile_provider_counts
from tools import compare_apple_tracking as comparison


def test_points_and_boxes_are_deterministic_from_reviewed_masks():
    mask=np.zeros((50,60),bool);mask[5:25,10:35]=True;mask[35:45,45:55]=True
    component=FoodComponent('component_02','broccoli',mask)
    first=mask_prompts([component]);second=mask_prompts([component.copy()])
    assert first==second
    x,y=first[0]['point'];assert mask[y,x]
    assert first[0]['box']==[10,5,55,45]
    assert np.array_equal(component.mask,mask)
    with pytest.raises(ValueError):mask_prompts([FoodComponent('empty','rice',np.zeros((10,10),bool))])


def test_baseline_reuse_preserves_original_measurement_and_labels_cache(tmp_path,monkeypatch):
    old=tmp_path/'old/primary/sam2_mps';old.mkdir(parents=True)
    record={'performance':{'effective_tracking_fps':1.38,'tracking_active_seconds':86.7},'rendering':{'video':'old.mp4'}}
    (old/'summary.json').write_text(json.dumps(record));(old/'tracking.mp4').write_bytes(b'fixture')
    original=(old/'summary.json').read_bytes()
    monkeypatch.setattr(comparison,'REFERENCE',tmp_path/'old')
    result=comparison.baseline('primary',tmp_path/'new')
    assert result['performance']==record['performance']
    assert result['benchmark_reuse']['cached_outputs'] and not result['benchmark_reuse']['new_inference']
    assert not result['new_tracking_inference_run'] and result['current_run_tracking_seconds']==0
    assert (old/'summary.json').read_bytes()==original


def test_provider_profile_is_counted_across_chunks_without_loading_entire_trace(tmp_path):
    data=[{'args':{'provider':'CPUExecutionProvider'},'name':'x'*70000},
          {'args':{'provider':'CoreMLExecutionProvider'}},{'args':{'provider':'CPUExecutionProvider'}},{'args':{}}]
    path=tmp_path/'profile.json';path.write_text(json.dumps(data))
    assert profile_provider_counts(path)=={'CPUExecutionProvider':2,'CoreMLExecutionProvider':1}


def test_coreml_ignores_old_skip_and_dispatches_only_native_factory(tmp_path,monkeypatch):
    from src import coreml_tracking_backend
    monkeypatch.chdir(tmp_path)
    cache=tmp_path/'.cache/apple_tracking_eval';cache.mkdir(parents=True)
    (cache/'models.json').write_text(json.dumps({'edgetam_coreml':{'revision':'pinned'}}))
    source=tmp_path/'src';source.mkdir()
    for name in ('apple_tracking_backends.py','coreml_tracking_backend.py'):
        (source/name).write_text('fixture')
    directory=tmp_path/'primary/edgetam_coreml';directory.mkdir(parents=True)
    status={'status':'not_run_early_stop','new_inference':False}
    (directory/'status.json').write_text(json.dumps(status))
    factory=object();calls=[]
    monkeypatch.setattr(coreml_tracking_backend,'EdgeTAMCoreML',factory)
    monkeypatch.setattr(comparison,'load_config',lambda _: {'tracking':{}})
    def fake_run(config,*args,**kwargs):
        calls.append((config,kwargs))
        return {'performance':{},'tracking':{}}
    monkeypatch.setattr(comparison,'run_continuous_tracking',fake_run)
    comparison.run('edgetam_coreml','primary',tmp_path)
    assert len(calls)==1 and calls[0][1]['tracker_factory'] is factory
    assert calls[0][0]['tracking']['backend']=='edgetam_coreml'
    assert not (directory/'status.json').exists()
    assert json.loads((directory/'superseded_early_stop.json').read_text())==status
    assert not (directory/'tracking.mp4').exists()
