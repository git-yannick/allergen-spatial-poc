from dataclasses import asdict
from types import SimpleNamespace
import json

import numpy as np
import pytest

from src.tracking_roi import FixedTrackingROI
from src.models import ChangeRegion,FoodComponent,Frame,SampleEvent
from src.sampling import component_at
from src.experiment_presentation import current_markers
from src.change_detection import RGBChangeDetector
from src.config import DEFAULTS


def test_disabled_and_invalid_geometry():
    assert FixedTrackingROI.from_config(None,(80,100)) is None
    assert FixedTrackingROI.from_config({'enabled':False},(80,100)) is None
    for values in [(-1,0,20,20),(0,0,0,20),(80,0,30,20),(0,70,20,20),(True,0,20,20)]:
        with pytest.raises(ValueError):FixedTrackingROI(*values,(80,100))


def test_point_box_and_mask_roundtrips_without_resampling():
    roi=FixedTrackingROI(11,17,60,40,(80,100))
    for point in [(0,0),(59,39),(20,15),(-1,-1),(60,40)]:
        assert roi.point_to_local(roi.point_to_full(point))==point
    for box in [[0,0,60,40],[2,3,19,33]]:
        assert roi.box_to_local(roi.box_to_full(box))==box
    rng=np.random.default_rng(91)
    local=rng.integers(0,2,(4,40,60),dtype=np.uint8).astype(bool)
    full=roi.mask_to_full(local)
    assert full.shape==(4,80,100) and np.array_equal(roi.mask_to_local(full),local)
    assert np.array_equal(roi.mask_to_full(roi.mask_to_local(full)),full)
    image=np.arange(80*100*3,dtype=np.uint16).reshape(80,100,3)
    assert np.array_equal(roi.crop_image(image),image[17:57,11:71])
    assert np.shares_memory(roi.crop_image(image),image)


def test_sample_event_roundtrip_preserves_history_and_geometry():
    roi=FixedTrackingROI(11,17,60,40,(80,100))
    event=SampleEvent(3,1.,20,31,32,'component_01','rice','NEGATIVE',
        status='completed',after_frame_index=21,coordinate_frame='after_tracking_view',
        normalized_frame_xy=[31/100,32/80],component_reference_bbox=[21,27,51,47],
        component_relative_xy=[1/3,1/4],change_region=ChangeRegion('component_01','rice',31.,32.,[29,30,34,35],25,.1,.2),
        comparison_metadata={'referenced_full_frame_point':[31,32]},after_mask_reference='full_mask.png')
    local=roi.sample_to_local(event)
    assert (local.x,local.y)==(20,15)
    assert local.component_reference_bbox==[10,10,40,30]
    restored=roi.sample_to_full(local)
    assert asdict(restored)==asdict(event)
    assert restored.to_dict()['sample_x']==31 and restored.to_dict()['sample_y']==32
    assert json.loads(json.dumps(restored.to_dict()))['coordinate_frame']=='after_tracking_view'
    with pytest.raises(ValueError):roi.sample_to_full(event)
    with pytest.raises(ValueError):roi.sample_to_local(local)
    empty=SampleEvent(4,1.,20,None,None,'UNKNOWN','UNKNOWN',None)
    assert asdict(roi.sample_to_full(roi.sample_to_local(empty)))==asdict(empty)


def test_full_masks_drive_existing_sampling_and_spatial_history():
    roi=FixedTrackingROI(11,17,60,40,(80,100))
    local=np.zeros((40,60),bool);local[10:30,10:40]=True
    component=FoodComponent('component_01','rice',roi.mask_to_full(local),tracking_status='TRACKING')
    assert component.bbox==[21,27,51,47]
    assert component_at([component],31,32)[0] is component
    event=SampleEvent(1,0.,0,31,32,'component_01','rice','NEGATIVE',status='completed',after_frame_index=1,
        component_relative_xy=[1/3,1/4],component_reference_bbox=component.bbox,coordinate_frame='after_tracking_view')
    event=roi.sample_to_full(roi.sample_to_local(event))
    runtime=SimpleNamespace(components=[component],frame=Frame(np.zeros((80,100,3),np.uint8),1,1.),sampler=SimpleNamespace(samples=[event]))
    session=SimpleNamespace(trial=SimpleNamespace(condition='B'),runtime=runtime)
    assert current_markers(session)[0]['point']==[31,32]
    runtime.frame.index=2
    assert current_markers(session)[0]['point']==[31,32]


def test_before_after_difference_stays_in_full_coordinates():
    roi=FixedTrackingROI(11,17,60,40,(80,100))
    local=np.zeros((40,60),bool);local[10:30,10:40]=True
    mask=roi.mask_to_full(local)
    before=np.zeros((80,100,3),np.uint8);after=before.copy();after[30:35,29:34]=200
    config={**DEFAULTS['change_detection'],'align':False,'margin_pixels':0,'blur_kernel':1,'min_region_area':2,'threshold':.01}
    result=RGBChangeDetector(config).compare(before,after,mask,mask)
    assert result.detected and result.mask.shape==(80,100)
    assert np.array_equal(np.argwhere(result.mask).min(0),[30,29])
    assert np.array_equal(np.argwhere(result.mask).max(0),[34,33])


def test_optional_cutie_cli_roi_and_cache_validation(tmp_path,monkeypatch):
    from tools.benchmark_cutie import load_roi,run
    import yaml
    monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK','0')
    path=tmp_path/'roi.yaml';path.write_text(yaml.safe_dump({'roi':{'enabled':True,'x':0,'y':80,'width':360,'height':400}}))
    assert load_roi(path)['height']==400
    assert load_roi(None) is None
    output=tmp_path/'cutie_small/primary';output.mkdir(parents=True)
    (output/'summary.json').write_text(json.dumps({'tracking':{'roi':load_roi(path)}}))
    with pytest.raises(ValueError,match='different ROI'):run('primary',tmp_path)
    assert run('primary',tmp_path,roi_config=path)['tracking']['roi']['enabled']
    path.write_text('enabled: true\nx: 0\ny: 0\nwidth: 0.5\nheight: 100\n')
    with pytest.raises(ValueError,match='integer'):load_roi(path)


def test_roi_setup_rejects_clipped_initial_mask_before_loading_model():
    from src.cutie_tracking_experiment import CutieSmallTracker
    config={'tracking':{'cutie_experiment':{'roi':{'enabled':True,'x':11,'y':17,'width':60,'height':40}}}}
    tracker=CutieSmallTracker(config,SimpleNamespace(), 'mps')
    mask=np.zeros((80,100),bool);mask[2:5,2:5]=True
    with pytest.raises(ValueError,match='clips a reviewed'):
        tracker.initialize(Frame(np.zeros((80,100,3),np.uint8),0,0.),[FoodComponent('component_01','rice',mask)])
    assert tracker.model is None and tracker.processor is None
