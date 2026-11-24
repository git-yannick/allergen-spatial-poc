import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from benchmarks.prepare_cutie_cross_video import b10_roi
from benchmarks.validate_cutie_cross_video import ORIGINAL_CHANNELS,reviewed_setup,validation_channels
from src import cutie_tracking_experiment
from src.benchmarking.common import file_hash
from src.models import FoodComponent
from src.tracking_roi import FixedTrackingROI


@pytest.mark.parametrize('count',[3,4,5,6])
def test_input_cardinality_preserves_full_disconnected_masks_and_order(count):
    rows=[]
    for i in range(count):
        mask=np.zeros((40,50),bool);mask[5:8,i*5:i*5+3]=True;mask[30:33,i*5:i*5+3]=True
        rows.append(FoodComponent(f'component_{i+1:02d}',f'food_{i+1}',mask))
    ordered,channels=validation_channels(list(reversed(rows)))
    assert [c.component_id for c in ordered]==[c.component_id for c in rows]
    assert channels.dtype==np.float32 and np.array_equal(channels,np.stack([c.mask for c in rows]))
    if count==4:
        old_order,old_channels=ORIGINAL_CHANNELS(list(reversed(rows)))
        assert np.array_equal(channels,old_channels)
        assert [c.component_id for c in old_order]==[c.component_id for c in ordered]
    else:
        with patch.object(cutie_tracking_experiment,'full_mask_channels',validation_channels):
            assert cutie_tracking_experiment.full_mask_channels(rows)[1].shape[0]==count
        assert cutie_tracking_experiment.full_mask_channels is ORIGINAL_CHANNELS
        with pytest.raises(ValueError):ORIGINAL_CHANNELS(rows)


def test_fixed_b10_policy_transfers_to_landscape_portrait_and_full_frame():
    cases=[([96,0,448,360],(360,640),[51,0,538,360]),
           ([0,96,360,368],(640,360),[0,48,360,464]),
           ([0,128,360,448],(640,360),[0,80,360,544]),
           ([0,0,360,640],(640,360),[0,0,360,640])]
    for workspace,shape,expected in cases:
        settings=b10_roi(workspace,shape)
        assert [settings[k] for k in ['x','y','width','height']]==expected
        roi=FixedTrackingROI.from_config(settings,shape)
        local=np.ones((6,*roi.local_shape),bool)
        assert roi.mask_to_full(local).shape==(6,*shape)
        assert np.array_equal(roi.mask_to_local(roi.mask_to_full(local)),local)


def test_pending_researcher_review_prevents_tracking(tmp_path):
    setup=tmp_path/'IMG_3032/setup';setup.mkdir(parents=True)
    (setup/'review.json').write_text(json.dumps({'accepted':False}))
    with pytest.raises(ValueError,match='Researcher initialization review pending'):
        reviewed_setup(tmp_path,'IMG_3032',{'objects':3})


def test_approved_masks_cannot_change_after_review(tmp_path):
    setup=tmp_path/'IMG_3032/setup';masks=setup/'proposals';masks.mkdir(parents=True)
    cv2.imwrite(str(setup/'initial_frame.png'),np.zeros((40,50,3),np.uint8))
    for i in range(3):cv2.imwrite(str(masks/f'instance_{i:03d}.png'),np.ones((40,50),np.uint8)*255)
    case={'objects':3,'base_workspace_xywh':[0,0,50,40]}
    inspection={'source_sha256':'source-hash','tracking_wh':[50,40]}
    review={'accepted':True,'researcher_confirmation':'Test fixture explicit approval',
        'source_video_sha256':'source-hash','initialization_rgb_sha256':file_hash(setup/'initial_frame.png'),
        'roi':b10_roi(case['base_workspace_xywh'],(40,50)),
        'reviewed_mask_sha256':{p.name:file_hash(p) for p in masks.glob('*.png')}}
    (setup/'review.json').write_text(json.dumps(review));(setup/'inspection.json').write_text(json.dumps(inspection))
    reviewed_setup(tmp_path,'IMG_3032',case)
    cv2.imwrite(str(masks/'instance_001.png'),np.zeros((40,50),np.uint8))
    with pytest.raises(ValueError,match='Masks changed since researcher review'):reviewed_setup(tmp_path,'IMG_3032',case)
