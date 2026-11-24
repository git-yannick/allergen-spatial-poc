from copy import deepcopy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from src.models import FoodComponent
from src.experimental_tracking import PreparedTrackingSource
from tools.compare_lightweight_tracking import stability,SEGMENTS


def test_consistency_diagnostics_do_not_confuse_id_presence_with_mask_survival():
    mask=np.zeros((30,40),bool);mask[5:15,8:20]=True
    a=FoodComponent('component_01','rice',mask)
    b=FoodComponent('component_02','tofu',np.roll(mask,5,axis=1))
    moved=a.copy();moved.mask=np.roll(mask,3,axis=1)
    rows,summary=stability({0:[a,b],1:[moved,b],2:[b]})
    assert summary['component_01']['empty_frames']==1
    assert summary['component_01']['missing_id_frames']==1
    assert summary['component_02']['max_overlap_fraction']>0
    row=next(r for r in rows if r['frame_index']==1 and r['component_id']=='component_01')
    assert row['centroid_step_px']==3 and 0<row['adjacent_mask_iou']<1
    assert not any(r['id_label_changed'] for r in rows)


def test_static_wrong_mask_can_score_perfect_consistency():
    c=FoodComponent('component_01','rice',np.ones((20,20),bool))
    _,summary=stability({0:[c],1:[c.copy()]})
    assert summary['component_01']['mean_adjacent_mask_iou']==1
    assert 'accuracy' not in summary['component_01']


def test_empty_regions_serialize_without_nan():
    c=FoodComponent('component_01','rice',np.zeros((10,10),bool))
    _,summary=stability({0:[c],1:[c.copy()]})
    assert summary['component_01']['mean_centroid_step_px'] is None
    json.dumps(summary,allow_nan=False)


def test_lossless_source_retains_native_reference_and_absolute_time(tmp_path):
    image=np.full((640,360,3),111,'uint8');native=np.full((960,540,3),112,'uint8')
    (tmp_path/'frames').mkdir();cv2.imwrite(str(tmp_path/'frames/000000.png'),image)
    cv2.imwrite(str(tmp_path/'native_first.png'),native)
    (tmp_path/'input.json').write_text(json.dumps({'fps':30,'start_frame':740,'native_shape':[960,540]}))
    class Source(PreparedTrackingSource):input_directory=tmp_path
    source=Source(tmp_path/'original.mp4',30,740,120,640)
    assert np.array_equal(source.read(0).image,image)
    assert source.read(0).timestamp==740/30 and source.frame_count==120
    assert np.array_equal(source.native_frame(0).image,native)
    assert source.scale_mask(np.ones((960,540),bool)).shape==(640,360)
    assert SEGMENTS=={'primary':0,'difficult':740}
