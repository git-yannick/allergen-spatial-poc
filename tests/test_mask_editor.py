from src.mask_editor import MaskEditor
from tests.test_ui import make_app
from copy import deepcopy
import json

import cv2
import numpy as np
import pytest

from src.data_logger import TrialLogger
from src.models import FoodComponent


def subtraction_fixture(tmp_path):
    mask=np.zeros((50,80),bool);mask[5:20,5:25]=True;mask[30:40,50:65]=True
    other=np.zeros_like(mask);other[25:45,45:70]=True
    components=[FoodComponent('component_01','rice',mask),FoodComponent('component_02','tofu',other)]
    logger=TrialLogger(tmp_path,{})
    editor=MaskEditor(components);editor.begin('subtract','component_01','rice',components)
    return editor,components,logger


def test_subtract_extra_region_preserves_other_food_even_when_overlapping(tmp_path):
    editor,components,logger=subtraction_fixture(tmp_path);other=components[1].mask.copy()
    editor.vertices=[(48,28),(67,28),(67,42),(48,42)]
    assert editor.commit(components,(50,80),logger,3)=='component_01'
    expected=np.zeros((50,80),bool);expected[5:20,5:25]=True
    assert np.array_equal(components[0].mask,expected) and np.array_equal(components[1].mask,other)
    assert [c.label for c in components]==['rice','tofu'] and not editor.active
    event=[json.loads(row) for row in (logger.path/'events.jsonl').read_text().splitlines() if json.loads(row)['event']=='mask_corrected'][0]
    assert event['operation']=='subtract' and event['component_id']=='component_01' and event['frame_index']==3
    saved=logger.state['component_snapshots'][-1]['components'][0]['mask_reference']
    assert np.array_equal(cv2.imread(str(logger.path/saved),cv2.IMREAD_GRAYSCALE)>0,expected)


def test_subtract_trims_connected_region_without_replacing_remaining_pixels(tmp_path):
    editor,components,logger=subtraction_fixture(tmp_path);before=components[0].mask.copy()
    editor.vertices=[(15,3),(30,3),(30,23),(15,23)]
    editor.commit(components,(50,80),logger,3)
    expected=before.copy();expected[3:24,15:31]=False
    assert np.array_equal(components[0].mask,expected) and components[0].mask[35,55]


def test_subtract_all_regions_keeps_empty_semantic_food_for_redraw(tmp_path):
    editor,components,logger=subtraction_fixture(tmp_path)
    editor.vertices=[(0,0),(79,0),(79,49),(0,49)];editor.commit(components,(50,80),logger,3)
    assert len(components)==2 and not components[0].area
    assert components[0].component_id=='component_01' and components[0].label=='rice'
    assert components[0].mask.dtype==bool and components[0].mask.shape==(50,80)


def test_cancel_subtraction_and_invalid_polygon_leave_original_masks_intact(tmp_path):
    editor,components,logger=subtraction_fixture(tmp_path);before=[c.mask.copy() for c in components]
    editor.vertices=[(1,1),(70,40)]
    with pytest.raises(ValueError,match='three vertices'):editor.commit(components,(50,80),logger,3)
    editor.cancel()
    assert all(np.array_equal(c.mask,m) for c,m in zip(components,before))
    assert not logger.state['component_snapshots']


def test_nonoverlapping_removal_is_rejected_without_mutation_or_logging(tmp_path):
    editor,components,logger=subtraction_fixture(tmp_path);before=deepcopy(components[0].__dict__)
    editor.vertices=[(30,1),(40,1),(40,10),(30,10)]
    with pytest.raises(ValueError,match='does not overlap'):editor.commit(components,(50,80),logger,3)
    assert editor.active and np.array_equal(components[0].mask,before.pop('mask'))
    assert {k:v for k,v in components[0].__dict__.items() if k!='mask'}==before
    assert not logger.state['component_snapshots']


def test_manual_replace_append_reject_and_id_retention(tmp_path):
    app = make_app(tmp_path)
    original_id = app.components[0].component_id
    app.handle_key(ord("c"))
    app.editor.vertices = [(10, 10), (30, 10), (30, 30), (10, 30)]
    app.handle_key(13)
    assert app.components[0].component_id == original_id
    assert app.components[0].mask[20, 20] and not app.components[0].mask[170, 190]
    app.handle_key(ord("b"))
    app.editor.vertices = [(100, 100), (120, 100), (120, 120)]
    app.handle_key(13)
    assert app.components[0].mask[105, 110] and app.components[0].mask[20, 20]
    app.handle_key(ord("n"))
    app.editor.vertices = [(200, 200), (210, 200), (210, 210)]
    app.handle_key(13)
    deleted_id = app.selected_id
    app.handle_key(ord("d"))
    app.handle_key(ord("n"))
    app.editor.vertices = [(200, 200), (210, 200), (210, 210)]
    app.handle_key(13)
    assert app.selected_id != deleted_id
    app.close()


def test_reinitialization_does_not_rewrite_sample_association(tmp_path):
    app = make_app(tmp_path)
    app.handle_key(ord("a"))
    app.position.set_position(190, 170)
    app.handle_key(32)
    event = app.sampler.pending
    app.seek(5)
    app.handle_key(ord("e"))
    app.handle_key(ord("c"))
    app.editor.vertices = [(1, 1), (10, 1), (10, 10)]
    app.handle_key(13)
    app.handle_key(ord("a"))
    app.handle_key(13)
    assert (event.x, event.y, event.food_component_id) == (190, 170, "component_01")
    assert event.status == "completed"
    app.close()
