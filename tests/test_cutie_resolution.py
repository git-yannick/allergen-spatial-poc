import numpy as np

from benchmarks.sweep_cutie_resolution import baseline_info, geometry, manifest
from benchmarks.analyze_cutie_resolution import compare, intervals, regions, merge_relative, anchor_bridge


def test_native_short_side_geometry_and_no_upscale():
    assert geometry(360,640,-1)=={'resized_wh':[360,640],'padded_wh':[368,640]}
    assert geometry(360,640,352)=={'resized_wh':[352,625],'padded_wh':[352,640]}
    assert geometry(360,640,320)=={'resized_wh':[320,568],'padded_wh':[320,576]}
    for size in (384,416,448,480):
        assert geometry(360,640,size)==geometry(360,640,-1)


def test_eligibility_uses_actual_input_not_disabled_sentinel():
    from pathlib import Path
    info=baseline_info(manifest(Path('benchmarks/cutie_resolution.yaml')))
    assert info['exact_max_internal_size']==-1
    assert info['effective_short_side']==360
    assert info['candidates']==[352,320]
    assert info['excluded_no_reduction']==[480,448,416,384]


def test_additional_bridge_proxy_and_event_duration():
    reference=np.zeros((40,60),bool)
    reference[10:20,5:15]=True;reference[10:20,35:45]=True
    labels,parts=regions(reference)
    assert len(parts)==2
    assert not merge_relative(labels,parts,labels,parts)
    connected=reference.copy();connected[14:16,15:35]=True
    current,components=regions(connected)
    assert merge_relative(labels,parts,current,components)
    assert anchor_bridge(current,[labels==i for i in parts])
    assert intervals([False,True,True,False,True],740)==[
        {'start_frame':741,'end_frame':742,'duration_frames':2,'duration_seconds':2/30},
        {'start_frame':744,'end_frame':744,'duration_frames':1,'duration_seconds':1/30}]


def test_divergence_exact_reference_and_disappearance():
    masks=np.zeros((4,32,32),bool)
    for k in range(4):
        y,x=2+16*(k//2),2+16*(k%2)
        masks[k,y:y+8,x:x+8]=True
    packed=np.stack([np.packbits(m.reshape(-1)) for m in masks])
    reference=dict(masks=np.repeat(packed[None],120,axis=0),shape=np.array([32,32]))
    exact=compare(reference,reference)
    assert all(c['mean_iou']==1 and c['worst_iou']==1 and c['mean_centroid_displacement_pixels']==0 for c in exact['components'])
    candidate=dict(masks=reference['masks'].copy(),shape=reference['shape'])
    candidate['masks'][50,1]=0
    result=compare(reference,candidate)
    broccoli=result['components'][1]
    assert broccoli['disappeared_frames']==1 and broccoli['worst_iou']==0
    assert broccoli['cc_difference_frames']==1
