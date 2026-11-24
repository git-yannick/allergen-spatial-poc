"""CPU-only coordinate audit. No model inference and no application transforms."""
import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.benchmarking.common import write_json
from src.change_detection import RGBChangeDetector
from src.config import DEFAULTS
from src.experiment_presentation import current_markers
from src.models import ChangeRegion, FoodComponent, Frame, SampleEvent
from src.sampling import component_at
from src.tracking_roi import FixedTrackingROI
from .sweep_cutie_resolution import geometry


@dataclass(frozen=True)
class CoordinateChain:
    roi: FixedTrackingROI
    resized_wh: tuple

    def point(self, point, inverse=False):
        """Pixel centers, matching bilinear align_corners=False; no clipping."""
        scale=np.array(self.resized_wh)/[self.roi.width,self.roi.height]
        if inverse:
            local=(np.asarray(point)+.5)/scale-.5
            return self.roi.point_to_full(local)
        return tuple((np.asarray(self.roi.point_to_local(point))+.5)*scale-.5)

    def box(self, box, inverse=False):
        """Half-open edges have no half-pixel offset."""
        scale=np.tile(np.array(self.resized_wh)/[self.roi.width,self.roi.height],2)
        if inverse:return self.roi.box_to_full(np.asarray(box)/scale)
        return list(np.asarray(self.roi.box_to_local(box))*scale)

    def event_to_model(self,event):
        local=self.roi.sample_to_local(event)
        x,y=self.point((event.x,event.y))
        region=event.change_region
        if region:
            cx,cy=self.point((region.centroid_x,region.centroid_y))
            region=replace(region,centroid_x=cx,centroid_y=cy,bounding_box=self.box(region.bounding_box))
        return replace(local,x=x,y=y,normalized_frame_xy=[x/self.resized_wh[0],y/self.resized_wh[1]],
            coordinate_frame='model_audit:'+event.coordinate_frame,change_region=region,
            component_reference_bbox=self.box(event.component_reference_bbox))

    def event_to_full(self,event):
        x,y=self.point((event.x,event.y),True);region=event.change_region
        height,width=self.roi.full_shape
        if region:
            cx,cy=self.point((region.centroid_x,region.centroid_y),True)
            region=replace(region,centroid_x=cx,centroid_y=cy,bounding_box=self.box(region.bounding_box,True))
        return replace(event,x=x,y=y,normalized_frame_xy=[x/width,y/height],
            coordinate_frame=event.coordinate_frame.removeprefix('model_audit:'),change_region=region,
            component_reference_bbox=self.box(event.component_reference_bbox,True))


def validate():
    import torch
    import torch.nn.functional as F
    roi=FixedTrackingROI(0,48,360,464,(640,360))
    event=SampleEvent(1,0.,0,120,220,'component_01','rice','NEGATIVE',status='completed',after_frame_index=1,
        normalized_frame_xy=[120/360,220/640],component_reference_bbox=[80,180,180,280],
        component_relative_xy=[.4,.4],coordinate_frame='after_tracking_view',after_mask_reference='full_mask.png',
        comparison_metadata={'full_frame_point':[120,220]},
        change_region=ChangeRegion('component_01','rice',120.,220.,[115,215,125,225],100,.1,.2))
    masks=np.zeros((4,640,360),bool)
    for k,(x,y,w,h) in enumerate([(80,180,100,100),(210,180,75,90),(90,330,80,75),(210,340,90,70)]):
        masks[k,y:y+h,x:x+w]=True
    outputs=[]
    for cap in [-1,352,336,320,304,288]:
        geo=geometry(360,464,cap);chain=CoordinateChain(roi,tuple(geo['resized_wh']))
        points=[(0,48),(359,511),(120,220),(-1,47),(360,512)]
        errors=[float(np.max(np.abs(np.array(chain.point(chain.point(p),True))-p))) for p in points]
        boxes=[[0,48,360,512],[80,180,180,280]]
        box_errors=[float(np.max(np.abs(np.array(chain.box(chain.box(b),True))-b))) for b in boxes]
        assert max(errors+box_errors)<1e-10
        restored_event=chain.event_to_full(chain.event_to_model(event))
        assert np.allclose([restored_event.x,restored_event.y],[event.x,event.y],atol=1e-10)
        assert np.allclose(restored_event.component_reference_bbox,event.component_reference_bbox)
        assert np.allclose(restored_event.normalized_frame_xy,event.normalized_frame_xy)
        assert np.allclose(restored_event.change_region.bounding_box,event.change_region.bounding_box)
        assert np.allclose([restored_event.change_region.centroid_x,restored_event.change_region.centroid_y],[120,220])
        for field in ['component_relative_xy','comparison_metadata','after_mask_reference','coordinate_frame']:
            assert getattr(restored_event,field)==getattr(event,field)
        tensor=torch.from_numpy(roi.mask_to_local(masks).astype(np.float32))[None]
        resized=F.interpolate(tensor,size=geo['resized_wh'][::-1],mode='bilinear',align_corners=False)
        w,h=geo['resized_wh'];pw,ph=geo['padded_wh'];dx=pw-w;dy=ph-h
        pad=(dx//2,dx-dx//2,dy//2,dy-dy//2)
        padded=F.pad(resized,pad)
        unpadded=padded[...,pad[2]:pad[2]+h,pad[0]:pad[0]+w]
        assert torch.equal(resized,unpadded)
        probabilities=F.interpolate(unpadded,size=roi.local_shape,mode='bilinear',align_corners=False)
        # Official step restores probabilities BEFORE categorical conversion.
        foreground=probabilities[0].numpy()
        labels=np.concatenate([(1-foreground.max(0))[None],foreground],axis=0).argmax(0)
        restored=roi.mask_to_full(np.stack([labels==k+1 for k in range(4)]))
        assert restored.shape==(4,640,360)
        ious=[float((a&b).sum()/(a|b).sum()) for a,b in zip(masks,restored)]
        assert min(ious)>.98
        component=FoodComponent('component_01','rice',restored[0],tracking_status='TRACKING')
        assert component_at([component],120,220)[0] is component
        runtime=SimpleNamespace(components=[component],frame=Frame(np.zeros((640,360,3),np.uint8),1,1.),
            sampler=SimpleNamespace(samples=[restored_event]))
        session=SimpleNamespace(trial=SimpleNamespace(condition='B'),runtime=runtime)
        for index in [1,2,50]:
            runtime.frame.index=index
            assert np.allclose(current_markers(session)[0]['point'],[120,220])
        before=np.zeros((640,360,3),np.uint8);after=before.copy();after[215:225,115:125]=200
        cfg={**DEFAULTS['change_detection'],'align':False,'margin_pixels':0,'blur_kernel':1,'min_region_area':2,'threshold':.01}
        change=RGBChangeDetector(cfg).compare(before,after,masks[0],restored[0])
        assert change.detected and change.mask.shape==(640,360)
        assert np.array_equal(np.argwhere(change.mask).min(0),[215,115])
        assert np.array_equal(np.argwhere(change.mask).max(0),[224,124])
        outputs.append(dict(max_internal_size=cap,**geo,padding_lrtb=list(pad),
            max_point_error=max(errors),max_box_error=max(box_errors),synthetic_mask_iou=ious,
            sample_event=True,component_relative=True,history_markers=True,change_detection=True,before_after=True,passed=True))
    return dict(passed=True,roi_xywh=[0,48,360,464],roi_half_open_xyxy=[0,48,360,512],output_shape_hw=[640,360],
        cases=outputs,notice='Exact floating point geometry; masks are lossy bilinear probability resampling, not exact categorical roundtrips. Synthetic coordinate tests are not tracking quality validation.',
        runtime='Application SampleEvents/history/change detection always consume restored full-frame masks; model-coordinate event mapping is audit-only.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('results/cutie_roi_resolution/coordinate_validation.json'))
    args=p.parse_args();result=validate();write_json(args.output,result);print('Coordinate validation:',result['passed'],args.output)


if __name__=='__main__':main()
