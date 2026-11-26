"""Fixed, translation-only tracking coordinates. No detection or dynamic ROI."""
from dataclasses import dataclass, replace
import math

import numpy as np


def b10_roi(workspace, shape):
    """Frozen B_10 setup policy: 10% per side, clipped, vertical stride-16 expansion.

    This is the held-out validation's original geometry, shared by live setup.
    Coordinates are xywh in the full tracking-view canvas.
    """
    x, y, w, h = workspace
    FixedTrackingROI(x, y, w, h, tuple(shape))  # Validate the base workspace first.
    fh, fw = shape
    left = max(0, math.floor(x-.1*w)); right = min(fw, math.ceil(x+w+.1*w))
    top = max(0, 16*math.floor((y-.1*h)/16)); bottom = min(fh, 16*math.ceil((y+h+.1*h)/16))
    return dict(enabled=True, x=left, y=top, width=right-left, height=bottom-top)


@dataclass(frozen=True)
class FixedTrackingROI:
    x: int
    y: int
    width: int
    height: int
    full_shape: tuple[int, int]

    def __post_init__(self):
        if any(type(v) is not int for v in (self.x,self.y,self.width,self.height)):
            raise ValueError('ROI coordinates/dimensions must be integer frame pixels')
        h,w=self.full_shape
        if self.x<0 or self.y<0 or self.width<=0 or self.height<=0 or self.x+self.width>w or self.y+self.height>h:
            raise ValueError('Fixed ROI must be a nonempty rectangle inside the input frame')

    @classmethod
    def from_config(cls,config,full_shape):
        if not config or not config.get('enabled',False):return None
        return cls(*(config[k] for k in ('x','y','width','height')),tuple(full_shape))

    @property
    def local_shape(self):return self.height,self.width

    def crop_image(self,image):
        if image.shape[:2]!=self.full_shape:raise ValueError('ROI frame geometry changed')
        return image[self.y:self.y+self.height,self.x:self.x+self.width]

    def mask_to_local(self,mask):
        if mask.shape[-2:]!=self.full_shape:raise ValueError('Expected full-frame mask/channels')
        return mask[...,self.y:self.y+self.height,self.x:self.x+self.width]

    def mask_to_full(self,mask):
        if mask.shape[-2:]!=self.local_shape:raise ValueError('Expected ROI-local mask/channels')
        result=np.zeros((*mask.shape[:-2],*self.full_shape),dtype=mask.dtype)
        result[...,self.y:self.y+self.height,self.x:self.x+self.width]=mask
        return result

    def point_to_full(self,point):return point[0]+self.x,point[1]+self.y
    def point_to_local(self,point):return point[0]-self.x,point[1]-self.y

    def box_to_full(self,box):
        return [box[0]+self.x,box[1]+self.y,box[2]+self.x,box[3]+self.y]

    def box_to_local(self,box):
        return [box[0]-self.x,box[1]-self.y,box[2]-self.x,box[3]-self.y]

    def _sample(self,event,to_full):
        """Translate typed event geometry, leaving referenced historical assets intact.

        The tracker already returns full masks, so existing controllers/loggers do
        not need these helpers. They support an explicitly ROI-local input device.
        Arbitrary comparison_metadata retains its original referenced-state frame.
        """
        prefix='roi_local:'
        if to_full and not event.coordinate_frame.startswith(prefix):
            raise ValueError('SampleEvent is not tagged as ROI-local')
        if not to_full and event.coordinate_frame.startswith(prefix):
            raise ValueError('SampleEvent is already ROI-local')
        point=self.point_to_full if to_full else self.point_to_local
        box=self.box_to_full if to_full else self.box_to_local
        x,y=point((event.x,event.y)) if event.x is not None and event.y is not None else (event.x,event.y)
        normalized=event.normalized_frame_xy
        if normalized is not None and x is not None and y is not None:
            h,w=self.full_shape if to_full else self.local_shape
            normalized=[x/w,y/h]
        region=event.change_region
        if region is not None:
            cx,cy=point((region.centroid_x,region.centroid_y))
            region=replace(region,centroid_x=cx,centroid_y=cy,bounding_box=box(region.bounding_box))
        return replace(event,x=x,y=y,normalized_frame_xy=normalized,change_region=region,
            component_reference_bbox=box(event.component_reference_bbox) if event.component_reference_bbox else None,
            coordinate_frame=event.coordinate_frame[len(prefix):] if to_full else prefix+event.coordinate_frame)

    def sample_to_local(self,event):return self._sample(event,False)
    def sample_to_full(self,event):return self._sample(event,True)

    def metadata(self):
        return dict(enabled=True,x=self.x,y=self.y,width=self.width,height=self.height,
                    full_shape=list(self.full_shape),scale=1,output_coordinates='full input-frame pixels')
