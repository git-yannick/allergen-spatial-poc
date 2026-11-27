"""Explicit frozen-frame proposals using the existing Grounding DINO/SAM 2 stack.

The background thread only returns predictions. CameraRuntime's owner applies
and logs them; no detector is called by continuous tracking or sampling.
"""
from copy import deepcopy
from queue import Queue
import threading

import cv2
import numpy as np

from .config import load_config
from .models import FoodComponent
from .proposal_selection import filter_proposals

# Categorical review colors, in RGB; shared with the researcher legend. No
# safety/result meaning. Participant rendering never uses this palette.
REVIEW_COLORS = ('#5885d8', '#b78bd6', '#dcad57', '#65aec3', '#b49378', '#9294cd', '#ca91ab')


def reviewed_overlay(frame, components):
    image=frame.image.copy()
    for index,c in enumerate(components):
        color=tuple(int(REVIEW_COLORS[index%len(REVIEW_COLORS)][i:i+2],16) for i in (5,3,1))
        image[c.mask]=(image[c.mask]*.7+np.array(color)*.3).astype('uint8')
        contours,_=cv2.findContours(c.mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image,contours,-1,color,2)
        if c.centroid:
            x,y=map(int,c.centroid);text=c.label
            (width,height),_=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,.48,1)
            point=(max(3,min(x-width//2,image.shape[1]-width-3)),max(height+3,y))
            cv2.putText(image,text,point,cv2.FONT_HERSHEY_SIMPLEX,.48,(25,25,25),3,cv2.LINE_AA)
            cv2.putText(image,text,point,cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
    return image


def map_proposals(proposals, labels, shape, aliases=None):
    """Deduplicate with existing policy; union disconnected pieces per known food.

    Every expected food retains its scenario ID, including missing foods. Detector
    instance IDs never replace the fixed CUTIE semantic identity registry.
    """
    canonical={label.casefold().strip():label for label in labels}
    candidates=[]
    for component in proposals:
        c=component.copy();label=(aliases or {}).get(c.label,c.label)
        if label.casefold().strip() not in canonical:continue
        if c.mask.shape!=shape or c.mask.dtype!=bool:raise ValueError('Proposed masks must match the frozen full-view frame')
        c.label=canonical[label.casefold().strip()];candidates.append(c)
    kept,alternatives,report=filter_proposals(candidates)
    conflicting={source_id for conflict in report['conflicts'] for source_id in conflict['ids']}
    result=[]
    for index,label in enumerate(labels,1):
        parts=[c for c in kept if c.label==label]
        mask=np.logical_or.reduce([c.mask for c in parts]) if parts else np.zeros(shape,bool)
        result.append(FoodComponent(f'component_{index:02d}',label,mask,
            confidence=max((c.confidence for c in parts),default=0.),uncertain=True,
            provenance='pretrained_grounded_sam2' if parts else 'missing_automatic_proposal',
            reason=('Region overlaps another food; check and correct the boundary' if any(c.component_id in conflicting for c in parts)
                    else 'Review the proposed region') if parts else 'Mask missing: '+label,
            tracking_status='UNINITIALIZED'))
    report['semantic_groups']=[dict(component_id=c.component_id,label=c.label,
        source_ids=[p.component_id for p in kept if p.label==c.label],missing=not c.area) for c in result]
    return result,report


class FrozenFoodDetector:
    def __init__(self, scenario, factory=None):
        self.scenario=deepcopy(scenario);self.factory=factory
        self.segmenter=None;self.thread=None;self.results=Queue();self.busy=False
        self.closed=False

    def start(self, frame, labels):
        if self.busy:raise ValueError('Food detection is already running; please wait')
        if self.closed:raise ValueError('This initialization is closed')
        self.busy=True
        image=frame.image.copy();labels=list(labels)
        def run():
            try:
                if self.segmenter is None:
                    if self.factory:self.segmenter=self.factory()
                    else:
                        from .segmentation import GroundedSAM2Segmenter
                        config=load_config(self.scenario.get('initialization_config') or self.scenario.get('tracking_config'))
                        self.segmenter=GroundedSAM2Segmenter(config['model'],config['device'])
                proposals=self.segmenter.segment(image,labels)
                self.results.put(dict(labels=labels,proposals=proposals,model=self.segmenter.metadata(),error=None))
            except Exception as exc:
                self.results.put(dict(labels=labels,error=f'{type(exc).__name__}: {exc}'))
        self.thread=threading.Thread(target=run,name='frozen-food-initialization',daemon=True)
        self.thread.start()

    def take(self):
        if self.results.empty():return None
        result=self.results.get_nowait();self.busy=False
        if self.thread:self.thread.join()
        return result

    def release(self):
        if self.busy:raise ValueError('Wait for food detection to finish')
        self.segmenter=None

    def close(self):
        self.closed=True
        if self.thread:self.thread.join(30.)
        if self.thread and self.thread.is_alive():raise OSError('Food detection is still stopping; wait before starting another session')
        self.busy=False;self.segmenter=None
