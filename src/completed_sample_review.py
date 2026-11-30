"""Optional corrections on cached AFTER evidence, independent of a new sample.

No segmentation, tracking or sensor draw occurs here. Corrections replay the
original simulation draw and append an audit revision before publishing history.
"""
from copy import deepcopy

import cv2

from .models import FoodComponent, Frame
from .tracked_sampling import TrackedSnapshot, manual_region
from .data_logger import utc_now


class CompletedSampleReview:
    def __init__(self, session, sample_id):
        self.event=next((event for event in session.runtime.sampler.samples if event.sample_id==sample_id and event.status=='completed'),None)
        if self.event is None:raise ValueError('Choose a completed sample from this trial')
        event=self.event;directory=session.logger.path
        self.source=event.comparison_metadata.get('assignment_evidence','after')
        reference=event.before_frame_reference if self.source=='before' else event.after_frame_reference
        image=cv2.imread(str(directory/reference)) if reference else None
        snapshots=[s for s in session.logger.state['component_snapshots'] if s['kind']==f'sample_{sample_id:03d}_{self.source}']
        if image is None or not snapshots:raise ValueError('Captured AFTER evidence is unavailable for this sample')
        components=[]
        for item in snapshots[-1]['components']:
            mask=cv2.imread(str(directory/item['mask_reference']),cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape!=image.shape[:2]:raise ValueError('Captured sample masks are unavailable or invalid')
            component=FoodComponent(item['component_id'],item['label'],mask>0,item.get('confidence',1.),item.get('uncertain',False),item.get('provenance','captured_sample'))
            component.mask.setflags(write=False);components.append(component)
        image.setflags(write=False)
        self.snapshot=TrackedSnapshot(Frame(image,event.frame_index if self.source=='before' else event.after_frame_index,
            event.timestamp if self.source=='before' else event.after_timestamp),components)

    def state(self):
        event=self.event
        state=dict(sample_id=event.sample_id,completed=True,component=dict(id=event.food_component_id,label=event.food_component_label),
            position=[event.x,event.y] if event.x is not None else None,result=event.sensor_result,
            location_status='RESEARCHER_SPECIFIED' if event.researcher_corrected else event.comparison_metadata.get('location_status'),
            automatic=deepcopy(event.comparison_metadata.get('researcher_review',{})),status=event.detection_status,
            components=[dict(id=c.component_id,label=c.label,available=bool(c.area)) for c in self.snapshot.components])
        context=event.comparison_metadata.get('ground_truth_snapshot')
        if context:
            state.update(subregions=[{k:r.get(k) for k in ('subregion_id','component_id','component_label','number','status','visible','display_name')} for r in context.get('subregions',[])],
                final_subregion_id=event.comparison_metadata.get('simulated_sensor',{}).get('final_subregion_id'))
        return state

    def view(self):
        event=self.event
        view=(self.snapshot,(event.x,event.y) if event.x is not None else None,event.sample_id,len(event.comparison_metadata.get('correction_history',[])))
        return (*view,'before') if self.source=='before' else view

    def apply(self, session, x, y, component_id=None,subregion_id=None):
        event=self.event;sampler=session.runtime.sampler
        if component_id is None:
            from .sampling import component_at
            component,_=component_at(self.snapshot.components,x,y)
            if component is None:raise ValueError('Click within one food region in the captured sample image')
            component_id=component.component_id
        region,mask,(x,y)=manual_region(self.snapshot.components,component_id,(x,y),sampler.settings['manual_radius'])
        component=next(c for c in self.snapshot.components if c.component_id==component_id)
        before=dict(component=dict(id=event.food_component_id,label=event.food_component_label),position=[event.x,event.y] if event.x is not None else None,
                    subregion_id=event.comparison_metadata.get('simulated_sensor',{}).get('final_subregion_id'),
                    result=event.sensor_result,simulation=deepcopy(event.comparison_metadata.get('simulated_sensor')))
        replay=None
        if before['simulation'] is not None and hasattr(sampler.sensor,'replay'):
            replay=sampler.sensor.replay(component.label,before['simulation'],
                component_id=component_id,position=[x,y],position_reliable=True,
                ground_truth_context=event.comparison_metadata.get('ground_truth_snapshot'),subregion_id=subregion_id)
        revision=len(event.comparison_metadata.get('correction_history',[]))+1
        region.mask_reference=session.logger.save_mask(f'sampling/sample_{event.sample_id:03d}/manual_region_revision_{revision:03d}.png',mask)
        event.x,event.y=x,y;event.food_component_id=component_id;event.food_component_label=component.label
        event.normalized_frame_xy=[x/self.snapshot.frame.image.shape[1],y/self.snapshot.frame.image.shape[0]]
        box=component.bbox;event.component_reference_bbox=box
        event.component_relative_xy=[(x-box[0])/max(box[2]-box[0],1),(y-box[1])/max(box[3]-box[1],1)]
        event.change_region=region;event.changed_region_mask_reference=region.mask_reference
        event.researcher_corrected=True;event.researcher_confirmed=True
        event.detection_status=event.ambiguity_state='RESEARCHER_CORRECTED';event.association_status='researcher_corrected'
        event.origin_method='tracked_manual_review';event.change_score=0.
        if replay is not None:
            event.sensor_result=replay['sensor_result'];event.comparison_metadata['simulated_sensor']=replay
            if replay.get('error_mode') in {'first_per_food','false_negative_once','false_positive_once'}:sampler.sensor.remember_evaluation(replay)
        metadata=event.comparison_metadata
        if subregion_id is None:metadata.pop('subregion_override',None)
        else:metadata['subregion_override']=subregion_id
        review=metadata.setdefault('researcher_review',dict(automatic_component=deepcopy(before['component']),automatic_position=deepcopy(before['position']),overrides=[]))
        final_component=dict(id=component_id,label=component.label)
        review.update(final_component=final_component,final_position=[x,y],
            component_source='researcher_override' if final_component!=review['automatic_component'] else 'automatic',position_source='researcher_override')
        review.update(assignment_source='fully_manual' if review['automatic_component']['id']=='UNKNOWN' or review['automatic_position'] is None else
                      'food_corrected' if final_component!=review['automatic_component'] and [x,y]==review['automatic_position'] else 'location_corrected',
                      researcher_intervention=True)
        if event.comparison_metadata.get('ground_truth_snapshot'):
            review.setdefault('automatic_subregion_id',before['simulation'].get('final_subregion_id') if before['simulation'] else None)
            review['final_subregion_id']=replay.get('final_subregion_id') if replay else None
        review.setdefault('overrides',[]).append(dict(component=dict(id=component_id,label=component.label),position=[x,y],post_completion=True))
        metadata.setdefault('correction_history',[]).append(dict(revision=revision,wall_time=utc_now(),before=before,
            after=dict(component=dict(id=component_id,label=component.label),position=[x,y],result=event.sensor_result,
                subregion_id=replay.get('final_subregion_id') if replay else None,simulation=deepcopy(replay)),
            sensor_redrawn=False))
        metadata['manual_region_is_visual_detection']=False
        session.logger.update_samples(sampler.samples)
        session.logger.event('completed_sample_corrected',sample_id=event.sample_id,revision=revision,
                             before=before,after=metadata['correction_history'][-1]['after'],sensor_redrawn=False)
        return event


def correction_image(view):
    from .food_initialization import reviewed_overlay
    snapshot,point,number,revision=view
    image=reviewed_overlay(snapshot.frame,snapshot.components)
    if point:
        cv2.drawMarker(image,tuple(point),(240,240,240),cv2.MARKER_CROSS,16,2)
    cv2.putText(image,f'Sample {number}: captured AFTER',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),2,cv2.LINE_AA)
    return image
