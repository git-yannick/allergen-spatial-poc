"""Participant allowlist and local evidence markers; no study recommendations."""
from copy import deepcopy
from pathlib import Path
import cv2
import numpy as np


def completed_samples(session):
    return [s for s in session.runtime.sampler.samples if s.status=='completed'] if session.runtime else []


def participant_state(session):
    wording=session.record.config['wording']
    trial=session.trial
    if not trial:
        return {'phase':'WAITING','wording':wording,'history':[],'latest':None,'available':False,'can_finish':False}
    pending=bool(session.runtime and session.runtime.sampler.pending)
    history=[{'sample_id':s.sample_id,'result':s.sensor_result} for s in completed_samples(session)]
    # No trial object, component names, scores, locations, ground truth, notes,
    # next result or researcher errors cross this participant boundary.
    return {'phase':trial.phase,'wording':wording,'target_allergen':trial.target_allergen,
            'history':history,'latest':history[-1]['result'] if history else None,
            'available':trial.phase=='SAMPLING' and not pending and bool(session.runtime and session.runtime.ready),
            'can_finish':trial.phase=='SAMPLING' and not pending,
            'sampling':pending,'spatial_history':trial.condition=='B',
            'evidence_samples':[s.sample_id for s in completed_samples(session) if s.x is not None and s.after_frame_reference] if trial.condition=='B' else []}


def current_markers(session):
    if not session.trial or session.trial.condition!='B' or not session.runtime: return []
    components={c.component_id:c for c in session.runtime.components}
    markers=[]
    for s in completed_samples(session):
        if s.x is None or s.y is None: continue
        c=components.get(s.food_component_id)
        if session.runtime.frame.index==s.after_frame_index: point=[s.x,s.y]
        elif c and c.area and not c.uncertain and c.tracking_status!='LOST' and s.component_relative_xy:
            x0,y0,x1,y1=c.bbox;u,v=s.component_relative_xy
            point=[round(x0+u*(x1-x0)),round(y0+v*(y1-y0))]
            x,y=point
            if not (0<=y<c.mask.shape[0] and 0<=x<c.mask.shape[1] and c.mask[y,x]): continue
        else: continue
        markers.append({'sample_id':s.sample_id,'result':s.sensor_result,'point':point})
    return markers


def draw_marker(image,point,number,result):
    x,y=(int(v) for v in point)
    color={'NEGATIVE':(230,190,65),'POSITIVE':(120,95,235),'INVALID':(200,200,200)}[result]
    cv2.circle(image,(x,y),11,(15,15,15),-1)
    if result=='NEGATIVE': cv2.circle(image,(x,y),8,color,2)
    elif result=='POSITIVE': cv2.polylines(image,[np.array([[x,y-9],[x-9,y+7],[x+9,y+7]],'int32')],True,color,2)
    else: cv2.drawMarker(image,(x,y),color,cv2.MARKER_TILTED_CROSS,15,2)
    text=str(number)
    cv2.putText(image,text,(x+12,y-8),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),3)
    cv2.putText(image,text,(x+12,y-8),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)


def participant_image(session):
    if not session.runtime: return np.full((360,640,3),35,'uint8')
    image=getattr(session.runtime,'participant_background',session.runtime.frame.image).copy()
    for marker in current_markers(session): draw_marker(image,marker['point'],marker['sample_id'],marker['result'])
    return image


def evidence_images(session):
    # Captured AFTER thumbnails retain exact historical coordinates even when
    # current bbox anchoring is unavailable. A gets no thumbnail data at all.
    images={}
    if not session.trial or session.trial.condition!='B': return images
    for s in completed_samples(session):
        if s.x is None or not s.after_frame_reference: continue
        image=(session.runtime.participant_background.copy() if hasattr(session.runtime,'participant_background')
               else cv2.imread(str(session.logger.path/s.after_frame_reference)))
        if image is None: continue
        draw_marker(image,(s.x,s.y),s.sample_id,s.sensor_result)
        images[s.sample_id]=image
    return images


def researcher_state(session):
    trial=session.trial
    runtime=session.runtime
    sensor=runtime.sampler.sensor if runtime else None
    next_result=None
    if sensor:
        if sensor.mode=='predefined':
            index=sensor.cursors['*'];seq=sensor.sequences.get('*',[])
            next_result=seq[index] if index<len(seq) else sensor.exhausted_result
        else: next_result='Random; drawn on confirmation'
    return {'participant_id':session.record.participant_id,'session_id':session.record.session_id,
            'path':str(session.path),'session_status':session.record.status,
            'trial':deepcopy(session.logger.state.get('experiment')) if session.logger else None,
            'next_result':next_result,'ready':bool(runtime and runtime.ready),
            'sampling_state':runtime.sampler.state if runtime else None,
            'sample_number':(runtime.sampler.pending.sample_id if runtime.sampler.pending else len(runtime.sampler.samples)+1) if runtime else None,
            'completed_sample_count':len(completed_samples(session)),
            'detection_status':runtime.sampler.pending.analysis.status if runtime and runtime.sampler.pending and runtime.sampler.pending.analysis else None,
            'tracking':[{'id':c.component_id,'label':c.label,'status':c.tracking_status,'uncertain':c.uncertain} for c in runtime.components] if runtime else [],
            'vision_review':bool(getattr(getattr(runtime,'app',None),'review',False)),
            'message':getattr(getattr(runtime,'app',None),'message','')}
