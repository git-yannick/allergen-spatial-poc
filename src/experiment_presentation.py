"""Participant allowlist and local evidence markers; no study recommendations."""
from copy import deepcopy
from pathlib import Path
import cv2
import numpy as np


def completed_samples(session):
    return [s for s in session.runtime.sampler.samples if s.status=='completed'] if session.runtime else []


def participant_samples(session):
    """Only researcher-confirmed final events with an enabled sensor result."""
    return [s for s in completed_samples(session)
            if s.researcher_confirmed and s.sensor_result in {'NEGATIVE','POSITIVE','INVALID'}]


def participant_state(session):
    wording=session.record.config['wording']
    trial=session.trial
    if not trial:
        return {'phase':'WAITING','wording':wording,'history':[],'latest':None,'available':False,'can_finish':False}
    runtime=session.runtime
    pending=bool(runtime and runtime.sampler.pending)
    history=[{'sample_id':s.sample_id,'result':s.sensor_result} for s in participant_samples(session)]
    sampling=trial.phase=='SAMPLING'
    control=('finish' if runtime.sampler.state=='SAMPLING_STARTED' else 'processing') if pending else 'start'
    # No trial object, component names, scores, locations, ground truth, notes,
    # next result or researcher errors cross this participant boundary.
    return {'phase':trial.phase,'wording':wording,'target_allergen':trial.target_allergen,
            'live_preview':bool(getattr(session.runtime,'live_preview',False)),
            'history':history,'latest':history[-1]['result'] if history else None,
            'sample_control':control,
            'can_complete':sampling and control=='finish' and bool(runtime and runtime.ready),
            'available':trial.phase=='SAMPLING' and not pending and bool(session.runtime and session.runtime.ready),
            'can_finish':trial.phase=='SAMPLING' and not pending,
            'sampling':pending,'spatial_history':trial.condition=='B',
            'spatial_context':trial.condition=='B',
            'evidence_samples':[s.sample_id for s in completed_samples(session) if s.x is not None and s.after_frame_reference] if trial.condition=='B' else []}


def participant_markers(session):
    """Final stored points only; no automatic position or bbox re-anchoring."""
    if not session.trial or session.trial.condition!='B' or not session.runtime:return []
    h,w=session.runtime.frame.image.shape[:2]
    return [dict(sample_id=s.sample_id,result=s.sensor_result,point=[s.x,s.y])
            for s in participant_samples(session)
            if s.x is not None and s.y is not None and 0<=s.x<w and 0<=s.y<h]


def current_markers(session):
    # Legacy projected-marker helper retained for existing analysis/demo callers.
    # The participant UI uses participant_markers and immutable stored points.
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
    color={'NEGATIVE':(77,114,19),'POSITIVE':(24,35,180),'INVALID':(99,207,244)}[result]
    text=str(number)
    (tw,th),baseline=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,.48,1)
    radius=max(12,(tw+9)//2)
    cv2.circle(image,(x,y),radius+2,(255,255,255),-1,cv2.LINE_AA)
    cv2.circle(image,(x,y),radius,color,-1,cv2.LINE_AA)
    ink=(30,37,43) if result=='INVALID' else (255,255,255)
    cv2.putText(image,text,(x-tw//2,y+th//2),cv2.FONT_HERSHEY_SIMPLEX,.48,ink,1,cv2.LINE_AA)


def neutral_component_regions(image, components):
    """Participant-only spatial structure, independent of labels/results/status.

    One low-saturation blue-gray palette for every region. The subtle fill is
    applied once to the union, so overlap never implies a sensor category.
    """
    output=image.copy()
    union=np.zeros(image.shape[:2],bool)
    contours=[]
    for component in components:
        mask=component.mask
        if mask.shape!=image.shape[:2]:raise ValueError('Participant mask must match full-view geometry')
        union|=mask
        edges,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        contours.extend(edges)
    if union.any():
        output[union]=(output[union]*.93+np.array([166,141,114])*.07).astype('uint8')
        # Dark under-stroke keeps a thin neutral outline legible on light rice
        # and dark food textures. Neither stroke has molecular-result meaning.
        cv2.drawContours(output,contours,-1,(63,50,39),3,cv2.LINE_AA)
        cv2.drawContours(output,contours,-1,(196,172,143),1,cv2.LINE_AA)
    return output


def spatial_context_image(image, components, markers):
    output=neutral_component_regions(image,components)
    for marker in markers:draw_marker(output,marker['point'],marker['sample_id'],marker['result'])
    return output


def participant_image(session):
    if not session.runtime: return np.full((360,640,3),35,'uint8')
    image=getattr(session.runtime,'participant_background',session.runtime.frame.image).copy()
    if session.trial and session.trial.condition=='B':
        image=spatial_context_image(image,session.runtime.components,participant_markers(session))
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
            'vision_review':bool(getattr(runtime,'review',getattr(getattr(runtime,'app',None),'review',False))),
            'live_preview':bool(getattr(runtime,'live_preview',False)),
            'camera_diagnostics':runtime.diagnostics() if getattr(runtime,'live_preview',False) else None,
            'message':getattr(runtime,'message',getattr(getattr(runtime,'app',None),'message',''))}
