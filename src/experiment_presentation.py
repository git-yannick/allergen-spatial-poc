"""Participant allowlist and local evidence markers; no study recommendations."""
from copy import deepcopy
from pathlib import Path
import hashlib
import cv2
import numpy as np


def completed_samples(session):
    return [s for s in session.runtime.sampler.samples if s.status=='completed'] if session.runtime else []


def participant_samples(session):
    """Released automatic/manual events; no pending results or hidden truth."""
    return [s for s in completed_samples(session)
            if (s.researcher_confirmed or s.review_decision=='automatic') and s.sensor_result in {'NEGATIVE','POSITIVE','INVALID'}]


def sample_location_status(sample):
    return 'RESEARCHER_SPECIFIED' if sample.researcher_corrected else sample.comparison_metadata.get('location_status')


def component_color(component):
    from .food_initialization import REVIEW_COLORS
    try:index=int(component.component_id.rsplit('_',1)[-1])-1
    except ValueError:index=int.from_bytes(hashlib.sha256(component.component_id.encode()).digest()[:4],'big')
    return REVIEW_COLORS[index%len(REVIEW_COLORS)]


def presentation_condition(session, override=None):
    if override not in {None,'A','B'}:raise ValueError('Participant view must be A or B')
    return override or (session.trial.condition if session.trial else None)


def participant_state(session, view=None):
    wording={key:value for key,value in session.record.config['wording'].items() if key not in {'target','notice'}}
    trial=session.trial
    if not trial:
        return {'phase':'WAITING','wording':wording,'history':[],'latest':None,'available':False,'can_finish':False}
    runtime=session.runtime
    condition=presentation_condition(session,view)
    pending=bool(runtime and runtime.sampler.pending)
    history=[{'sample_id':s.sample_id,'result':s.sensor_result} for s in participant_samples(session)]
    sampling=trial.phase=='SAMPLING'
    control=('finish' if runtime.sampler.state=='SAMPLING_STARTED' else 'processing') if pending else 'start'
    # No trial object, technical IDs, ground truth, error plans or researcher
    # diagnostics cross this boundary. B additionally gets food names/colors.
    state={'phase':trial.phase,'wording':wording,
            'live_preview':bool(getattr(session.runtime,'live_preview',False)),
            'history':history,'latest':history[-1]['result'] if history else None,
            'sample_control':control,
            'can_complete':sampling and control=='finish' and bool(runtime and runtime.ready),
            'available':trial.phase=='SAMPLING' and not pending and bool(session.runtime and session.runtime.ready),
            'can_finish':trial.phase=='SAMPLING' and not pending,
            'sampling':pending,'spatial_history':condition=='B',
            'spatial_context':condition=='B',
            'evidence_samples':[s.sample_id for s in completed_samples(session) if s.x is not None and s.after_frame_reference] if condition=='B' else []}
    if condition=='B' and runtime:
        state['surface_changes_enabled'] = bool(trial.surface_changes_enabled)
        state['food_legend']=[dict(label=c.label,color=component_color(c)) for c in runtime.components]
        state['sample_foods']=[dict(sample_id=s.sample_id,label=s.food_component_label if s.food_component_id!='UNKNOWN' else None,
                                  **({} if s.comparison_metadata.get('researcher_review',{}).get('assignment_source') else dict(location_status=sample_location_status(s)))) for s in participant_samples(session)]
    return state


def participant_markers(session, view=None):
    """Final stored points only; no automatic position or bbox re-anchoring."""
    if not session.trial or presentation_condition(session,view)!='B' or not session.runtime:return []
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


def spatial_context_image(image, components, markers, surfaces=None):
    avoid = None
    if surfaces is not None:
        from .surface_changes import visible_surface_masks, hatch_surfaces
        masks=visible_surface_masks(image,surfaces,components)
        if masks:
            image=hatch_surfaces(image,masks)
            avoid=np.logical_or.reduce(masks)
    output=labelled_component_regions(image,components,avoid)
    for marker in markers:draw_marker(output,marker['point'],marker['sample_id'],marker['result'])
    return output


def labelled_component_regions(image, components, avoid=None):
    """Stable categorical food colors and names, independent of sensor truth."""
    output=image.copy()
    for component in components:
        mask=component.mask
        if mask.shape!=image.shape[:2]:raise ValueError('Participant mask must match full-view geometry')
        if not mask.any():continue
        color=component_color(component)
        bgr=tuple(int(color[i:i+2],16) for i in (5,3,1))
        output[mask]=(output[mask]*.76+np.array(bgr)*.24).astype('uint8')
        contours,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output,contours,-1,bgr,2,cv2.LINE_AA)
        ys,xs=np.nonzero(mask);nearest=int(np.argmin((xs-xs.mean())**2+(ys-ys.mean())**2))
        x,y=int(xs[nearest]),int(ys[nearest]);scale=max(.42,min(.65,image.shape[1]/1200))
        text=component.label
        (tw,th),base=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,scale,1)
        if tw>image.shape[1]-16:
            scale*=max(.1,(image.shape[1]-16)/tw);(tw,th),base=cv2.getTextSize(text,cv2.FONT_HERSHEY_SIMPLEX,scale,1)
        if avoid is not None:
            occupied=cv2.dilate(avoid.astype('uint8'),np.ones((2*(th+base+8)+1,2*(tw//2+8)+1),'uint8')).astype(bool)
            free=mask & ~occupied
            if free.any():
                fy,fx=np.nonzero(free);nearest=int(np.argmin((fx-xs.mean())**2+(fy-ys.mean())**2));x,y=int(fx[nearest]),int(fy[nearest])
        left=max(1,min(x-tw//2-5,image.shape[1]-tw-11));top=max(1,min(y-th//2-4,image.shape[0]-th-base-10))
        cv2.rectangle(output,(left,top),(left+tw+10,top+th+base+8),(32,37,44),-1)
        cv2.rectangle(output,(left,top),(left+3,top+th+base+8),bgr,-1)
        cv2.putText(output,text,(left+6,top+th+3),cv2.FONT_HERSHEY_SIMPLEX,scale,(250,250,250),1,cv2.LINE_AA)
    return output


def participant_image(session, view=None):
    if not session.runtime: return np.full((360,640,3),35,'uint8')
    image=getattr(session.runtime,'participant_background',session.runtime.frame.image).copy()
    if session.trial and presentation_condition(session,view)=='B':
        image=spatial_context_image(image,session.runtime.components,participant_markers(session,view),session.surface_view())
    return image


def evidence_images(session, view=None):
    # Captured AFTER thumbnails retain exact historical coordinates even when
    # current bbox anchoring is unavailable. A gets no thumbnail data at all.
    images={}
    if not session.trial or presentation_condition(session,view)!='B': return images
    for s in completed_samples(session):
        if s.x is None or not s.after_frame_reference: continue
        reference=s.before_frame_reference if s.comparison_metadata.get('assignment_evidence')=='before' else s.after_frame_reference
        image=(session.runtime.participant_background.copy() if hasattr(session.runtime,'participant_background')
               else cv2.imread(str(session.logger.path/reference)))
        if image is None: continue
        draw_marker(image,(s.x,s.y),s.sample_id,s.sensor_result)
        images[s.sample_id]=image
    return images


def researcher_state(session):
    from .researcher_controls import control_state
    from .researcher_sampling import sample_review_state
    trial=session.trial
    runtime=session.runtime
    sensor=runtime.sampler.sensor if runtime else None
    displayed_trial=deepcopy(session.logger.state.get('experiment')) if session.logger else None
    if displayed_trial:
        displayed_trial.pop('target_allergen',None)
        displayed_trial.get('scenario',{}).pop('target_allergen',None)
    next_result=None
    if sensor:
        if sensor.mode=='per_food':next_result=('Defined by sample location and hidden allergen areas' if getattr(sensor,'local_ground_truth',None) is not None else 'Defined per food region by the researcher')
        elif sensor.mode=='predefined':
            index=sensor.cursors['*'];seq=sensor.sequences.get('*',[])
            next_result=seq[index] if index<len(seq) else sensor.exhausted_result
        else: next_result='Random; drawn on confirmation'
    return {'participant_id':session.record.participant_id,'session_id':session.record.session_id,
            'path':str(session.path),'session_status':session.record.status,
            'trial':displayed_trial,
            'next_result':next_result,'ready':bool(runtime and runtime.ready),
            'sampling_state':runtime.sampler.state if runtime else None,
            'sample_number':(runtime.sampler.pending.sample_id if runtime.sampler.pending else len(runtime.sampler.samples)+1) if runtime else None,
            'completed_sample_count':len(completed_samples(session)),
            'detection_status':runtime.sampler.pending.analysis.status if runtime and runtime.sampler.pending and runtime.sampler.pending.analysis else None,
            'tracking':[{'id':c.component_id,'label':c.label,'status':c.tracking_status,'uncertain':c.uncertain} for c in runtime.components] if runtime else [],
            'vision_review':bool(getattr(runtime,'review',getattr(getattr(runtime,'app',None),'review',False))),
            'live_preview':bool(getattr(runtime,'live_preview',False)),
            'camera_diagnostics':runtime.diagnostics() if getattr(runtime,'live_preview',False) else None,
            'researcher_controls':control_state(session),
            'mask_initialization':runtime.initialization_state() if hasattr(runtime,'initialization_state') else None,
            'sample_review':session.sample_assignment.state() if session.sample_assignment else session.sample_correction.state() if session.sample_correction else sample_review_state(runtime.sampler) if runtime else None,
            'sample_correction':bool(session.sample_correction),
            'sample_review_mode':session.record.config.get('sample_review_mode','manual'),
            'surface_changes':session.surface_monitor.state() if session.surface_monitor else dict(enabled=False),
            'ground_truth':session.ground_truth_state(),
            'sample_history':[dict(sample_id=s.sample_id,label=s.food_component_label,position=[s.x,s.y] if s.x is not None else None,
                result=s.sensor_result,automatic=s.review_decision=='automatic',corrected=s.researcher_corrected,
                assignment_source=s.to_dict()['assignment_source'],review_required=s.to_dict()['review_required'],
                ground_truth_status=s.comparison_metadata.get('simulated_sensor',{}).get('ground_truth_status'),
                location_status=sample_location_status(s)) for s in completed_samples(session)],
            'message':getattr(runtime,'message',getattr(getattr(runtime,'app',None),'message',''))}
