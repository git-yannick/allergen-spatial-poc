"""Presentation-only A/B manipulation, with the original controllers/adapters."""
import json
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.camera_source import CameraFrame, LatestFrameBuffer
from src.camera_runtime import CameraRuntime
from src.experiment import StudySession, load_study
from src.experiment_runtime import DryRunRuntime
from src.experiment_presentation import (participant_state, participant_image, participant_markers,
    neutral_component_regions, labelled_component_regions, spatial_context_image, draw_marker)
from src.experiment_server import StudyHost
from tools.demo_sampling import scene


def study_config(tmp_path,condition):
    config=load_study('configs/study_pilot.yaml')
    config['output_dir']=str(tmp_path/'study')
    config['order']=[dict(condition=condition,scenario_id='meal_01')]
    return config


@pytest.mark.parametrize('mode',['dry-run','live','webcam'])
@pytest.mark.parametrize('condition',['A','B'])
def test_spatial_visibility_is_condition_only_with_identical_sensor_controls(tmp_path,mode,condition):
    config=study_config(tmp_path,condition)
    session=StudySession(config,'visibility',mode=mode,runtime_factory=lambda m,s,sensor,log:DryRunRuntime(s,sensor,log))
    try:
        session.prepare_trial();session.begin()
        state=participant_state(session)
        assert state['spatial_context']==(condition=='B')
        assert state['sample_control']=='start' and state['available'] and state['can_finish']
        assert state['history']==[] and participant_markers(session)==[]
        raw=session.runtime.participant_background
        rendered=participant_image(session)
        if condition=='A':assert np.array_equal(rendered,raw)
        else:assert not np.array_equal(rendered,raw) # Regions are visible before any sensor result.
        assert not {'components','component_id','tracking','ground_truth','camera_diagnostics'} & state.keys()
    finally:session.close()


def test_neutral_regions_do_not_use_labels_ids_confidence_or_sensor_status(monkeypatch):
    image,foods,_=scene();original=image.copy()
    def no_text(*args,**kwargs):raise AssertionError('Participant masks must not contain component text')
    monkeypatch.setattr(cv2,'putText',no_text)
    first=neutral_component_regions(image,foods)
    for i,c in enumerate(foods):
        c.label='POSITIVE secret broccoli';c.component_id='private';c.confidence=0.;c.uncertain=True;c.tracking_status='LOST'
    assert np.array_equal(first,neutral_component_regions(image,foods))
    assert np.array_equal(image,original)
    # A uniform canvas makes palette independence directly observable.
    uniform=np.full_like(image,100)
    overlay=neutral_component_regions(uniform,foods)
    # AA blends boundary pixels; verify the neutral blue-gray channel ordering
    # rather than depending on an exact raster value at a contour corner.
    assert np.all(overlay[:,:,0]>=overlay[:,:,1]) and np.all(overlay[:,:,1]>=overlay[:,:,2])
    assert np.any(overlay[:,:,0]>overlay[:,:,1])
    for sensor_color in ((77,114,19),(24,35,180),(99,207,244)):
        assert not np.any(np.all(overlay==sensor_color,axis=2))


@pytest.mark.parametrize('result,color',[('POSITIVE',(24,35,180)),('NEGATIVE',(77,114,19)),('INVALID',(99,207,244))])
def test_final_numbered_markers_keep_result_color_and_draw_above_regions(result,color):
    image,foods,_=scene();markers=[dict(sample_id=7,result=result,point=[30,50])]
    # Point deliberately crosses a component boundary to verify drawing order.
    expected=labelled_component_regions(image,foods);draw_marker(expected,[30,50],7,result)
    actual=spatial_context_image(image,foods,markers)
    assert np.array_equal(actual,expected)
    assert np.any(np.all(actual==color,axis=2))


def test_provisional_change_geometry_never_reaches_participant_image(tmp_path):
    session=StudySession(study_config(tmp_path,'B'),'provisional')
    try:
        session.prepare_trial();session.begin()
        initial=participant_image(session)
        session.sample_start();session.sample_complete()
        assert session.runtime.sampler.pending.analysis is not None
        assert participant_state(session)['sample_control']=='processing'
        assert participant_state(session)['history']==[] and participant_markers(session)==[]
        assert np.array_equal(participant_image(session),initial)
        session.sample_review()
        assert len(participant_markers(session))==1
        assert not np.array_equal(participant_image(session),initial)
    finally:session.close()


def test_condition_a_webcam_tracking_sampling_and_spatial_logging_stay_active(tmp_path):
    image,foods,_=scene();buffer=LatestFrameBuffer();closed=[];updates=[]
    source=SimpleNamespace(buffer=buffer,healthy=True,error='')
    def push(index,rgb):
        pixels=rgb.copy();pixels.setflags(write=False)
        buffer.put(CameraFrame(SimpleNamespace(image=pixels,index=index,timestamp=index/30),time.monotonic(),time.time()))
    source.latest=buffer.latest;source.start=lambda:source;source.close=lambda:closed.append('camera')
    source.metadata=lambda:dict(connected=True,capture_fps=30.,error='')
    push(0,image)
    class Tracker:
        def initialize(self,frame,components):self.components=[c.copy() for c in components]
        def update(self,frame):updates.append(frame.index);return self.components
        def metadata(self):return dict(backend='mock')
        def close(self):closed.append('tracker')
    def runtime_factory(mode,scenario,sensor,logger):
        return CameraRuntime(scenario,sensor,logger,source=source,tracker_factory=Tracker,
            live_config=dict(camera={},cutie={},stale_seconds=1.,roi=None,record_camera=False))
    session=StudySession(study_config(tmp_path,'A'),'internal_camera',mode='webcam',runtime_factory=runtime_factory)
    def wait(predicate):
        end=time.monotonic()+3
        while not predicate():
            assert time.monotonic()<end
            time.sleep(.005)
    try:
        session.prepare_trial();runtime=session.runtime
        runtime.freeze_setup();runtime.review_components=[c.copy() for c in foods];runtime.accept_masks()
        wait(lambda:(runtime.tick() or runtime.ready))
        session.begin();assert not participant_state(session)['spatial_context']
        session.sample_start()
        after=image.copy();after[160:184,210:234]=255-after[160:184,210:234]
        push(1,after);wait(lambda:bool(updates));runtime.tick()
        session.sample_complete();runtime.manual(222,172);event=session.sample_review()
        assert updates==[1] and event.researcher_confirmed
        assert (event.x,event.y)==(222,172) and event.food_component_label=='fried chicken'
        assert participant_markers(session)==[]
        logged=json.loads((session.logger.path/'trial.json').read_text())['samples'][0]
        assert logged['x']==222 and logged['food_component_id']==event.food_component_id
        assert 'live_camera' in logged['comparison_metadata']
    finally:session.close()
    assert set(closed)=={'camera','tracker'}


@pytest.mark.parametrize('condition',['A','B'])
def test_webcam_preview_uses_neutral_participant_masks_only_in_b_and_keeps_researcher_image(tmp_path,condition):
    session=StudySession(study_config(tmp_path,condition),'stream_'+condition)
    host=None
    try:
        session.prepare_trial();session.begin();runtime=session.runtime
        buffer=LatestFrameBuffer()
        buffer.put(CameraFrame(runtime.frame,time.monotonic(),time.time()))
        runtime.source=SimpleNamespace(buffer=buffer,latest=buffer.latest)
        runtime.live_preview=True
        runtime.diagnostics=lambda:dict(camera={'connected':True})
        research=np.full_like(runtime.frame.image,33)
        runtime.research_image=lambda:research.copy()
        host=StudyHost(session.record.config,session);host.preview_worker.start()
        end=time.monotonic()+3
        while not host.preview_count:
            assert time.monotonic()<end,host.preview_error
            time.sleep(.005)
        def jpeg(image):
            ok,encoded=cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,85]);assert ok
            return encoded.tobytes()
        with host.lock:
            assert host.images['participant/frame.jpg']==jpeg(participant_image(session))
            assert host.images['researcher/frame.jpg']==jpeg(research)
        assert host.preview_error==''
    finally:
        if host:host.stop.set();host.preview_worker.join(3)
        session.close()
