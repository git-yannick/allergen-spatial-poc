"""No physical camera, Torch, model downloads or accelerator required."""
from copy import deepcopy
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.camera_source import CameraSource, CameraFrame, LatestFrameBuffer
from src.camera_runtime import CameraRuntime
from src.data_logger import TrialLogger
from src.experiment import StudySession, load_study, scenario_sensor
from src.experiment_presentation import participant_state, participant_image
from src.live_cutie import live_channels, load_live_config
from src.live_tracking import AsyncTrackingWorker, TrackingResult
from src.models import FoodComponent, Frame
from src.tracking_roi import b10_roi, FixedTrackingROI


def until(predicate, timeout=3.):
    deadline = time.monotonic()+timeout
    while not predicate():
        if time.monotonic() >= deadline: raise AssertionError('Condition timed out')
        time.sleep(.005)


class Capture:
    def __init__(self, opened=True):
        self.opened=opened; self.released=False; self.fail=False; self.calls=0
        self.properties={cv2.CAP_PROP_FPS:30.}
    def isOpened(self): return self.opened
    def set(self, prop, value): return False  # Unsupported controls are not fatal.
    def get(self, prop): return self.properties.get(prop, 0.)
    def getBackendName(self): return 'MOCK'
    def read(self):
        time.sleep(.003); self.calls+=1
        return (False,None) if self.fail else (True,np.full((48,80,3),self.calls%255,np.uint8))
    def release(self): self.released=True


class Source:
    def __init__(self, image):
        self.buffer=LatestFrameBuffer();self.healthy=True;self.error='';self.closed=False
        self.nominal_fps=30.;self.index=-1
        self.push(image)
    def push(self,image):
        self.index+=1;now=time.monotonic();rgb=image.copy();rgb.setflags(write=False)
        self.buffer.put(CameraFrame(Frame(rgb,self.index,self.index/30),now,time.time()))
        return self.latest()
    def latest(self): return self.buffer.latest()
    def start(self): return self
    def close(self): self.closed=True
    def reopen(self): self.healthy=True;self.error='';self.closed=False;return self
    def metadata(self): return dict(connected=self.healthy,capture_fps=30.,source='mock',index=0,error=self.error)


class Tracker:
    def __init__(self): self.calls=[];self.closed=False;self.corrections=[]
    def initialize(self,frame,components): self.components=[c.copy() for c in components]
    def update(self,frame): self.calls.append(frame.index);return [c.copy() for c in self.components]
    def correct(self,frame,components): self.corrections.append(frame.index);self.components=components;return components
    def metadata(self): return {'backend':'mock','corrections':list(self.corrections)}
    def close(self): self.closed=True


def components(shape=(48,80)):
    result=[]
    for i in range(4):
        mask=np.zeros(shape,bool);mask[4+i*8:10+i*8,10:30]=True
        result.append(FoodComponent(f'component_{i+1:02d}',f'food {i}',mask,tracking_status='TRACKING'))
    return result


def test_camera_lifecycle_properties_geometry_and_immutable_latest():
    capture=Capture()
    source=CameraSource({'index':2,'width':1920,'height':1080,'fps':30,'max_dimension':40,'autofocus':False},lambda i:capture)
    try:
        source.start()
        packet=source.latest(); assert packet.frame.image.shape==(24,40,3)
        assert not packet.frame.image.flags.writeable
        newer=source.buffer.wait_after(packet.frame.index,1.)
        assert newer.frame.index>packet.frame.index and newer.captured_monotonic>packet.captured_monotonic
        assert newer.frame.timestamp>packet.frame.timestamp
        metadata=source.metadata()
        assert metadata['backend']=='MOCK' and metadata['actual_native_wh']==[80,48]
        assert metadata['properties']['autofocus']['set_returned'] is False
        assert metadata['properties']['width']['requested']==1920
    finally:source.close()
    assert capture.released and not source.thread.is_alive()


def test_camera_open_failure_and_disconnect_reopen_keep_monotonic_ids():
    bad=Capture(False)
    source=CameraSource({},lambda i:bad)
    with pytest.raises(OSError,match='Cannot open camera'):source.start()
    assert bad.released
    first=Capture();second=Capture();captures=iter([first,second])
    source=CameraSource({'failure_limit':2},lambda i:next(captures))
    try:
        source.start();previous=source.latest()
        first.fail=True
        until(lambda:bool(source.error))
        assert not source.healthy and 'disconnected' in source.error
        source.reopen()
        assert source.latest().frame.index>previous.frame.index
        assert source.latest().frame.timestamp>previous.frame.timestamp
    finally:source.close()
    assert first.released and second.released


def test_one_latest_slot_and_async_worker_drop_intermediate_frames_propagate_timestamps():
    source=Source(np.zeros((48,80,3),np.uint8))
    entered=threading.Event();release=threading.Event()
    class Slow(Tracker):
        def update(self,frame):
            self.calls.append(frame.index)
            if frame.index==1:entered.set();assert release.wait(3.)
            return [c.copy() for c in self.components]
    tracker=Slow();worker=AsyncTrackingWorker(source,lambda:tracker).start()
    try:
        worker.submit('initialize',source.latest(),components())
        until(lambda:worker.initialized)
        source.push(source.latest().frame.image)
        assert entered.wait(2.)
        for _ in range(6):last=source.push(source.latest().frame.image)
        assert source.buffer.latest() is last and worker.commands.empty()
        release.set();until(lambda:worker.latest().packet.frame.index==7)
        assert tracker.calls==[1,7]  # 2..6 were never submitted for inference.
        result=worker.latest();meta=result.metadata()
        assert meta['source_capture_timestamp']==last.captured_monotonic
        assert meta['source_frame_id']==7
        assert last.captured_monotonic<=meta['inference_start']<=meta['inference_end']<=meta['result_timestamp']
        assert worker.diagnostics()['skipped_camera_frames']==5
        worker.paused.set()
        worker.submit('correct',last,components())
        until(lambda:worker.correction_count==1)
        assert tracker.corrections==[7]
    finally:release.set();worker.close()
    assert tracker.closed and not worker.thread.is_alive()


def test_worker_surfaces_inference_failure_without_killing_source():
    source=Source(np.zeros((48,80,3),np.uint8))
    class Broken(Tracker):
        def initialize(self,*args): raise RuntimeError('unsupported operation')
    tracker=Broken();worker=AsyncTrackingWorker(source,lambda:tracker).start()
    worker.submit('initialize',source.latest(),components())
    until(lambda:bool(worker.error));worker.close()
    assert 'unsupported operation' in worker.error and source.healthy and tracker.closed


def test_freshness_uses_mask_source_capture_age_not_publication_age():
    packet=CameraFrame(Frame(np.zeros((5,5,3),np.uint8),100,3.),10.,1000.)
    result=TrackingResult(packet,(),10.1,10.7,10.71,1000.71)
    assert result.fresh(1.,now=10.9)
    assert not result.fresh(1.,now=11.1)
    assert result.metadata(now=11.1)['result_age_seconds']==pytest.approx(.39)


def test_frozen_roi_rule_and_full_frame_coordinate_round_trip():
    cfg=b10_roi([0,96,360,368],(640,360))
    assert cfg==dict(enabled=True,x=0,y=48,width=360,height=464)
    roi=FixedTrackingROI.from_config(cfg,(640,360))
    local=np.zeros((464,360),bool);local[10:20,31:45]=True
    assert np.array_equal(roi.mask_to_local(roi.mask_to_full(local)),local)
    assert roi.point_to_full((31,10))==(31,58)
    assert roi.point_to_local((31,58))==(31,10)
    with pytest.raises(ValueError):b10_roi([-1,0,20,20],(640,360))


@pytest.mark.parametrize('count',[3,4,5,6])
def test_live_channel_adapter_preserves_ids_and_disconnected_masks(count):
    masks=[]
    for i in range(count):
        mask=np.zeros((30,30),bool);mask[i:i+2,2:4]=True;mask[20:22,i:i+2]=True
        masks.append(FoodComponent(f'component_{i+1:02d}',f'food {i}',mask))
    ordered,channels=live_channels(list(reversed(masks)))
    assert [c.component_id for c in ordered]==[c.component_id for c in masks]
    assert np.array_equal(channels,np.stack([c.mask for c in masks]).astype(np.float32))


def live_runtime(tmp_path, tracker=None):
    from tools.demo_sampling import scene
    image,foods,_=scene();source=Source(image);tracker=tracker or Tracker()
    scenario=dict(components=[c.label for c in foods],sensor_sequence=['NEGATIVE','INVALID'],exhausted_result='INVALID')
    logger=TrialLogger(tmp_path/'trials',{})
    runtime=CameraRuntime(scenario,scenario_sensor(scenario),logger,source=source,tracker_factory=lambda:tracker,
                          live_config=dict(camera={},cutie={},stale_seconds=1.,roi=None,record_camera=False))
    assert not runtime.ready
    runtime.freeze_setup()
    runtime.review_components=[c.copy() for c in foods]
    runtime.accept_masks()
    until(lambda:(runtime.tick() or runtime.ready))
    return runtime,source,tracker


def test_live_sampling_keeps_exact_rgb_mask_association_full_coordinates_and_sensor_flow(tmp_path):
    runtime,source,tracker=live_runtime(tmp_path)
    try:
        runtime.pause();before=runtime.start()
        image=source.latest().frame.image.copy();image[160:184,210:234]=255-image[160:184,210:234]
        packet=source.push(image);runtime.worker.paused.clear()
        until(lambda:runtime.worker.latest().packet.frame.index==packet.frame.index)
        runtime.pause()
        latest=source.push(np.zeros_like(image))  # Preview is newer than the exact tracked pair.
        runtime.tick();analysis=runtime.complete()
        assert runtime.sampler.sensor.cursors['*']==0
        runtime.manual(222,172);event=runtime.sampler.accept()
        assert event.sensor_result=='NEGATIVE' and event.food_component_label=='fried chicken'
        assert (event.x,event.y)==(222,172) and event.coordinate_frame=='after_tracking_view'
        assert event.after_frame_index==packet.frame.index
        live=event.comparison_metadata['live_camera']
        assert live['after']['camera_frame']['frame_id']==latest.frame.index
        assert live['after']['tracking']['source_frame_id']==packet.frame.index
        assert live['after']['analysis_rgb_mask_synchronized']
        assert live['after']['analysis_frame']['frame_id']==packet.frame.index
        assert live['after']['tracking']['source_frame_id']<=live['after']['camera_frame']['frame_id']
        assert np.array_equal(cv2.imread(str(runtime.logger.path/event.after_frame_reference)),image)
        assert before.before.frame.index==0 and event.after_timestamp>event.timestamp_start
        assert (runtime.directory/'samples/sample_001_before.json').exists()
    finally:runtime.close()
    assert source.closed and tracker.closed


def test_stale_endpoint_warns_without_cancelling_and_camera_failure_preserves_sample(tmp_path):
    runtime,source,tracker=live_runtime(tmp_path)
    try:
        runtime.config['stale_seconds']=.000001
        runtime.start();packet=source.push(source.latest().frame.image)
        until(lambda:runtime.worker.latest().packet.frame.index==packet.frame.index)
        runtime.pause()
        source.healthy=False;source.error='USB disconnected'
        with pytest.raises(ValueError):runtime.complete()
        assert runtime.sampler.state=='SAMPLING_STARTED' and runtime.sampler.sensor.cursors['*']==0
        source.reopen();runtime.complete()
        assert runtime.sampler.state=='AWAITING_REVIEW' and 'TRACKING STALE' in runtime.warning
        assert runtime.sampler.pending.analysis.metadata['live_camera']['after']['stale']
        assert any('freshness' in w for w in runtime.sampler.pending.analysis.metadata['warnings'])
        assert runtime.sampler.pending.analysis.status=='AMBIGUOUS'
        assert runtime.sampler.pending.analysis.component_id is None
    finally:runtime.close()


def test_paused_tracking_cannot_pair_new_camera_rgb_with_an_old_mask(tmp_path):
    runtime,source,tracker=live_runtime(tmp_path)
    try:
        runtime.pause();pending=runtime.start()
        packet=source.push(np.full_like(source.latest().frame.image, 90))
        with pytest.raises(ValueError,match='newer tracking result'):runtime.complete()
        assert runtime.sampler.pending is pending and pending.after is None
        assert runtime.sampler.state=='SAMPLING_STARTED' and runtime.sampler.sensor.cursors['*']==0
        runtime.worker.paused.clear()
        until(lambda:runtime.worker.latest().packet.frame.index==packet.frame.index)
        runtime.complete()
        assert np.array_equal(runtime.sampler.pending.after.frame.image, packet.frame.image)
    finally:runtime.close()


def test_roi_locks_after_initialization_and_correction_runs_on_same_worker(tmp_path):
    runtime,source,tracker=live_runtime(tmp_path)
    try:
        runtime.freeze_setup()
        with pytest.raises(ValueError,match='fixed'):runtime.define_workspace([0,0,10,10])
        runtime.accept_masks()
        until(lambda:(runtime.tick() or runtime.worker.correction_count==1))
        runtime.tick();assert runtime.ready and tracker.corrections==[0]
        assert (runtime.directory/'correction_001/review.json').exists()
    finally:runtime.close()


def test_live_config_keeps_frozen_candidate_and_neutral_paths(tmp_path):
    config=load_live_config('configs/live_camera.yaml')
    assert config['max_internal_size']==288 and not config['record_camera']
    import yaml
    doc=yaml.safe_load(Path('configs/live_camera.yaml').read_text());doc['max_internal_size']=320
    path=tmp_path/'bad.yaml';path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError,match='288'):load_live_config(path)


def test_preview_continues_while_inference_is_blocked_and_participant_has_no_diagnostics(tmp_path):
    from src.experiment_server import StudyHost
    config=load_study('configs/study_pilot.yaml');config['output_dir']=str(tmp_path/'study')
    entered=threading.Event();release=threading.Event()
    class Slow(Tracker):
        def update(self,frame):
            entered.set();assert release.wait(5.)
            return super().update(frame)
    runtime,source,tracker=live_runtime(tmp_path,Slow())
    # Use the existing orchestration and schema; only its input adapter is injected.
    session=StudySession(config,'camera',mode='webcam',runtime_factory=lambda *args:runtime)
    session.prepare_trial();session.begin()
    host=StudyHost(config,session)
    host.preview_worker.start()
    try:
        assert participant_state(session)['live_preview']
        assert not {'camera_diagnostics','tracking','preview_fps','message'} & participant_state(session).keys()
        first=runtime.worker.latest()
        source.push(source.latest().frame.image)
        assert entered.wait(2.)
        for i in range(15):
            source.push(np.full(source.latest().frame.image.shape,i,np.uint8));time.sleep(.035)
        assert runtime.worker.latest() is first
        assert host.preview_count>=10
        with host.lock:
            rgb=cv2.imdecode(np.frombuffer(host.images['participant/frame.jpg'],np.uint8),cv2.IMREAD_COLOR)
        assert rgb.mean()==pytest.approx(14,abs=1.)
        assert np.array_equal(participant_image(session),source.latest().frame.image) # A remains raw RGB.
    finally:
        release.set();host.stop.set();host.preview_worker.join(2.);session.close()


def test_permanent_full_state_can_include_an_unchanged_lost_object():
    foods=components();foods[1].mask[:]=False
    with pytest.raises(ValueError):live_channels(foods)
    ordered,channels=live_channels(foods,allow_empty=True)
    assert len(ordered)==4 and channels.shape[0]==4 and not channels[1].any()


def test_optional_recording_is_incremental_and_does_not_block_tracking(tmp_path):
    from src.camera_recording import CameraRecorder
    source=Source(np.zeros((48,80,3),np.uint8))
    entered=threading.Event();release=threading.Event()
    class Writer:
        def __init__(self,*args):self.frames=[];self.released=False
        def isOpened(self):return True
        def write(self,image):
            if not self.frames:entered.set();assert release.wait(3.)
            self.frames.append(int(image[0,0,0]))
        def release(self):self.released=True
    writer=Writer();recorder=CameraRecorder(source,tmp_path,lambda *args:writer).start()
    tracker=Tracker();worker=AsyncTrackingWorker(source,lambda:tracker).start()
    try:
        assert entered.wait(1.)
        worker.submit('initialize',source.latest(),components());until(lambda:worker.initialized)
        for i in range(1,6):source.push(np.full((48,80,3),i,np.uint8))
        until(lambda:worker.latest().packet.frame.index==5)
        assert recorder.frames_written==0  # Slow disk has not blocked capture or ML.
        release.set();until(lambda:recorder.frames_written>=2)
    finally:release.set();recorder.close();worker.close()
    assert writer.frames==[0,5] and writer.released
    assert len((tmp_path/'camera_timestamps.csv').read_text().splitlines())==3


def test_correction_freeze_waits_asynchronously_for_current_step_without_rewinding_camera_ids(tmp_path):
    import csv
    entered=threading.Event();release=threading.Event()
    class Slow(Tracker):
        def update(self,frame):
            entered.set();assert release.wait(3.)
            return super().update(frame)
    runtime,source,tracker=live_runtime(tmp_path,Slow())
    try:
        source.push(source.latest().frame.image);assert entered.wait(2.)
        runtime.freeze_setup()
        assert runtime.stage=='FREEZING CORRECTION' and not runtime.review and not runtime.ready
        source.push(source.latest().frame.image)
        release.set();until(lambda:(runtime.tick() or runtime.stage=='CORRECTION REVIEW'))
        assert runtime.frozen.frame.index==1
        runtime.accept_masks();until(lambda:(runtime.tick() or runtime.ready))
        assert tracker.corrections==[1]
    finally:release.set();runtime.close()
    rows=list(csv.DictReader((runtime.directory/'tracking_timing.csv').open()))
    ids=[int(r['source_frame_id']) for r in rows]
    assert ids==sorted(ids) and 'correct' in [r['operation'] for r in rows]
