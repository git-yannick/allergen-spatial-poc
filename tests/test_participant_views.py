"""Fixed A/B presentation links share the authoritative session and sensor."""
import json
import threading
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from src.experiment import StudySession, load_study
from src.experiment_presentation import participant_markers
from src.experiment_server import StudyHost, make_server
from tests.test_live_camera import until, live_runtime


@pytest.fixture
def server(tmp_path):
    config=load_study('configs/study_pilot.yaml');config['output_dir']=str(tmp_path)
    session=StudySession(config,'two_views');session.prepare_trial();host=StudyHost(config,session)
    http=make_server(host,0);thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start();host.worker.start()
    def request(view,path='state',command=None,data=None):
        token=host.tokens['researcher'] if view=='researcher' else host.tokens['participant'] if view=='assigned' else host.view_tokens[view]
        role='researcher' if view=='researcher' else 'participant'
        body=json.dumps(dict(command=command,data=data or {})).encode() if command else None
        req=urllib.request.Request(f'http://127.0.0.1:{http.server_address[1]}/{role}/{"action" if command else path}',body,{'X-Study-Token':token,'Content-Type':'application/json'})
        return urllib.request.urlopen(req,timeout=5)
    yield session,host,request
    http.shutdown();http.server_close();thread.join(3.);host.stop.set();host.worker.join(5.)


def test_fixed_links_have_distinct_images_but_shared_samples_and_results(server):
    session,host,request=server
    request('researcher',command='begin');until(lambda:session.trial.phase=='SAMPLING')
    a=json.load(request('A'));b=json.load(request('B'))
    assert not a['spatial_context'] and b['spatial_context'] and session.trial.condition=='A'
    assert a['history']==b['history']==[]
    for view in ('A','B'):
        assert not {'food_truth','sensor_plan','next_result','participant_links','tracking'} & json.load(request(view)).keys()
    with pytest.raises(urllib.error.HTTPError) as error:request('A','frame.png')
    assert error.value.code==404
    assert request('B','frame.png').headers['Content-Type']=='image/png'
    assert request('assigned','frame.png').status==200  # Original endpoint preserved.
    request('A',command='sample_start');until(lambda:host.queue.unfinished_tasks==0)
    assert json.load(request('A'))['sample_control']==json.load(request('B'))['sample_control']=='finish'
    request('B',command='sample_complete');until(lambda:session.runtime.sampler.state=='AWAITING_REVIEW')
    assert session.runtime.sampler.sensor.cursors['*']==0
    with pytest.raises(urllib.error.HTTPError):request('B',command='accept')
    request('researcher',command='accept');until(lambda:host.queue.unfinished_tasks==0)
    assert json.load(request('A'))['history']==json.load(request('B'))['history']==[dict(sample_id=1,result='NEGATIVE')]
    assert session.runtime.sampler.sensor.cursors['*']==1 and session.trial.condition=='A'
    assert participant_markers(session)==[] and len(participant_markers(session,'B'))==1
    events=[json.loads(line) for line in (session.logger.path/'events.jsonl').read_text().splitlines()]
    actions=[event for event in events if event.get('action')=='ui_request' and event['actor']=='participant']
    assert [(event['command'],event['presentation_condition']) for event in actions]==[('sample_start','A'),('sample_complete','B')]
    request('A',command='finish');until(lambda:session.trial.phase=='DECISION')
    request('B',command='decision',data=dict(decision='DO_NOT_EAT'));until(lambda:session.trial.phase=='CONFIDENCE')
    request('A',command='confidence',data=dict(percent=75));until(lambda:session.trial.phase=='COMPLETE')
    request('researcher',command='prepare');until(lambda:host.queue.unfinished_tasks==0)
    assert session.trial.condition=='B'
    assert not json.load(request('A'))['spatial_context'] and json.load(request('B'))['spatial_context']
    assert json.load(request('A'))['history']==json.load(request('B'))['history']==[]
    links=host.snapshots['researcher']['participant_links']
    assert links['A']['condition']=='A' and links['A']['trial_condition']=='B'


def test_tokens_cannot_reach_researcher_data_or_other_media_names(server):
    session,host,request=server
    for condition in ('A','B'):
        req=urllib.request.Request(f'http://127.0.0.1:{request("assigned").url.split(":")[2].split("/")[0]}/researcher/state',headers={'X-Study-Token':host.view_tokens[condition]})
        with pytest.raises(urllib.error.HTTPError) as error:urllib.request.urlopen(req)
        assert error.value.code==403


def test_spatial_link_has_neutral_live_masks_even_when_assigned_condition_is_a(tmp_path):
    config=load_study('configs/study_pilot.yaml');config['output_dir']=str(tmp_path)
    runtime,source,tracker=live_runtime(tmp_path/'camera')
    session=StudySession(config,'live_views',mode='webcam',runtime_factory=lambda *args:runtime);session.prepare_trial();session.begin()
    host=StudyHost(config,session);host.preview_worker.start()
    try:
        until(lambda:'participant_B/frame.jpg' in host.images)
        raw=cv2.imencode('.jpg',source.latest().frame.image,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tobytes()
        with host.lock:
            assert host.images['participant/frame.jpg']==raw
            assert host.images['participant_B/frame.jpg']!=raw
            assert not host.snapshots['participant_A']['spatial_context'] and host.snapshots['participant_B']['spatial_context']
        assert len(runtime.components)==4 and not tracker.calls
    finally:host.stop.set();host.preview_worker.join(3.);session.close()
