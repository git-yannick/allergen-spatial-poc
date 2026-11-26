"""Loopback browser UI. A single worker owns vision/state; HTTP stays responsive."""
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Empty, Queue
import secrets
import threading
import time
import webbrowser

import cv2

from .experiment import StudySession, validate_order
from .data_logger import utc_now
from .experiment_presentation import participant_state, participant_image, researcher_state, evidence_images, participant_markers, spatial_context_image

PARTICIPANT_ACTIONS={'sample_start','sample_complete','finish','decision','confidence'}
SAMPLE_CAPTURE_ACTIONS={'sample_start','sample_complete'}


def png(image):
    ok,data=cv2.imencode('.png',image)
    if not ok: raise OSError('Cannot encode study display')
    return data.tobytes()


class StudyHost:
    def __init__(self,config,session=None):
        self.config,self.session=config,session
        self.tokens={role:secrets.token_urlsafe(24) for role in ('participant','researcher')}
        self.queue=Queue();self.stop=threading.Event();self.lock=threading.Lock()
        self.error='';self.busy=False;self.revision=0
        self.participant_sample_pending=False
        self.snapshots={};self.images={}
        self.preview_context=None
        self.preview_error=''
        self.preview_count=0;self.preview_started=None;self.preview_fps=0.
        self.publish()
        self.worker=threading.Thread(target=self.run,name='study-runtime',daemon=True)
        self.preview_worker=threading.Thread(target=self.run_preview,name='study-camera-preview',daemon=True)

    def publish(self):
        self.revision+=1
        setup={'scenarios':list(self.config['scenarios']),'output_dir':self.config['output_dir']}
        preview_context=None
        if self.session:
            participant=participant_state(self.session)
            research=researcher_state(self.session)
            live=bool(getattr(self.session.runtime,'live_preview',False))
            images={} if live else {'participant/frame.png':png(participant_image(self.session))}
            if self.session.runtime:
                if live:
                    preview_context=(self.session.runtime,deepcopy(participant_markers(self.session)),participant['spatial_context'])
                else:images['researcher/frame.png']=png(self.session.runtime.research_image())
                p=self.session.runtime.sampler.pending
                if p and p.after:
                    path=self.session.logger.path/f'sampling/sample_{p.sample_id:03d}/debug.png'
                    if path.exists():images['researcher/debug.png']=path.read_bytes()
            for number,image in evidence_images(self.session).items():images[f'participant/sample/{number}.png']=png(image)
        else:
            participant={'phase':'WAITING','wording':self.config['wording'],'history':[],'available':False,'can_finish':False}
            research={};images={}
        research.update(setup=setup,error=self.error,busy=self.busy,revision=self.revision)
        if preview_context:
            research.update(preview_fps=self.preview_fps,preview_error=self.preview_error)
        participant['revision']=self.revision
        with self.lock:
            participant['sample_action_pending']=self.participant_sample_pending
            if preview_context and self.preview_context and self.preview_context[0] is preview_context[0]:
                images.update({k:v for k,v in self.images.items() if k.endswith('/frame.jpg')})
            self.preview_context=preview_context
            self.snapshots={'participant':participant,'researcher':research};self.images=images

    def run_preview(self):
        """JPEG production is independent of both study commands and ML inference."""
        last=None
        while not self.stop.is_set():
            started=time.monotonic()
            with self.lock:context=self.preview_context
            if context:
                runtime,markers,show_spatial_context=context
                packet=runtime.source.latest()
                key=(id(runtime),packet.frame.index if packet else -1)
                if key!=last:
                    try:
                        image=packet.frame.image.copy() if packet else runtime.frame.image.copy()
                        if show_spatial_context:
                            image=spatial_context_image(image,runtime.components,markers)
                        research=runtime.research_image()
                        encoded={}
                        for role,view in [('participant',image),('researcher',research)]:
                            ok,data=cv2.imencode('.jpg',view,[cv2.IMWRITE_JPEG_QUALITY,85])
                            if not ok:raise OSError('Cannot encode camera preview')
                            encoded[f'{role}/frame.jpg']=data.tobytes()
                        with self.lock:
                            # A just-prepared trial must never inherit the previous
                            # condition's spatial markers or camera images.
                            if self.preview_context and self.preview_context[0] is runtime:
                                self.images.update(encoded)
                                now=time.monotonic()
                                if self.preview_started is None:self.preview_started=now
                                self.preview_count+=1
                                if now>self.preview_started:self.preview_fps=(self.preview_count-1)/(now-self.preview_started)
                                self.preview_error=''
                        last=key
                    except Exception as exc:self.preview_error=f'{type(exc).__name__}: {exc}'
            self.stop.wait(max(.001,1/30-(time.monotonic()-started)))

    def dispatch(self,actor,command,data):
        if actor=='participant' and command not in PARTICIPANT_ACTIONS:
            raise ValueError('Participant action is not available')
        if command=='setup':
            if self.session: raise ValueError('A session is already open')
            scenario=data.get('scenario_id')
            order=None
            if data.get('order'):
                order=[{'condition':v.strip().upper(),'scenario_id':scenario} for v in data['order'].split(',')]
                validate_order(order,self.config['scenarios'])
            elif scenario:
                assigned=self.config.get('participant_orders',{}).get(data['participant_id'],self.config['order'])
                order=[{**row,'scenario_id':scenario} for row in assigned]
            self.session=StudySession(self.config,data['participant_id'],data.get('mode','dry-run'),
                                      output=data.get('output_dir') or None,order=order,notes=data.get('notes',''))
            self.session.prepare_trial()
            return
        s=self.session
        if not s: raise ValueError('Researcher must create a session first')
        if command=='prepare':s.prepare_trial()
        elif command=='begin':s.begin()
        elif command=='sample_start':s.sample_start(actor)
        elif command=='sample_complete':s.sample_complete()
        elif command=='accept':s.sample_review(True)
        elif command=='reject':s.sample_review(False)
        elif command=='cancel_sample':s.sample_cancel()
        elif command=='finish':s.finish_sampling()
        elif command=='decision':s.decide(data.get('decision'))
        elif command=='confidence':s.confidence(data.get('percent'))
        elif command=='cancel_trial':s.cancel_trial()
        elif command=='note':s.note(data.get('text'))
        elif command=='key':
            if not s.runtime or s.trial.phase not in {'PREPARING','SAMPLING'}: raise ValueError('Tracking controls are unavailable now')
            s.runtime.key(int(data['key']));s.action('tracking_key',key=int(data['key']))
        elif command in {'camera_freeze','camera_workspace','camera_reopen','camera_load_masks'}:
            if not getattr(s.runtime,'live_preview',False) or s.trial.phase not in {'PREPARING','SAMPLING'}:
                raise ValueError('Camera setup is unavailable now')
            if command=='camera_freeze':s.runtime.freeze_setup()
            elif command=='camera_workspace':s.runtime.define_workspace(data['xywh'])
            elif command=='camera_reopen':s.runtime.reopen()
            else:s.runtime.load_masks(data['path'])
            s.action(command,**data)
        elif command=='mouse':
            if not s.runtime or s.trial.phase not in {'PREPARING','SAMPLING'}: raise ValueError('Tracking controls are unavailable now')
            x,y=int(data['x']),int(data['y'])
            if data.get('manual'):
                if hasattr(s.runtime,'app'):
                    point=s.runtime.app.ui.image_position(x,y)
                    if point is None: raise ValueError('Click inside the AFTER meal image')
                    x,y=point
                elif hasattr(s.runtime,'research_position'):x,y=s.runtime.research_position(x,y)
                s.runtime.manual(x,y);s.action('manual_association',x=x,y=y)
            elif hasattr(s.runtime,'mouse'):s.runtime.mouse(x,y);s.action('tracking_mouse',x=x,y=y)
        else:raise ValueError('Unknown action')

    def run(self):
        self.preview_worker.start()
        try:
            while not self.stop.is_set():
                try:actor,command,data=self.queue.get(timeout=.10)
                except Empty:
                    try:
                        if self.session and self.session.runtime and self.session.trial.phase in {'PREPARING','SAMPLING'}:
                            before=self.session.runtime.frame.index
                            self.session.runtime.tick()
                            # Publish after each tracked frame, independent of video FPS.
                            if self.session.runtime.frame.index!=before or getattr(self.session.runtime,'live_preview',False):self.publish()
                    except Exception as exc:
                        self.error=f'{type(exc).__name__}: {exc}'
                        if self.session and self.session.runtime:self.session.runtime.pause()
                        self.publish()
                    continue
                self.busy=True
                with self.lock:
                    self.revision+=1
                    self.snapshots['researcher']['busy']=True
                    self.snapshots['researcher']['revision']=self.revision
                    if command in SAMPLE_CAPTURE_ACTIONS:
                        self.participant_sample_pending=True
                        self.snapshots['participant']['sample_action_pending']=True
                        self.snapshots['participant']['revision']=self.revision
                try:
                    if self.session:
                        self.session.action('ui_request',actor,command=command,
                                            requested_wall_time=data.pop('_requested_wall_time',None))
                    self.dispatch(actor,command,data);self.error=''
                except Exception as exc:
                    self.error=f'{type(exc).__name__}: {exc}'
                    if self.session:self.session.action('action_error',actor,command=command,error=self.error)
                finally:
                    self.busy=False
                    if command in SAMPLE_CAPTURE_ACTIONS:
                        with self.lock:self.participant_sample_pending=False
                    self.publish();self.queue.task_done()
        finally:
            self.stop.set()
            self.preview_worker.join(3.)
            if self.session:self.session.close()


def make_server(host,port=0):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send(self,status,body,kind='application/json'):
            self.send_response(status);self.send_header('Content-Type',kind)
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def role(self):
            token=self.headers.get('X-Study-Token','')
            return next((role for role,key in host.tokens.items() if secrets.compare_digest(token,key)),None)
        def do_GET(self):
            path=self.path.split('?',1)[0].strip('/')
            if path in {'participant','researcher'}:
                return self.send(200,(Path(__file__).parent/'experiment_ui.html').read_bytes(),'text/html; charset=utf-8')
            role=self.role()
            if not role or not path.startswith(role+'/'):return self.send(403,b'{"error":"forbidden"}')
            with host.lock:
                if path==role+'/state':body=json.dumps(host.snapshots[role],allow_nan=False).encode();kind='application/json'
                elif path in host.images:body=host.images[path];kind='image/jpeg' if path.endswith('.jpg') else 'image/png'
                else:return self.send(404,b'{"error":"not found"}')
            self.send(200,body,kind)
        def do_POST(self):
            role=self.role()
            if role is None or self.path!=f'/{role}/action':return self.send(403,b'{"error":"forbidden"}')
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=16384:raise ValueError('Invalid request size')
                body=json.loads(self.rfile.read(length))
                command=body['command']
                if role=='participant' and command not in PARTICIPANT_ACTIONS:
                    return self.send(403,b'{"error":"forbidden"}')
                data=body.get('data',{})
                if not isinstance(data,dict):raise ValueError('Action data must be a mapping')
                data['_requested_wall_time']=utc_now()
                if role=='participant' and command in SAMPLE_CAPTURE_ACTIONS:
                    with host.lock:
                        duplicate=host.participant_sample_pending
                        if not duplicate:
                            host.participant_sample_pending=True
                            host.revision+=1
                            host.snapshots['participant'].update(sample_action_pending=True,revision=host.revision)
                    if duplicate:return self.send(409,b'{"error":"request pending"}')
                host.queue.put((role,command,data))
                self.send(202,b'{"queued":true}')
            except (ValueError,KeyError,TypeError):self.send(400,b'{"error":"invalid action"}')
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)


def serve(config,session=None,port=8765,open_browser=True):
    host=StudyHost(config,session);server=make_server(host,port)
    base=f'http://127.0.0.1:{server.server_address[1]}'
    print(f'Researcher: {base}/researcher#{host.tokens["researcher"]}',flush=True)
    print(f'Participant: {base}/participant#{host.tokens["participant"]}',flush=True)
    host.worker.start()
    if session and not session.trial and session.record.status!='complete':
        host.queue.put(('researcher','prepare',{}))
    if open_browser:webbrowser.open(f'{base}/researcher#{host.tokens["researcher"]}')
    try:server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt:pass
    finally:
        host.stop.set();server.server_close();host.worker.join()
