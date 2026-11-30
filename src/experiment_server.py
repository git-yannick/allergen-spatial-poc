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
from types import SimpleNamespace

import cv2

from .experiment import StudySession, validate_order
from .data_logger import utc_now
from .experiment_presentation import participant_state, participant_image, researcher_state, evidence_images, participant_markers, spatial_context_image
from .researcher_sampling import remember_automatic, record_override
from .researcher_setup import meal_configuration

PARTICIPANT_ACTIONS={'sample_start','sample_complete','finish','decision','confidence'}
SAMPLE_CAPTURE_ACTIONS={'sample_start','sample_complete'}


def png(image):
    ok,data=cv2.imencode('.png',image)
    if not ok: raise OSError('Cannot encode study display')
    return data.tobytes()


def review_image(view):
    if len(view)==5:
        from .sample_assignment import assignment_image
        return assignment_image(view)
    from .completed_sample_review import correction_image
    return correction_image(view)


class StudyHost:
    def __init__(self,config,session=None,setup_mode='dry-run',preview_factory=None):
        self.config,self.session=config,session
        self.setup_mode=setup_mode;self.preview_factory=preview_factory
        self.setup_camera=None;self.setup_preview=None;self.preview_scenario=None
        self.tokens={role:secrets.token_urlsafe(24) for role in ('participant','researcher')}
        self.view_tokens={condition:secrets.token_urlsafe(24) for condition in ('A','B')}
        self.queue=Queue();self.stop=threading.Event();self.lock=threading.Lock()
        self.error='';self.busy=False;self.revision=0
        self.participant_sample_pending=False
        self.action_feedback=None;self.action_sequence=0
        self.snapshots={};self.images={}
        self.preview_context=None
        self.preview_error=''
        self.preview_count=0;self.preview_started=None;self.preview_fps=0.
        self.publish()
        self.worker=threading.Thread(target=self.run,name='study-runtime',daemon=True)
        self.preview_worker=threading.Thread(target=self.run_preview,name='study-camera-preview',daemon=True)

    def publish(self):
        self.revision+=1
        configuration=self.session.record.config if self.session else self.config
        setup={'scenarios':list(configuration['scenarios']),'output_dir':self.config['output_dir'],
               'default_mode':self.setup_mode,'conditions':[row['condition'] for row in self.config['order']],
               'default_scenario':self.config['order'][0]['scenario_id'],
               'custom_meal_supported':True,
               'experiment_setup_version':14,
               'sample_review_mode':configuration.get('sample_review_mode','assisted' if self.setup_mode=='webcam' else 'manual'),
               'surface_changes_enabled':configuration.get('surface_changes_enabled', False),
               'participant_orders':{key:[row['condition'] for row in value] for key,value in self.config.get('participant_orders',{}).items()},
               'scenario_details':{key:dict(name=value.get('name',key),foods=value['components'],food_truth=value.get('food_truth',{}),sensor_plan=value.get('sensor_plan'),seed=value.get('seed',7)) for key,value in configuration['scenarios'].items()}}
        preview_context=None
        if self.session:
            participant=participant_state(self.session)
            views={condition:participant_state(self.session,condition) for condition in ('A','B')}
            research=researcher_state(self.session)
            research['participant_link']=dict(path='/participant#'+self.tokens['participant'],
                participant_id=self.session.record.participant_id,session_id=self.session.record.session_id,
                trial_id=self.session.trial.trial_id if self.session.trial else None,
                condition=self.session.trial.condition if self.session.trial else None)
            research['participant_links']={condition:dict(path='/participant#'+self.view_tokens[condition],
                participant_id=self.session.record.participant_id,session_id=self.session.record.session_id,
                trial_id=self.session.trial.trial_id if self.session.trial else None,
                condition=condition,trial_condition=self.session.trial.condition if self.session.trial else None)
                for condition in ('A','B')}
            live=bool(getattr(self.session.runtime,'live_preview',False))
            correction=(self.session.sample_assignment.view() if self.session.sample_assignment else
                        self.session.sample_correction.view() if self.session.sample_correction else None)
            images={} if live else {'participant/frame.png':png(participant_image(self.session))}
            if self.session.runtime:
                assignment=self.session.sample_assignment
                if assignment and assignment.state()['reference_available']:
                    images['researcher/assignment-reference.png']=png(assignment.reference_image())
                if live:
                    preview_context=(self.session.runtime,deepcopy(participant_markers(self.session,'B')),participant['spatial_context'],correction,self.session.surface_view(),self.session.ground_truth_overlay())
                else:
                    images['researcher/frame.png']=png(self.session.runtime.research_image())
                    if correction:
                        images['researcher/frame.png']=png(review_image(correction))
                    elif self.session.ground_truth_overlay() is not None:
                        from .local_ground_truth import researcher_overlay
                        images['researcher/frame.png']=png(researcher_overlay(self.session.runtime.research_image(),self.session.ground_truth_overlay()))
                    images['participant_B/frame.png']=png(participant_image(self.session,'B'))
                p=self.session.runtime.sampler.pending
                if p and p.after:
                    path=self.session.logger.path/f'sampling/sample_{p.sample_id:03d}/debug.png'
                    if path.exists():images['researcher/debug.png']=path.read_bytes()
            for number,image in evidence_images(self.session).items():images[f'participant/sample/{number}.png']=png(image)
            for number,image in evidence_images(self.session,'B').items():images[f'participant_B/sample/{number}.png']=png(image)
        else:
            participant={'phase':'WAITING','wording':self.config['wording'],'history':[],'available':False,'can_finish':False}
            views={condition:deepcopy(participant) for condition in ('A','B')}
            research={'live_preview':bool(self.setup_camera),
                      'camera_diagnostics':dict(camera=self.setup_camera.metadata()) if self.setup_camera else None};images={}
            if self.setup_preview:preview_context=(self.setup_preview,[],False,None,None,None)
        research.update(setup=setup,error=self.error,busy=self.busy,revision=self.revision)
        research['action_feedback']=deepcopy(self.action_feedback)
        if preview_context:
            research.update(preview_fps=self.preview_fps,preview_error=self.preview_error)
        participant['revision']=self.revision
        with self.lock:
            participant['sample_action_pending']=self.participant_sample_pending
            for view in views.values():view.update(revision=self.revision,sample_action_pending=self.participant_sample_pending)
            if preview_context and self.preview_context and self.preview_context[0] is preview_context[0]:
                images.update({k:v for k,v in self.images.items() if k.endswith('/frame.jpg')})
            self.preview_context=preview_context
            self.snapshots={'participant':participant,'researcher':research,
                            **{'participant_'+condition:view for condition,view in views.items()}};self.images=images

    def open_setup_camera(self,scenario_id=None):
        if self.session:raise ValueError('The current session already owns its camera')
        scenario_id=scenario_id or self.config['order'][0]['scenario_id']
        if scenario_id not in self.config['scenarios']:raise ValueError('Choose a configured scenario')
        if self.setup_camera:
            with self.lock:self.preview_context=None
            self.setup_camera.close()
        from .live_cutie import load_live_config
        from .camera_source import CameraSource
        scenario=self.config['scenarios'][scenario_id]
        camera=deepcopy(load_live_config(scenario.get('camera_config',Path(__file__).resolve().parent.parent/'configs/live_camera.yaml'))['camera'])
        camera.update(scenario.get('camera_overrides',{}))
        self.setup_camera=self.preview_factory(camera) if self.preview_factory else CameraSource(camera)
        source=self.setup_camera
        self.setup_preview=SimpleNamespace(source=source,research_image=lambda:source.latest().frame.image.copy())
        self.preview_scenario=scenario_id
        self.setup_camera.start()

    def run_preview(self):
        """JPEG production is independent of both study commands and ML inference."""
        last=None
        while not self.stop.is_set():
            started=time.monotonic()
            with self.lock:context=self.preview_context
            if context:
                runtime,markers,show_spatial_context,correction,surfaces,ground_truth=context
                packet=runtime.source.latest()
                key=(id(runtime),packet.frame.index if packet else -1,self.revision,id(surfaces))
                if key!=last:
                    try:
                        raw=packet.frame.image.copy() if packet else runtime.frame.image.copy()
                        spatial=spatial_context_image(raw,runtime.components,markers,surfaces) if hasattr(runtime,'components') else raw
                        image=spatial if show_spatial_context else raw
                        research=runtime.research_image(surfaces=surfaces) if surfaces is not None and not correction else runtime.research_image()
                        if correction:
                            research=review_image(correction)
                        elif ground_truth is not None:
                            from .local_ground_truth import researcher_overlay
                            research=researcher_overlay(research,ground_truth)
                        encoded={}
                        for role,view in [('participant',image),('researcher',research)]:
                            ok,data=cv2.imencode('.jpg',view,[cv2.IMWRITE_JPEG_QUALITY,85])
                            if not ok:raise OSError('Cannot encode camera preview')
                            encoded[f'{role}/frame.jpg']=data.tobytes()
                        if show_spatial_context:encoded['participant_B/frame.jpg']=encoded['participant/frame.jpg']
                        else:
                            ok,data=cv2.imencode('.jpg',spatial,[cv2.IMWRITE_JPEG_QUALITY,85])
                            if not ok:raise OSError('Cannot encode spatial participant view')
                            encoded['participant_B/frame.jpg']=data.tobytes()
                        with self.lock:
                            # A just-prepared trial must never inherit the previous
                            # condition's spatial markers or camera images.
                            if self.preview_context is context:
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
        if command=='preview_camera':
            self.open_setup_camera(data.get('scenario_id'));return
        if command=='setup':
            if self.session: raise ValueError('A session is already open')
            scenario=data.get('scenario_id')
            order=None
            condition=data.get('condition','configured')
            if condition not in {'configured','A','B'}:raise ValueError('Choose condition A, B or the configured study order')
            if condition in {'A','B'}:
                if data.get('order'):raise ValueError('Choose either a single condition or an advanced study-order override')
                scenario=scenario or self.config['order'][0]['scenario_id']
                order=[dict(condition=condition,scenario_id=scenario)]
            elif data.get('order'):
                order=[{'condition':v.strip().upper(),'scenario_id':scenario} for v in data['order'].split(',')]
                validate_order(order,self.config['scenarios'])
            elif scenario:
                assigned=self.config.get('participant_orders',{}).get(data['participant_id'],self.config['order'])
                order=[{**row,'scenario_id':scenario} for row in assigned]
            mode=data.get('mode',self.setup_mode)
            expected=scenario or (order or self.config.get('participant_orders',{}).get(data['participant_id'],self.config['order']))[0]['scenario_id']
            session_config=meal_configuration(self.config,expected,data,mode)
            sources=[]
            if self.setup_camera and mode=='webcam' and expected==self.preview_scenario:sources=[self.setup_camera]
            from .experiment_runtime import create_runtime
            def factory(mode,scenario,sensor,logger):
                if mode=='webcam' and sources:
                    from .camera_runtime import CameraRuntime
                    source=sources.pop()
                    try:return CameraRuntime(scenario,sensor,logger,source=source)
                    except Exception:source.close();raise
                return create_runtime(mode,scenario,sensor,logger)
            self.session=StudySession(session_config,data['participant_id'],mode,
                                      output=data.get('output_dir') or None,order=order,notes=data.get('notes',''),runtime_factory=factory)
            if self.setup_camera:
                with self.lock:self.preview_context=None
                if not sources:self.setup_camera.close()
                self.setup_camera=self.setup_preview=None
            self.session.prepare_trial()
            return
        s=self.session
        if not s: raise ValueError('Researcher must create a session first')
        if command=='prepare':s.prepare_trial()
        elif command.startswith('ground_truth_'):s.update_ground_truth(command.removeprefix('ground_truth_'),data)
        elif command=='begin':s.begin()
        elif command=='surface_changes':s.set_surface_changes(data.get('enabled'))
        elif command=='sample_start':s.sample_start(actor)
        elif command=='sample_complete':
            s.sample_complete();remember_automatic(s.runtime.sampler)
        elif command.startswith('assignment_'):
            review=s.sample_assignment
            if review is None:raise ValueError('No sample is awaiting assignment review')
            if command=='assignment_food':review.choose_food(data['component_id'])
            elif command=='assignment_location_start':review.change_location()
            elif command=='assignment_location':review.click(int(data['x']),int(data['y']))
            elif command=='assignment_identity':review.choose_identity(data['subregion_id'])
            elif command=='assignment_reference':review.choose_reference(data['subregion_id'])
            else:raise ValueError('Unknown sample review action')
            s.action(command,sample_id=review.pending.sample_id)
        elif command=='sample_correction_open':s.open_sample_correction(data['sample_id'])
        elif command=='sample_correction_close':s.close_sample_correction()
        elif command=='sample_override' and data.get('sample_id') is not None:
            s.correct_completed_sample(data['sample_id'],data['x'],data['y'],data.get('component_id'),data.get('subregion_id'))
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
            if int(data['key']) in {ord('e'),ord('f')}:s.close_sample_correction()
            s.tracking_key(int(data['key']))
        elif command in {'camera_freeze','camera_workspace','camera_reopen','camera_load_masks','camera_restart_detection',
                         'camera_detect_foods','camera_edit_component','camera_review_masks'}:
            if not getattr(s.runtime,'live_preview',False) or s.trial.phase not in {'PREPARING','SAMPLING'}:
                raise ValueError('Camera setup is unavailable now')
            if s.ground_truth_setup and s.ground_truth_setup.drawing and command not in {'camera_review_masks','camera_restart_detection'}:
                raise ValueError('Save or cancel the allergen area before editing food regions')
            if command=='camera_freeze':
                s.close_sample_correction();s.runtime.freeze_setup()
            elif command=='camera_restart_detection':
                if s.trial.phase!='PREPARING':raise ValueError('Restart detection during initial meal preparation, before tracking')
                s.runtime.restart_food_detection();s.close_sample_correction()
            elif command=='camera_workspace':s.runtime.define_workspace(data['xywh'])
            elif command=='camera_reopen':s.runtime.reopen()
            elif command=='camera_detect_foods':s.runtime.detect_foods(data.get('component_id'))
            elif command=='camera_edit_component':s.runtime.edit_component(data['component_id'],data.get('mode','replace'))
            elif command=='camera_review_masks':s.runtime.review_masks(data.get('component_id'))
            else:s.runtime.load_masks(data['path'])
            if command in {'camera_freeze','camera_load_masks','camera_detect_foods','camera_edit_component','camera_restart_detection'}:
                s.invalidate_ground_truth(clear=command in {'camera_freeze','camera_restart_detection'})
            s.action(command,**data)
        elif command in {'mouse','sample_override'}:
            if not s.runtime or s.trial.phase not in {'PREPARING','SAMPLING'}: raise ValueError('Tracking controls are unavailable now')
            x,y=int(data['x']),int(data['y'])
            if s.ground_truth_setup and s.ground_truth_setup.drawing and command=='mouse':
                raise ValueError('Use the allergen-area drawing controls before editing food regions')
            if data.get('manual') or command=='sample_override':
                if s.sample_assignment:
                    review=s.sample_assignment
                    if not review.editing_location:review.change_location()
                    review.click(x,y)
                    if data.get('component_id'):review.choose_food(data['component_id'])
                    if data.get('subregion_id'):review.choose_identity(data['subregion_id'])
                    s.action('assignment_location',sample_id=review.pending.sample_id)
                    return
                remember_automatic(s.runtime.sampler)
                if hasattr(s.runtime,'app'):
                    point=s.runtime.app.ui.image_position(x,y)
                    if point is None: raise ValueError('Click inside the AFTER meal image')
                    x,y=point
                elif hasattr(s.runtime,'research_position'):x,y=s.runtime.research_position(x,y)
                if data.get('component_id'):s.runtime.sampler.manual_select(data['component_id'],(x,y))
                else:s.runtime.manual(x,y)
                if data.get('subregion_id'):s.runtime.sampler.pending.analysis.metadata['subregion_override']=data['subregion_id']
                else:s.runtime.sampler.pending.analysis.metadata.pop('subregion_override',None)
                record_override(s.runtime.sampler)
                s.action('manual_association',x=x,y=y)
            elif hasattr(s.runtime,'mouse'):s.runtime.mouse(x,y);s.action('tracking_mouse',x=x,y=y)
        else:raise ValueError('Unknown action')

    def run(self):
        self.preview_worker.start()
        try:
            if not self.session and self.setup_mode=='webcam':
                try:self.open_setup_camera()
                except Exception as exc:self.error=f'Camera not available: {exc}'
                self.publish()
            while not self.stop.is_set():
                try:actor,command,data=self.queue.get(timeout=.10)
                except Empty:
                    try:
                        if self.session and self.session.runtime and self.session.trial.phase in {'PREPARING','SAMPLING'}:
                            before=self.session.runtime.frame.index
                            self.session.runtime.tick()
                            self.session.observe_ground_truth()
                            self.session.observe_surfaces()
                            # Publish after each tracked frame, independent of video FPS.
                            if self.session.runtime.frame.index!=before or getattr(self.session.runtime,'live_preview',False):self.publish()
                        elif self.setup_preview:self.publish()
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
                        for key in ('participant','participant_A','participant_B'):
                            self.snapshots[key].update(sample_action_pending=True,revision=self.revision)
                try:
                    if self.session:
                        view=data.pop('_participant_view',None)
                        self.session.action('ui_request',actor,command=command,
                                            presentation_condition=view or (self.session.trial.condition if actor=='participant' and self.session.trial else None),
                                            requested_wall_time=data.pop('_requested_wall_time',None))
                    self.dispatch(actor,command,data);self.error=''
                    if actor=='researcher':
                        self.action_sequence+=1
                        labels={'setup':'Session prepared. Position the meal and prepare its food regions.',
                            'begin':'Trial started.','prepare':'Next trial prepared.','cancel_trial':'Trial cancelled.',
                            'sample_start':'Before image captured.','sample_complete':'Sample processed.',
                            'accept':'Sample confirmed.','reject':'Sample rejected.','cancel_sample':'Sample cancelled.',
                            'assignment_food':'Food updated. Check the location, then select Looks correct.',
                            'assignment_location_start':'Click where the sample was taken in the captured BEFORE image.',
                            'assignment_location':'Location selected. Check the summary, then select Looks correct.',
                            'assignment_identity':'Captured piece identity updated. Check the summary before confirming.',
                            'assignment_reference':'Original food area matched. Check the sample, then select Looks correct.',
                            'camera_freeze':'Frame frozen. Detect and review the food regions.',
                            'camera_detect_foods':'Detecting food regions…','camera_review_masks':'Food regions accepted.',
                            'camera_restart_detection':'New frame captured. Detecting all foods again; review masks and allergen locations afterwards.',
                            'camera_edit_component':'Click around the selected food, then Save region.',
                            'ground_truth_confirm':'Ground truth ready. Start tracking when ready.',
                            'ground_truth_draw':'Click around the allergen area on the frozen meal image.',
                            'ground_truth_save':'Allergen area saved. Confirm ground truth before tracking.',
                            'ground_truth_clear':'Allergen area cleared.',
                            'ground_truth_cancel':'Allergen-area drawing cancelled.',
                            'ground_truth_trial':'Allergen scenario updated.',
                            'sample_override':'Sample association updated.',
                            'sample_correction_open':'Editing the captured sample. Changes update the existing result without another measurement.',
                            'sample_correction_close':'Sample correction closed.',
                            'surface_changes':'Surface appearance visualization updated.',
                            'finish':'Sampling finished. The participant can now make their decision.'}
                        keys={97:'Masks accepted. Waiting for tracking.',112:'Tracking pause/resume updated.',
                              13:'Region saved.',120:'Drawing cancelled.',9:'Selected food changed.'}
                        message=keys.get(data.get('key'),'Mask control completed.') if command=='key' else labels.get(command,'Action completed.')
                        if command=='camera_edit_component' and data.get('mode')=='subtract':
                            message='Outline the unwanted area of this food, then Save removal. Other foods stay unchanged.'
                        self.action_feedback=dict(sequence=self.action_sequence,command=command,ok=True,message=message)
                except Exception as exc:
                    self.error=f'{type(exc).__name__}: {exc}'
                    if actor=='researcher':
                        self.action_sequence+=1
                        self.action_feedback=dict(sequence=self.action_sequence,command=command,ok=False,message=self.error)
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
            if self.setup_camera:self.setup_camera.close()


def make_server(host,port=0):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send(self,status,body,kind='application/json'):
            self.send_response(status);self.send_header('Content-Type',kind)
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def role(self):
            token=self.headers.get('X-Study-Token','')
            role=next((role for role,key in host.tokens.items() if secrets.compare_digest(token,key)),None)
            return role or ('participant' if self.view() else None)
        def view(self):
            token=self.headers.get('X-Study-Token','')
            return next((view for view,key in host.view_tokens.items() if secrets.compare_digest(token,key)),None)
        def do_GET(self):
            path=self.path.split('?',1)[0].strip('/')
            if path in {'participant','researcher'}:
                return self.send(200,(Path(__file__).parent/'experiment_ui.html').read_bytes(),'text/html; charset=utf-8')
            role=self.role()
            view=self.view()
            if not role or not path.startswith(role+'/'):return self.send(403,b'{"error":"forbidden"}')
            with host.lock:
                if path==role+'/state':body=json.dumps(host.snapshots['participant_'+view if view else role],allow_nan=False).encode();kind='application/json'
                else:
                    if view=='A':return self.send(404,b'{"error":"no spatial view"}')
                    resource=path.replace('participant/','participant_B/',1) if view=='B' else path
                    if resource not in host.images:return self.send(404,b'{"error":"not found"}')
                    body=host.images[resource];kind='image/jpeg' if path.endswith('.jpg') else 'image/png'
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
                data['_participant_view']=self.view()
                if role=='participant' and command in SAMPLE_CAPTURE_ACTIONS:
                    with host.lock:
                        duplicate=host.participant_sample_pending
                        if not duplicate:
                            host.participant_sample_pending=True
                            host.revision+=1
                            for key in ('participant','participant_A','participant_B'):
                                host.snapshots[key].update(sample_action_pending=True,revision=host.revision)
                    if duplicate:return self.send(409,b'{"error":"request pending"}')
                host.queue.put((role,command,data))
                self.send(202,b'{"queued":true}')
            except (ValueError,KeyError,TypeError):self.send(400,b'{"error":"invalid action"}')
    return ThreadingHTTPServer(('127.0.0.1',port),Handler)


def serve(config,session=None,port=8765,open_browser=True,setup_mode='dry-run'):
    host=StudyHost(config,session,setup_mode);server=make_server(host,port)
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
