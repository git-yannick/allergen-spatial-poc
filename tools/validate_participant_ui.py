"""Model-free browser validation and screenshots of the shared participant UI.

Uses installed Chrome's local DevTools protocol through the Python standard
library. No new runtime/frontend dependency, physical camera or ML is required.
"""
import argparse
import base64
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
import urllib.parse
import urllib.request

import cv2
import numpy as np

from src.experiment import StudySession, load_study
from src.experiment_runtime import DryRunRuntime
from src.experiment_presentation import participant_markers
from src.experiment_server import StudyHost, make_server


class ChromePage:
    """Small synchronous CDP client for this optional local screenshot tool."""
    def __init__(self, executable, url):
        self.profile=tempfile.TemporaryDirectory(prefix='participant-ui-chrome-')
        self.process=None;self.socket=None;self.request_id=0
        try:
            self.process=subprocess.Popen([str(executable),'--headless','--disable-gpu',
                '--disable-background-networking','--no-first-run','--no-default-browser-check',
                '--force-device-scale-factor=1','--remote-debugging-port=0',
                f'--user-data-dir={self.profile.name}','about:blank'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            port_file=Path(self.profile.name)/'DevToolsActivePort'
            deadline=time.monotonic()+15
            while not port_file.exists():
                if time.monotonic()>deadline or self.process.poll() is not None:raise RuntimeError('Chrome DevTools did not start')
                time.sleep(.05)
            port=int(port_file.read_text().splitlines()[0])
            pages=json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list',timeout=3))
            target=next(p for p in pages if p['type']=='page')
            ws=urllib.parse.urlsplit(target['webSocketDebuggerUrl'])
            self.socket=socket.create_connection((ws.hostname,ws.port),timeout=15)
            key=base64.b64encode(os.urandom(16)).decode()
            request=f'GET {ws.path} HTTP/1.1\r\nHost: {ws.netloc}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n'
            self.socket.sendall(request.encode());response=b''
            while b'\r\n\r\n' not in response:response+=self.socket.recv(1)
            expected=base64.b64encode(hashlib.sha1((key+'258EAFA5-E914-47DA-95CA-C5AB0DC85B11').encode()).digest())
            if not response.startswith(b'HTTP/1.1 101') or expected not in response:raise RuntimeError('Chrome websocket handshake failed')
            self.call('Page.enable');self.call('Runtime.enable')
            self.call('Emulation.setDeviceMetricsOverride',dict(width=1280,height=800,deviceScaleFactor=1,mobile=False))
            self.call('Page.navigate',dict(url=url))
        except Exception:
            self.close();raise

    def _read(self, size):
        value=b''
        while len(value)<size:
            chunk=self.socket.recv(size-len(value))
            if not chunk:raise OSError('Chrome websocket closed')
            value+=chunk
        return value

    def _send(self, payload, opcode=1):
        mask=os.urandom(4);size=len(payload)
        header=bytes([0x80|opcode])
        header+=bytes([0x80|size]) if size<126 else bytes([0x80|126])+struct.pack('!H',size) if size<65536 else bytes([0x80|127])+struct.pack('!Q',size)
        self.socket.sendall(header+mask+bytes(v^mask[i%4] for i,v in enumerate(payload)))

    def _message(self):
        chunks=[]
        while True:
            a,b=self._read(2);size=b&127
            if size==126:size=struct.unpack('!H',self._read(2))[0]
            elif size==127:size=struct.unpack('!Q',self._read(8))[0]
            mask=self._read(4) if b&128 else None
            payload=self._read(size)
            if mask:payload=bytes(v^mask[i%4] for i,v in enumerate(payload))
            if a&15==8:raise OSError('Chrome websocket closed')
            if a&15==9:self._send(payload,10);continue
            if a&15==10:continue
            chunks.append(payload)
            if a&128:return json.loads(b''.join(chunks))

    def call(self, method, params=None):
        self.request_id+=1;identifier=self.request_id
        self._send(json.dumps(dict(id=identifier,method=method,params=params or {})).encode())
        while True:
            result=self._message()
            if result.get('id')==identifier:
                if 'error' in result:raise RuntimeError(result['error'])
                return result.get('result',{})

    def evaluate(self, expression):
        result=self.call('Runtime.evaluate',dict(expression=expression,returnByValue=True,awaitPromise=True))
        if 'exceptionDetails' in result:raise RuntimeError(result['exceptionDetails'])
        return result.get('result',{}).get('value')

    def wait(self, expression, timeout=10):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            if self.evaluate(expression):return
            time.sleep(.04)
        raise RuntimeError(f'Browser condition timed out: {expression}')

    def close(self):
        if self.socket:self.socket.close();self.socket=None
        if self.process:
            self.process.terminate()
            try:self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=5)
        self.profile.cleanup()


def fixture_config(output, meal_image=None):
    config=load_study('configs/study_pilot.yaml')
    config['output_dir']=str((output/'sessions').resolve())
    base=config['scenarios']['meal_01']
    base['sensor_sequence']=['POSITIVE','NEGATIVE'];base['exhausted_result']='NEGATIVE'
    if meal_image:
        image=cv2.imread(str(meal_image))
        if image is None:raise ValueError(f'Cannot read fixture meal image: {meal_image}')
        # Screenshot-only RGB fixture. Rectangles are not model segmentations.
        image=cv2.resize(image,(640,360),interpolation=cv2.INTER_AREA)
        path=output/'fixture_meal.png'
        if not cv2.imwrite(str(path),image):raise OSError('Cannot write screenshot fixture')
        base.update(image=str(path.resolve()),components=['rice','tofu','broccoli'],
            dry_run_boxes=[[340,70,470,220],[205,240,415,330],[140,65,265,190]],
            dry_run_positions=[[205,140],[400,140],[300,280]])
    config['scenarios']['invalid_fixture']=deepcopy(base)
    config['scenarios']['invalid_fixture']['sensor_sequence']=['INVALID']
    config['order']=[dict(condition='A',scenario_id='meal_01'),dict(condition='B',scenario_id='meal_01'),
                     dict(condition='A',scenario_id='meal_01'),dict(condition='A',scenario_id='invalid_fixture')]
    return config


def validate(args):
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    config=fixture_config(output,args.meal_image)
    cached_components=None
    if args.tracking_results:
        from src.benchmarking.real_video import DiskTrackingFrames
        summary=json.loads((args.tracking_results/'summary.json').read_text())
        cached_components=DiskTrackingFrames(args.tracking_results/'tracking_frames',summary['context'])[0]
    def runtime_factory(mode,scenario,sensor,logger):
        runtime=DryRunRuntime(scenario,sensor,logger)
        if cached_components is not None:
            if [c.label for c in cached_components]!=scenario['components']:
                raise ValueError('Cached fixture labels must match the screenshot scenario')
            if any(c.mask.shape!=runtime.image.shape[:2] for c in cached_components):
                raise ValueError('Cached fixture masks must match the screenshot full-view RGB')
            runtime.components=[c.copy() for c in cached_components]
            logger.save_components(runtime.components,0,'cached_participant_ui_fixture')
        return runtime
    session=StudySession(config,'UI_SOFTWARE_TEST',mode='dry-run',runtime_factory=runtime_factory)
    host=StudyHost(config,session);server=make_server(host,0)
    http=threading.Thread(target=server.serve_forever,daemon=True);http.start();host.worker.start()
    page=None;report=dict(complete=False,notice='Representative software fixtures; no participant, camera, model or sensor evaluation.',screenshots=[],checks={})
    views={}
    base=f'http://127.0.0.1:{server.server_address[1]}'
    def action(command,data=None):
        request=urllib.request.Request(base+'/researcher/action',data=json.dumps(dict(command=command,data=data or {})).encode(),
                                       headers={'X-Study-Token':host.tokens['researcher']})
        with urllib.request.urlopen(request,timeout=5) as response:assert response.status==202
        deadline=time.monotonic()+10
        while host.queue.unfinished_tasks and time.monotonic()<deadline:time.sleep(.01)
        if host.queue.unfinished_tasks or host.error:raise RuntimeError(host.error or 'Study action timed out')
    def check_view():
        data=page.evaluate("""(()=>{let meal=document.getElementById('meal'),r=meal?.getBoundingClientRect(),
          start=document.querySelector('.participant-sampling')?.getBoundingClientRect(),end=document.querySelector('.participant-notice')?.getBoundingClientRect();return {
          text:document.getElementById('root').innerText,hasProgress:!!document.querySelector('progress,meter,[role=progressbar]'),
          evidence:!!document.querySelector('.evidence'),rows:[...document.querySelectorAll('#sample-history li[data-sample-id]')].map(x=>Number(x.dataset.sampleId)),
          overflow:document.documentElement.scrollWidth>innerWidth||document.documentElement.scrollHeight>innerHeight,
          camera:!!meal,spatial:!!state.spatial_context,figure:!!document.querySelector('.participant-meal'),
          sensorText:[...document.querySelectorAll('.participant-sampling,#participant-latest,.participant-history,#finish-trial,.participant-notice')].map(e=>e.innerText),
          sensorStyles:['#sample-control','#participant-latest','.participant-history','#finish-trial','.participant-help','#latest-result'].map(s=>{let c=getComputedStyle(document.querySelector(s));return ['width','height','font-family','font-size','font-weight','line-height','color','background-color','border-color','border-width','border-radius','padding','margin'].map(p=>c.getPropertyValue(p))}),
          frameRequests:performance.getEntriesByType('resource').filter(e=>new URL(e.name).pathname.startsWith('/participant/frame')).length,
          sensorRect:start&&end?{x:start.x,y:start.y,width:start.width,height:end.bottom-start.y}:null,
          rect:r?{x:r.x,y:r.y,width:r.width,height:r.height}:null};})()""")
        assert not data['hasProgress'] and not data['evidence']
        assert not re.search(r'\b(broccoli|tofu|rice|fried chicken|cutie|roi|fps|ground truth|false positive|false negative)\b|component_',data['text'],re.I),data['text']
        assert 'Progress' not in data['text']
        assert data['camera']==data['figure']==data['spatial']
        return data
    def capture(name):
        page.wait("!!document.getElementById('participant-view')")
        if session.trial.condition=='B':
            page.wait("!!document.getElementById('meal')?.complete && document.getElementById('meal').naturalWidth>0")
        time.sleep(.3) # Let the existing frame refresh consume the finalized overlay.
        for width,height in [(1280,800),(1440,900)]:
            page.call('Emulation.setDeviceMetricsOverride',dict(width=width,height=height,deviceScaleFactor=1,mobile=False))
            page.evaluate("new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))")
            page.evaluate('document.activeElement?.blur()')
            data=check_view();assert not data['overflow'],(name,width,height,'viewport overflow')
            path=output/(name+'.png') if width==1280 else output/'1440x900'/(name+'.png')
            path.parent.mkdir(exist_ok=True)
            shot=page.call('Page.captureScreenshot',dict(format='png',captureBeyondViewport=False))
            path.write_bytes(base64.b64decode(shot['data']))
            views[(name,width)]=data
            if name.startswith('condition_a'):assert data['frameRequests']==0
            report['screenshots'].append(str(path.relative_to(output)))
        page.call('Emulation.setDeviceMetricsOverride',dict(width=1280,height=800,deviceScaleFactor=1,mobile=False))
        print('Captured',name,flush=True)
    def click(identifier):
        page.wait(f"!!document.getElementById('{identifier}')&&!document.getElementById('{identifier}').disabled")
        page.evaluate(f"document.getElementById('{identifier}').click()")
    def sample(number):
        click('sample-control');page.wait("document.getElementById('sample-control')?.textContent==='Finish Sample'")
        assert session.runtime.sampler.state=='SAMPLING_STARTED'
        click('sample-control');page.wait("document.getElementById('sample-control')?.textContent==='Processing...'")
        deadline=time.monotonic()+5
        while session.runtime.sampler.state!='AWAITING_REVIEW' and time.monotonic()<deadline:time.sleep(.01)
        assert session.runtime.sampler.state=='AWAITING_REVIEW'
        assert len(participant_markers(session))==(number-1 if session.trial.condition=='B' else 0)
        assert page.evaluate("document.querySelectorAll('#sample-history li[data-sample-id]').length")==number-1
        assert session.runtime.sampler.sensor.cursors['*']==number-1
        assert page.evaluate("document.getElementById('sample-control').disabled")
        action('accept')
        page.wait(f"document.querySelectorAll('#sample-history li[data-sample-id]').length==={number}&&document.getElementById('sample-control').textContent==='Take Sample'")
    def finish():
        click('finish-trial');page.wait("state.phase==='DECISION'")
        page.evaluate("document.querySelector('button[onclick*=DO_NOT_EAT]').click()")
        page.wait("!!document.getElementById('confidence')")
        page.evaluate("(()=>{let input=document.getElementById('confidence');input.value='75';input.dispatchEvent(new Event('input',{bubbles:true}))})()")
        page.wait("!document.getElementById('submit-confidence').disabled")
        page.evaluate("document.getElementById('submit-confidence').click()")
        page.wait("state.phase==='COMPLETE'")
    try:
        action('prepare');action('begin')
        page=ChromePage(args.chrome,f'{base}/participant#{host.tokens["participant"]}')
        page.wait("!!document.getElementById('sample-control')")
        capture('condition_a_before')
        sample(1);sample(2);capture('condition_a_two_samples');a_history=deepcopy(session.logger.state['samples'])
        finish();action('prepare');action('begin');page.wait("state.phase==='SAMPLING'&&state.history.length===0")
        capture('condition_b_before')
        sample(1);capture('condition_b_positive')
        sample(2);capture('condition_b_positive_negative');b_history=deepcopy(session.logger.state['samples'])
        assert [(s['sample_id'],s['sensor_result'],s['x'],s['y']) for s in a_history]==[(s['sample_id'],s['sensor_result'],s['x'],s['y']) for s in b_history]
        assert len(participant_markers(session))==2
        report['checks'].update(shared_history_and_logged_positions=True,final_markers_only=True,button_pipeline=True)
        # Renderer-only long-history fixture; the real session/events are untouched.
        page.evaluate("participant({...state,history:Array.from({length:40},(_,i)=>({sample_id:i+1,result:i%2?'NEGATIVE':'POSITIVE'}))})")
        assert page.evaluate("document.querySelectorAll('#sample-history li[data-sample-id]').length===40&&document.getElementById('sample-history').scrollHeight>document.getElementById('sample-history').clientHeight")
        page.evaluate('participant(state)');report['checks']['scrollable_history']=True
        finish();action('prepare');action('begin');page.wait("state.phase==='SAMPLING'&&state.history.length===0")
        finish();report['checks']['zero_sample_finish']=True
        action('prepare');action('begin');page.wait("state.phase==='SAMPLING'&&state.history.length===0")
        assert 'Invalid' not in check_view()['text'] and 'Uncertain' not in check_view()['text']
        sample(1);page.wait("document.getElementById('latest-result').textContent==='Result Uncertain'")
        report['checks']['invalid_only_after_enabled_final_event']=True
        finish()
        for width in (1280,1440):
            directory=output if width==1280 else output/'1440x900'
            comparisons={}
            for a_name,b_name in [('condition_a_before','condition_b_before'),('condition_a_two_samples','condition_b_positive_negative')]:
                assert views[(a_name,width)]['sensorText']==views[(b_name,width)]['sensorText']
                assert views[(a_name,width)]['sensorStyles']==views[(b_name,width)]['sensorStyles']
                crops=[]
                for name in (a_name,b_name):
                    image=cv2.imread(str(directory/(name+'.png')))
                    r=views[(name,width)]['sensorRect'];x,y,w,h=(round(r[k]) for k in ('x','y','width','height'))
                    crops.append(image[y:y+h,x:x+w])
                assert crops[0].shape==crops[1].shape
                channel_delta=np.abs(crops[0].astype('int16')-crops[1].astype('int16'))
                delta=np.max(channel_delta,axis=2)
                # Rounded card edges can rasterize differently at their new
                # vertical positions. Compare content, exact computed styles,
                # and interior pixels; separately report the outer raster edge.
                interior=delta[:,2:-2]
                different=int((interior>1).sum())
                fraction=different/interior.size
                mean_delta=float(channel_delta[:,2:-2].mean())
                # Subpixel text AA can also vary when the same glyph moves to
                # another compositor tile. Content/styles above must match
                # exactly; bound residual raster noise to <0.1% of pixels and
                # <0.02 mean channel levels (on the 0..255 scale).
                assert fraction<.001 and mean_delta<.02,'A/B sensor controls/cards/history visibly differ'
                comparisons[a_name]=dict(content_and_computed_styles_identical=True,
                    different_sensor_interior_pixels=different,interior_difference_fraction=fraction,
                    mean_interior_channel_delta=mean_delta,
                    raw_border_and_content_different_pixels=int((delta>1).sum()),
                    outer_raster_edge_pixels_excluded=2,antialias_channel_tolerance=1,
                    maximum_antialias_difference_fraction=.001,maximum_mean_channel_delta=.02)
            report['checks'][f'sensor_parity_{width}']=comparisons
        report['checks'].update(no_progress=True,no_participant_diagnostics=True,responsive_1280_1440=True,
            condition_a_no_camera_or_placeholder=True,condition_a_no_frame_requests=True,
            condition_b_spatial_context=True,neutral_region_masks=True)
        report['mask_fixture']='cached tracking frame zero' if cached_components is not None else 'generated fixture masks'
        report['complete']=True
    finally:
        if page:page.close()
        server.shutdown();server.server_close();http.join()
        host.stop.set();host.worker.join(10)
        report['session']=str(session.path.relative_to(output))
        report['clean_shutdown']=not host.worker.is_alive()
        (output/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/participant_ui'))
    parser.add_argument('--meal-image',type=Path,help='Optional landscape meal RGB for screenshots; generated demo otherwise')
    parser.add_argument('--tracking-results',type=Path,help='Optional existing pipeline summary/tracking_frames for realistic mask fixtures; no inference')
    default=shutil.which('google-chrome') or shutil.which('chromium') or '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
    parser.add_argument('--chrome',type=Path,default=Path(default),help='Installed Chrome/Chromium executable')
    args=parser.parse_args(argv)
    if not args.chrome.is_file():parser.error('Install Chrome or supply --chrome; no browser package is added to the app')
    validate(args)


if __name__=='__main__':main()
