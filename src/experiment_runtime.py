"""Input adapters only: shared study/controller logic, existing vision unchanged."""
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np

from .config import DEFAULTS, load_config, validate
from .models import FoodComponent, Frame
from .sampling import component_at
from .tracked_sampling import TrackedSamplingController


class DryRunRuntime:
    def __init__(self, scenario, sensor, logger):
        from tools.demo_sampling import scene
        self.image, self.components, _ = scene()
        if scenario.get('image'):
            self.image = cv2.imread(scenario['image'])
            if self.image is None: raise ValueError('Cannot read dry-run meal image')
            # Predefined location fixtures are not vision predictions.
            self.components=[]
            for i, box in enumerate(scenario.get('dry_run_boxes', [])):
                x0,y0,x1,y1=box
                if x1>self.image.shape[1] or y1>self.image.shape[0]:raise ValueError('Dry-run boxes must fit the meal image')
                mask=np.zeros(self.image.shape[:2],bool);mask[y0:y1,x0:x1]=True
                self.components.append(FoodComponent(f'component_{i+1:02d}',scenario['components'][i],mask,
                                                    provenance='study_dry_run_fixture',tracking_status='TRACKING'))
            if not self.components: raise ValueError('Custom dry-run image requires dry_run_boxes and positions')
        else:
            if len(scenario['components'])!=len(self.components): raise ValueError('Built-in dry-run meal needs four component labels')
            for c,label in zip(self.components,scenario['components']): c.label=label
        self.positions=scenario.get('dry_run_positions') or [[222,172],[75,172],[70,60],[220,60]]
        # Synthetic appearance changes exercise the real detector internally.
        # The dry-run participant sees the configured static meal, so artificial
        # change patches cannot become unintended spatial cues in Condition A.
        self.participant_background=self.image.copy()
        for point in self.positions:
            c,_=component_at(self.components,*point)
            if c is None: raise ValueError(f'Dry-run position {point} must uniquely belong to a fixture component')
        self.frame=Frame(self.image.copy(),0,0.)
        self.ready=True
        self.sampler=TrackedSamplingController(sensor,logger,deepcopy(DEFAULTS['sampling']))
        self.logger=logger
        self.logger.state['source']={'path':scenario.get('image','synthetic://study-meal'),
                                     'width':self.image.shape[1],'height':self.image.shape[0], 'fps':10}
        self.logger.save_image('frames/initial.png',self.image)
        self.logger.save_components(self.components,0,'study_fixture')

    def start(self): return self.sampler.start(self.frame,self.components)

    def complete(self):
        if not self.sampler.pending: raise ValueError('Start a sample first')
        # Simulated visible manipulation at a configured position. All event
        # creation/review/sensor logic still goes through the real controller.
        number=sum(s.status=='completed' for s in self.sampler.samples)
        x,y=self.positions[number%len(self.positions)]
        component,_=component_at(self.components,x,y)
        patch=np.zeros(self.image.shape[:2],'uint8');cv2.circle(patch,(x,y),11,1,-1)
        patch=patch.astype(bool)&component.mask
        self.image[patch]=255-self.image[patch]
        for _ in range(3):
            self.frame=Frame(self.image.copy(),self.frame.index+1,(self.frame.index+1)/10)
            self.sampler.observe(self.frame,self.components)
        result=self.sampler.complete(self.frame,self.components)
        return result

    def pause(self): pass
    def tick(self): pass

    def key(self,key):
        raise ValueError('Tracking controls are available in live mode; use sampling controls for dry-run')

    def manual(self,x,y):
        if not self.sampler.pending or not self.sampler.pending.after: raise ValueError('Capture AFTER first')
        component,_=component_at(self.sampler.pending.after.components,x,y)
        if component is None: raise ValueError('Click within one tracked component')
        return self.sampler.manual_select(component.component_id,(x,y))

    def research_image(self):
        from .meal_visualization import segmentation_overlay
        self.research_scale=max(1,int(np.ceil(640/self.frame.image.shape[1])))
        image=cv2.resize(self.frame.image,None,fx=self.research_scale,fy=self.research_scale)
        components=[c.copy() for c in self.components]
        for c in components:c.mask=cv2.resize(c.mask.astype('uint8'),(image.shape[1],image.shape[0]),interpolation=cv2.INTER_NEAREST).astype(bool)
        return segmentation_overlay(Frame(image,self.frame.index,self.frame.timestamp),components)

    def research_position(self,x,y):
        return x//getattr(self,'research_scale',1),y//getattr(self,'research_scale',1)

    def close(self):
        self.sampler.abort_pending('Study runtime closed')
        self.logger.close('study_runtime_closed')


class LiveRuntime:
    def __init__(self, scenario, sensor, logger):
        # Imports stay lazy: dry-run requires neither SAM nor any ML packages.
        from .app import ResearchApplication
        from .tracking_source import TrackingSource
        from .proposal_selection import load_proposals
        config=load_config(scenario['tracking_config'])
        if config['food_labels']!=scenario['components']:raise ValueError('Scenario components must match tracking_config food_labels')
        config['sampling']['enabled']=True
        config['tracking']['tracking_only']=True
        config['tracking']['filter_proposals']=True
        config['meal_states']['enabled']=False
        if config['tracking']['backend']!='sam2_video': raise ValueError('Study live mode requires the existing sam2_video configuration')
        validate(config)
        self.source=TrackingSource(config['video'],config['sequence_fps'],max_dimension=config['tracking']['max_dimension'])
        source=self.source
        masks=scenario.get('initial_masks')
        segmenter=None
        if masks:
            class InitialMasks:
                def segment(self,image,labels):
                    reference=Path(masks).parent/'initial_frame.png'
                    if reference.exists():
                        native=source.native_frame(0).image
                        if not np.array_equal(cv2.imread(str(reference)),native): raise ValueError('Saved masks reference a different initial RGB frame')
                    components=load_proposals(masks)
                    for c in components: c.mask=source.scale_mask(c.mask)
                    return components
                def metadata(self): return {'backend':'reviewed_initial_masks','path':str(masks)}
            segmenter=InitialMasks()
        try:
            self.app=ResearchApplication(config,self.source,segmenter=segmenter,sensor_factory=lambda:sensor,logger=logger)
            logger.state['vision_config']=config
            logger.flush()
        except Exception:
            source.close();raise

    @property
    def ready(self): return not self.app.review
    @property
    def frame(self): return self.app.frame
    @property
    def components(self): return self.app.components
    @property
    def sampler(self): return self.app.sampler

    def start(self): return self.sampler.start(self.frame,self.components)
    def complete(self):
        self.pause()
        return self.sampler.complete(self.frame,self.components)
    def pause(self): self.app.paused=True
    def key(self,key):
        if key in {ord('q'),ord('r'),27}: raise ValueError('Use study controls to cancel or retry a trial')
        if key in {ord('q'),ord('r'),27,32,13,10,ord('y'),ord('n'),ord('m')} and not self.app.review:
            raise ValueError('Use study controls for sampling, cancel and reset')
        self.app.handle_key(key)
    def manual(self,x,y):
        p=self.sampler.pending
        if not p or not p.after: raise ValueError('Capture AFTER first')
        component,_=component_at(p.after.components,x,y)
        if component is None: raise ValueError('Select a unique tracked component')
        return self.sampler.manual_select(component.component_id,(x,y))
    def mouse(self,x,y): self.app.mouse(cv2.EVENT_LBUTTONDOWN,x,y,0,None)
    def research_image(self): return self.app.render()
    def tick(self):
        if not self.app.paused:
            if self.frame.index+1>=self.source.frame_count: self.pause()
            else: self.app.seek(self.frame.index+1)
    def close(self):
        try: self.app.close('study_runtime_closed')
        finally: self.source.close()


def create_runtime(mode,scenario,sensor,logger):
    if mode == 'webcam':
        from .camera_runtime import CameraRuntime
        return CameraRuntime(scenario, sensor, logger)
    return DryRunRuntime(scenario,sensor,logger) if mode=='dry-run' else LiveRuntime(scenario,sensor,logger)
