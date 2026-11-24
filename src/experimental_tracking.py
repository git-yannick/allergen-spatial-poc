"""Isolated vision-evaluation adapters. Never selected by the study application."""
from pathlib import Path
import sys

import cv2
import numpy as np

from .tracking import OpticalFlowFoodTracker
from .tracking_performance import active_time
from .models import Frame
from .tracking_source import TrackingSource


class PreparedTrackingSource(TrackingSource):
    """Lossless input adapter: fixes video decoder differences across Python envs."""
    def __init__(self,path,sequence_fps=25.,start_frame=0,max_frames=None,max_dimension=None):
        import json
        self.directory=Path(self.input_directory)
        info=json.loads((self.directory/'input.json').read_text())
        self.path=Path(path).resolve();self.fps=info['fps'];self.frame_offset=start_frame
        self.frame_count=120;self.native_shape=tuple(info['native_shape']);self.output_shape=(640,360)
        if start_frame!=info['start_frame'] or max_frames!=120 or max_dimension!=640:
            raise ValueError('Prepared input is locked to its declared 120-frame range and resolution')

    def read(self,index):
        if not 0<=index<120:raise IndexError(index)
        image=cv2.imread(str(self.directory/'frames'/f'{index:06d}.png'))
        if image is None:raise OSError('Missing prepared RGB frame')
        return Frame(image,index,(index+self.frame_offset)/self.fps)

    def native_frame(self,index):
        if index!=0:raise ValueError('Only native frame zero is required by initialization')
        image=cv2.imread(str(self.directory/'native_first.png'))
        if image is None:raise OSError('Missing native initialization reference')
        return Frame(image,0,self.frame_offset/self.fps)

    def close(self):pass


class MobileSAMFlow:
    """Existing affine flow, with MobileSAM box+interior-point refresh every 10 frames."""
    backend = 'mobilesam_flow'

    def __init__(self, config, source, device):
        self.config, self.source = config, source
        self.settings = config['tracking']['experimental']
        self.flow = OpticalFlowFoodTracker(config['tracking'])
        self.timings = {'model_initialization_seconds':0., 'propagation_seconds':0., 'segmentation_seconds':0.}
        self.peak_live = self.peak_driver = 0
        self.refresh_frames = []

    def initialize(self, frame, components):
        started=active_time()
        for directory in (self.settings['mobile_source'],self.settings['mobile_dependencies']):
            sys.path.insert(0,str(Path(directory).resolve()))
        import torch
        from mobile_sam import sam_model_registry, SamPredictor
        if not torch.backends.mps.is_available():raise RuntimeError('MobileSAM evaluation requires MPS; no silent CPU fallback')
        self.torch=torch
        self.model=sam_model_registry['vit_t'](checkpoint=self.settings['checkpoint']).to('mps').eval()
        self.predictor=SamPredictor(self.model)
        torch.mps.synchronize()
        self.timings['model_initialization_seconds']=active_time()-started
        self.flow.initialize(frame,components)
        self.components=[c.copy() for c in components]
        self._memory()

    def _memory(self):
        self.peak_live=max(self.peak_live,self.torch.mps.current_allocated_memory())
        self.peak_driver=max(self.peak_driver,self.torch.mps.driver_allocated_memory())

    def update(self,frame):
        started=active_time()
        components=self.flow.update(frame)
        self.timings['propagation_seconds']+=active_time()-started
        if frame.index%self.settings['refresh_interval']==0:
            started=active_time()
            with self.torch.inference_mode():
                self.predictor.set_image(cv2.cvtColor(frame.image,cv2.COLOR_BGR2RGB))
                for c in components:
                    if not c.area:continue
                    # One foreground point strictly inside the propagated mask;
                    # no semantic model, ID reassignment, or split recovery.
                    distance=cv2.distanceTransform(c.mask.astype('uint8'),cv2.DIST_L2,3)
                    y,x=np.unravel_index(distance.argmax(),distance.shape)
                    masks,scores,_=self.predictor.predict(point_coords=np.array([[x,y]],'float32'),
                        point_labels=np.array([1],'int32'),box=np.array(c.bbox,'float32'),multimask_output=False)
                    c.mask=masks[0].astype(bool)
                    c.confidence=float(scores[0]);c.uncertain=c.confidence<.5
                    c.reason='Low MobileSAM predicted IoU (not measured accuracy)' if c.uncertain else ''
                    c.provenance='experimental_mobilesam_box_point_refresh'
            self.torch.mps.synchronize()
            self.timings['segmentation_seconds']+=active_time()-started
            self.flow.initialize(frame,components)
            self.refresh_frames.append(frame.index+self.source.frame_offset)
        self.components=components
        for c in components:c.tracking_status='LOST' if not c.area else 'UNCERTAIN' if c.uncertain else 'TRACKING'
        self._memory()
        return components

    def metadata(self):
        return {'backend':self.backend,'device':'MPS segmentation + CPU existing optical flow','model':'MobileSAM TinyViT-5M',
                'encoder_image_size':1024,'precision':'float32','checkpoint':self.settings['checkpoint'],
                'refresh_interval':self.settings['refresh_interval'],'refresh_frames':self.refresh_frames,
                'fallback_reason':None,'manual_corrections':0,'timings':self.timings,
                'memory':{'peak_accelerator_allocated_bytes':self.peak_live,'peak_accelerator_reserved_or_driver_bytes':self.peak_driver,
                          'scope':'MPS completed-frame samples; not an exact intra-kernel peak'},
                'object_id_map':{c.component_id:i+1 for i,c in enumerate(self.components)}}

    def close(self):
        if hasattr(self,'model'):
            del self.predictor,self.model
            self.torch.mps.synchronize();self.torch.mps.empty_cache()


class MLXSAM2:
    """Upstream Tiny MLX video predictor, reviewed masks, all frames and memory defaults."""
    backend='sam2_mlx'

    def __init__(self,config,source,device):
        self.config,self.source=config,source
        self.settings=config['tracking']['experimental']
        self.timings={}

    def initialize(self,frame,components):
        started=active_time()
        import mlx.core as mx
        from mlx_sam import SAM2VideoPredictor
        self.mx=mx
        mx.set_default_device(mx.gpu)
        mx.reset_peak_memory()
        self.predictor=SAM2VideoPredictor(checkpoint=self.settings['checkpoint'],model_id='sam2.1-hiera-tiny',
                    image_size=640,memory_dtype='float16',memory_attention_dtype='float16')
        self.predictor.model.set_dtype(mx.float16)
        mx.eval(self.predictor.model.parameters());mx.synchronize()
        self.timings['model_initialization_seconds']=active_time()-started
        started=active_time()
        self.state=self.predictor.init_state(self.settings['frames_directory'],precompute_image_features=False)
        self.templates={i+1:c.copy() for i,c in enumerate(components)}
        for identifier,c in self.templates.items():self.predictor.add_new_mask(self.state,0,identifier,c.mask)
        mx.synchronize()
        self.iterator=self.predictor.propagate_in_video(self.state,start_frame_idx=0,frame_step=1)
        self.timings['state_initialization_seconds']=active_time()-started
        self.timings['propagation_seconds']=0.

    def update(self,frame):
        started=active_time()
        while True:
            index,ids,logits=next(self.iterator)
            if index==frame.index:break
            if index>frame.index:raise RuntimeError('MLX returned an unexpected frame index')
        self.mx.synchronize()
        output=[]
        for i,identifier in enumerate(ids):
            c=self.templates[int(identifier)].copy();c.mask=np.asarray(logits[i,0])>0
            c.provenance='experimental_mlx_sam2_video';c.tracking_status='TRACKING' if c.area else 'LOST'
            output.append(c)
        self.timings['propagation_seconds']+=active_time()-started
        return output

    def metadata(self):
        return {'backend':self.backend,'device':'MLX Metal GPU','model':'SAM 2.1 Hiera Tiny',
                'encoder_image_size':640,'precision':'float16 weights/memory/attention','checkpoint':self.settings['checkpoint'],
                'fallback_reason':None,'manual_corrections':0,'timings':self.timings,
                'object_id_map':{c.component_id:i for i,c in self.templates.items()},
                'memory':{'peak_accelerator_allocated_bytes':self.mx.get_peak_memory(),
                          'scope':'MLX allocator peak; CPU-preloaded video is additionally reflected in process RSS'},
                'precompute_image_features':False,'frame_step':1,
                'upstream_video_loading':'preloads the 120-frame segment; no whole-lunch preloading'}

    def close(self):
        if hasattr(self,'predictor'):
            del self.iterator,self.state,self.predictor
            self.mx.synchronize();self.mx.clear_cache()
