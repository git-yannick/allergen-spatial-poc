"""Experimental adapters for the bounded Apple video-backend comparison only."""
from pathlib import Path
import sys

import cv2
import numpy as np

from .tracking_performance import active_time


def profile_provider_counts(path):
    """Count ORT provider events without loading hundreds of MB of trace JSON."""
    import json
    from collections import Counter
    counts=Counter();decoder=json.JSONDecoder();buffer=''
    with Path(path).open() as stream:
        for chunk in iter(lambda:stream.read(65536),''):
            buffer+=chunk
            while True:
                buffer=buffer.lstrip('[, \t\r\n')
                if not buffer or buffer.startswith(']'):break
                try:event,end=decoder.raw_decode(buffer)
                except json.JSONDecodeError:break
                provider=event.get('args',{}).get('provider')
                if provider:counts[provider]+=1
                buffer=buffer[end:]
    return dict(counts)


def mask_prompts(components):
    """Canonical deterministic evidence for APIs which cannot accept full masks."""
    output=[]
    for c in sorted(components,key=lambda c:c.component_id):
        if not c.area:raise ValueError('Cannot prompt from an empty reviewed mask')
        distance=cv2.distanceTransform(c.mask.astype('uint8'),cv2.DIST_L2,3)
        y,x=np.unravel_index(distance.argmax(),distance.shape)
        output.append({'component_id':c.component_id,'semantic_label':c.label,'point':[int(x),int(y)],'box':c.bbox})
    return output


class EdgeTAMMPS:
    backend='edgetam_mps'

    def __init__(self,config,source,device):
        self.config,self.source=config,source
        self.settings=config['tracking']['experimental']
        self.timings={'model_initialization_seconds':0.,'state_initialization_seconds':0.,'propagation_seconds':0.}
        self.peak_live=self.peak_driver=0

    def initialize(self,frame,components):
        started=active_time()
        sys.path.insert(0,str(Path('.cache/apple_tracking_eval/torch_deps').resolve()))
        import torch
        from transformers import EdgeTamVideoModel,Sam2VideoProcessor
        if not torch.backends.mps.is_available():raise RuntimeError('MPS is unavailable; EdgeTAM is not silently substituted with CPU')
        self.torch=torch
        self.model=EdgeTamVideoModel.from_pretrained(self.settings['model_directory'],local_files_only=True,
                    dtype=torch.float16).to('mps').eval()
        self.processor=Sam2VideoProcessor.from_pretrained(self.settings['model_directory'],local_files_only=True)
        torch.mps.synchronize()
        self.timings['model_initialization_seconds']=active_time()-started
        started=active_time()
        self.templates={i+1:c.copy() for i,c in enumerate(components)}
        self.session=self.processor.init_video_session(inference_device='mps',inference_state_device='cpu',
                            processing_device='cpu',video_storage_device='cpu',dtype=torch.float16)
        self.processor.add_inputs_to_inference_session(self.session,frame_idx=0,obj_ids=list(self.templates),
                                                       input_masks=[c.mask for c in self.templates.values()])
        # Frame zero is processed in initialization because the shared harness
        # stores the reviewed mask directly for non-baseline backends.
        self.initial_output=self._forward(frame)
        self.timings['state_initialization_seconds']=active_time()-started

    def _forward(self,frame):
        torch=self.torch
        with torch.inference_mode(),torch.autocast('mps',dtype=torch.float16):
            inputs=self.processor(images=cv2.cvtColor(frame.image,cv2.COLOR_BGR2RGB),device='cpu',return_tensors='pt')
            pixels=inputs.pixel_values[0].to('mps',dtype=torch.float16)
            outputs=self.model(inference_session=self.session,frame=pixels,frame_idx=frame.index)
            masks=self.processor.post_process_masks([outputs.pred_masks],original_sizes=inputs.original_sizes,
                                                    binarize=False)[0]
        torch.mps.synchronize()
        arrays=masks.float().cpu().numpy()
        result=[]
        for i,identifier in enumerate(self.session.obj_ids):
            c=self.templates[identifier].copy();c.mask=arrays[i,0]>0
            c.provenance='experimental_hf_edgetam_video';c.uncertain=False
            c.tracking_status='TRACKING' if c.area else 'LOST';result.append(c)
        self.peak_live=max(self.peak_live,torch.mps.current_allocated_memory())
        self.peak_driver=max(self.peak_driver,torch.mps.driver_allocated_memory())
        return result

    def update(self,frame):
        started=active_time();result=self._forward(frame)
        self.timings['propagation_seconds']+=active_time()-started
        return result

    def metadata(self):
        return {'backend':self.backend,'framework':'Transformers / PyTorch','device':'mps','precision':'float16',
                'model':'yonigozlan/EdgeTAM-hf','revision':self.settings['revision'],
                'parameter_count':sum(p.numel() for p in self.model.parameters()),
                'encoder_image_size':self.model.config.image_size,'timings':self.timings,
                'fallback_reason':None,'manual_corrections':0,'initialization':'full reviewed masks; supported HF video API',
                'object_id_map':{c.component_id:i for i,c in self.templates.items()},
                'memory':{'peak_accelerator_allocated_bytes':self.peak_live,
                          'peak_accelerator_reserved_or_driver_bytes':self.peak_driver,
                          'scope':'MPS samples after completed frames, not an exact intra-kernel peak'}}

    def close(self):
        if hasattr(self,'model'):
            if hasattr(self,'session'):del self.session
            del self.model
            self.torch.mps.synchronize();self.torch.mps.empty_cache()


class EfficientTAMONNX:
    """The requested ONNX bundle through its author's Kubrick video runtime."""
    backend='efficienttam_onnx'

    def __init__(self,config,source,device):
        self.settings=config['tracking']['experimental'];self.source=source
        self.timings={'model_initialization_seconds':0.,'state_initialization_seconds':0.,'propagation_seconds':0.}
        self.profiles=[]

    def initialize(self,frame,components):
        started=active_time()
        import onnxruntime as ort
        from kubrick.tracking import Tracker,MachineConfig,MaskPrompt
        from kubrick.tracking.config import PresetConfig,WorkloadConfig
        from kubrick.core.geometry import Mask
        from kubrick.core.io.types import Frame
        self.Frame=Frame
        if 'CoreMLExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('CoreML execution provider is unavailable; no silent whole-backend CPU substitution')
        self.available_providers=ort.get_available_providers()
        self.machine=MachineConfig.mac_silicon()
        workload=WorkloadConfig(bundle_uri=Path(self.settings['model_directory'])/'fp16',max_subjects=4,
                                warmup_iters=0,frame_drop_policy='never')
        preset=PresetConfig(machine=self.machine,workload=workload)
        # Profile provider placement rather than claiming that a provider in the
        # available list means every operation actually used it.
        original=ort.InferenceSession
        def session(path,*args,**kwargs):
            options=kwargs.pop('sess_options',None) or ort.SessionOptions()
            options.enable_profiling=True
            options.profile_file_prefix=str(Path(self.settings['profile_directory'])/Path(path).stem)
            result=original(path,*args,sess_options=options,**kwargs)
            result.disable_fallback()
            return result
        from unittest.mock import patch
        with patch.object(ort,'InferenceSession',session):
            self.tracker=Tracker.from_config(preset)
        self.timings['model_initialization_seconds']=active_time()-started
        started=active_time()
        self.templates={c.component_id:c.copy() for c in components}
        prompts=[MaskPrompt(mask=Mask(data=c.mask.astype('uint8')*255),label=c.label) for c in components]
        identifiers=self.tracker.init_from_prompts(prompts,self._frame(frame),init_strategy='best_effort')
        if len(identifiers)!=len(components) or len(set(identifiers))!=len(components):
            raise RuntimeError('ONNX runtime did not create one distinct subject per reviewed component')
        self.object_map={identifier:c.component_id for identifier,c in zip(identifiers,components)}
        self.timings['state_initialization_seconds']=active_time()-started

    def _frame(self,frame):
        return self.Frame(image=cv2.cvtColor(frame.image,cv2.COLOR_BGR2RGB),frame_id=frame.index,timestamp=frame.timestamp)

    def update(self,frame):
        started=active_time();result=self.tracker.step(self._frame(frame));by_id={s.subject_id:s for s in result.subjects}
        output=[]
        for internal,identifier in self.object_map.items():
            c=self.templates[identifier].copy();subject=by_id.get(internal)
            c.mask=subject.mask.to_bool() if subject and subject.mask is not None else np.zeros(c.mask.shape,bool)
            c.confidence=float(subject.confidence) if subject else 0.
            c.uncertain=not subject or subject.state not in {'tracked','reacquired'}
            c.tracking_status='LOST' if not c.area else 'UNCERTAIN' if c.uncertain else 'TRACKING'
            c.provenance='experimental_efficienttam_onnx_kubrick';output.append(c)
        self.timings['propagation_seconds']+=active_time()-started
        return output

    def metadata(self):
        import resource
        before_analysis_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        sessions=self.tracker._sessions
        placements={};providers={}
        for name in ['image_encoder','prompt_encoder','memory_attention','mask_decoder','memory_encoder']:
            session=getattr(sessions,name);providers[name]=session.get_providers()
            path=session.end_profiling();self.profiles.append(path)
            placements[name]=profile_provider_counts(path)
        return {'backend':self.backend,'framework':'ONNX Runtime / repository-supported Kubrick orchestration',
                'model':'egordm/efficienttam-ti-512','revision':self.settings['revision'],
                'device':'CoreMLExecutionProvider + explicit CPU modules/partitions',
                'precision':'fp16 bundle','encoder_image_size':512,'timings':self.timings,
                'available_providers':self.available_providers,'module_providers':providers,'provider_kernel_event_counts':placements,
                'memory':{'peak_process_rss_before_profile_analysis_bytes':before_analysis_rss,
                          'scope':'macOS process high-water RSS; includes ORT profiling buffers'},
                'provider_policy':self.machine.model_dump(mode='json'),'profiling_enabled':True,
                'fallback_reason':'CPU is used for declared dynamic modules and unsupported CoreML partitions',
                'whole_backend_fallback':False,'manual_corrections':0,'initialization':'reviewed MaskPrompt',
                'object_id_map':self.object_map,'orchestration':'upstream default SAMURAI memory/lifecycle policy; no additional ML model',
                'profile_files':self.profiles}

    def close(self):
        if hasattr(self,'tracker'):
            close=getattr(self.tracker,'close',None)
            if close:close()
            del self.tracker
