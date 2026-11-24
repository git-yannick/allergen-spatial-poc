"""First-frame prompt masks for researcher review; never runs CUTIE tracking."""
import argparse
import functools
import json
import math
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import yaml

from src.benchmarking.common import file_hash, write_json
from src.benchmarking.metrics import semantic_union
from src.benchmarking.visualization import save_predictions, overlay
from src.models import FoodComponent
from src.sam2_tracking import query_chunked_attention
from .inspect_cutie_cross_video import fit


def b10_roi(workspace,shape):
    x,y,w,h=workspace;fh,fw=shape
    left=max(0,math.floor(x-.1*w));right=min(fw,math.ceil(x+w+.1*w))
    top=max(0,16*math.floor((y-.1*h)/16));bottom=min(fh,16*math.ceil((y+h+.1*h)/16))
    return dict(enabled=True,x=left,y=top,width=right-left,height=bottom-top)


def prepare(manifest_path,root):
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    if not torch.backends.mps.is_available():raise RuntimeError('MPS needed for existing cached SAM image initialization')
    doc=yaml.safe_load(manifest_path.read_text());assert doc['max_internal_size']==288 and doc['roi_margin_fraction']==.10
    checkpoint=Path('.cache/huggingface/models--facebook--sam2.1-hiera-tiny/snapshots/de431c4043854a71d8101e17995dfe596bf101a5/sam2.1_hiera_tiny.pt')
    torch.manual_seed(0)
    model=build_sam2('configs/sam2.1/sam2.1_hiera_t.yaml',str(checkpoint),device='mps')
    predictor=SAM2ImagePredictor(model)
    attention=torch.nn.functional.scaled_dot_product_attention
    exact_attention=functools.partial(query_chunked_attention,torch,attention,chunk_size=512)
    with torch.inference_mode(),torch.autocast('mps',dtype=torch.float16),patch.object(torch.nn.functional,'scaled_dot_product_attention',exact_attention):
        for name,case in doc['videos'].items():
            directory=root/name/'setup'
            if (directory/'review.json').exists():raise ValueError(f'Existing review retained; do not overwrite {directory}')
            image=cv2.imread(str(directory/'initial_frame.png'));assert image is not None
            preview=cv2.imread(str(directory/'initial_rgb_960.png'))
            scale=np.array([image.shape[1]/preview.shape[1],image.shape[0]/preview.shape[0]])
            predictor.set_image(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));components=[];scores=[]
            for identifier,item in enumerate(case['components'],1):
                mask=np.zeros(image.shape[:2],bool);quality=[]
                for prompt in item['prompts']:
                    positive=prompt.get('positive',[]);negative=prompt.get('negative',[])
                    points=np.asarray(positive+negative,np.float32)*scale
                    labels=np.array([1]*len(positive)+[0]*len(negative),np.int32)
                    box=np.asarray(prompt['box'],np.float32)*np.tile(scale,2)
                    predicted,score,_=predictor.predict(point_coords=points,point_labels=labels,box=box,multimask_output=False)
                    mask |= predicted[0]>0;quality.append(float(score[0]))
                components.append(FoodComponent(f'component_{identifier:02d}',item['label'],mask,
                    confidence=min(quality),uncertain=True,provenance='prompted_cached_SAM2_first_frame_PENDING_RESEARCHER_REVIEW'))
                scores.append(quality)
            assert len(components)==case['objects'] and all(c.mask.any() for c in components)
            save_predictions(directory/'proposals',components,semantic_union(components,image.shape[:2]))
            native_to_preview=[preview.shape[1]/image.shape[1],preview.shape[0]/image.shape[0]]
            masks={f'{c.component_id} {c.label}':cv2.resize(c.mask.astype(np.uint8),preview.shape[1::-1],interpolation=cv2.INTER_NEAREST).astype(bool) for c in components}
            combined=overlay(preview,masks);cv2.imwrite(str(directory/'initial_mask_overlay.png'),combined)
            tiles=[]
            for title,picture in [('Original RGB',preview),('All masks: PENDING REVIEW',combined)]+[(key,overlay(preview,{key:m})) for key,m in masks.items()]:
                tile=fit(picture,360,640 if preview.shape[0]>preview.shape[1] else 203)
                tile=cv2.copyMakeBorder(tile,30,0,0,0,cv2.BORDER_CONSTANT,value=(25,25,25))
                cv2.putText(tile,title,(5,20),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1,cv2.LINE_AA);tiles.append(tile)
            columns=3
            while len(tiles)%columns:tiles.append(np.zeros_like(tiles[0]))
            sheet=np.vstack([np.hstack(tiles[i:i+columns]) for i in range(0,len(tiles),columns)])
            cv2.imwrite(str(directory/'initialization_review.png'),sheet)
            inspection=json.loads((directory/'inspection.json').read_text());shape=inspection['tracking_wh'][::-1]
            roi=b10_roi(case['base_workspace_xywh'],shape)
            work=cv2.resize(preview,tuple(inspection['tracking_wh']),interpolation=cv2.INTER_AREA)
            cv2.rectangle(work,(roi['x'],roi['y']),(roi['x']+roi['width']-1,roi['y']+roi['height']-1),(0,190,255),2)
            cv2.imwrite(str(directory/'roi_preview.png'),work)
            overlap=int((np.stack([c.mask for c in components]).sum(0)>1).sum())
            review=dict(accepted=False,source='proposals',source_frame=0,source_video_sha256=inspection['source_sha256'],
                initialization_rgb_sha256=file_hash(directory/'initial_frame.png'),roi=roi,base_workspace_xywh=case['base_workspace_xywh'],
                roi_policy='10% per side, clipped to frame, vertical edges expanded to stride 16; fixed entire clip',
                decisions=[dict(source_id=c.component_id,keep=True,label=c.label) for c in components],
                known_component_notes=[dict(label=c['label'],note=c.get('semantic_note'),display_name=c.get('display_name',c['label'])) for c in case['components']],
                overlap_pixels=overlap,proposal_scores=scores,
                note='Researcher must review masks, semantic IDs and fixed ROI. These are initialization proposals, not accepted masks. SAM scores are not accuracy.',
                proposal_checkpoint_sha256=file_hash(checkpoint),manifest_sha256=file_hash(manifest_path))
            write_json(directory/'review.json',review)
            print(name,'proposals prepared; overlap pixels',overlap,'ROI',roi,flush=True)
    print('Initialization review pending. No CUTIE tracking run.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,default=Path('benchmarks/cutie_cross_video.yaml'))
    p.add_argument('--output',type=Path,default=Path('results/cutie_cross_video'))
    args=p.parse_args();prepare(args.manifest,args.output)


if __name__=='__main__':main()
