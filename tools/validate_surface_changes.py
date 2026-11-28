"""Offline surface-cue checks on controlled fixtures and cached tracking data."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from src.experiment_presentation import spatial_context_image
from src.models import Frame
from src.surface_changes import SurfaceChangeDetector, SURFACE_DEFAULTS
from src.tracked_sampling import freeze
from tools.demo_sampling import scene
from tools.replay_sampling import load_cached_controls


def controlled_sequence(name):
    before, components, background = scene()
    after = before.copy(); changed = [c.copy() for c in components]
    if name in {'local_color_change', 'transient_change', 'uncertain_track'}:
        after[153:187,58:96] = (228,232,235)
    elif name == 'exposure': after = np.clip(before.astype('int16')+30,0,255).astype('uint8')
    elif name == 'local_shadow':
        lab=cv2.cvtColor(before,cv2.COLOR_BGR2LAB)
        lab[153:187,58:96,0]=np.clip(lab[153:187,58:96,0].astype('int16')-45,0,255).astype('uint8')
        after=cv2.cvtColor(lab,cv2.COLOR_LAB2BGR)
    elif name == 'camera_translation':
        matrix = np.float32([[1,0,5],[0,1,3]])
        after = cv2.warpAffine(before,matrix,(320,240))
        for c in changed:c.mask=cv2.warpAffine(c.mask.astype('uint8'),matrix,(320,240),flags=cv2.INTER_NEAREST).astype(bool)
    elif name == 'removed_food':
        after[153:177,58:82] = background[153:177,58:82];changed[2].mask[153:177,58:82] = False
    elif name != 'unchanged':raise ValueError(name)
    if name == 'uncertain_track':changed[2].uncertain = True
    sequence = []
    for i in range(7):
        altered = i>=3 and (name != 'transient_change' or i==3)
        sequence.append((Frame(after if altered else before,i,i*.5),changed if altered else components))
    return sequence, name == 'local_color_change'


def evaluate(name, sequence, expected, output, provenance):
    detector = SurfaceChangeDetector(); events = []; started=time.perf_counter()
    for frame, components in sequence:
        view, observed=detector.process(freeze(frame,components))
        events.extend(observed)
    elapsed=time.perf_counter()-started
    positive = any(event['kind']=='surface_change_confirmed' for event in events)
    image=spatial_context_image(sequence[-1][0].image,sequence[-1][1],[],view)
    comparison=np.hstack([sequence[0][0].image,image])
    cv2.putText(comparison,name,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),2)
    cv2.imwrite(str(output/f'{name}.png'),comparison)
    return dict(case=name,expected_surface=expected,confirmed_surface=positive,passed=positive==expected,
        frames=len(sequence),detector_seconds=elapsed,mean_observation_ms=elapsed*1000/len(sequence),
        confirmations=[{**{k:v for k,v in event.items() if k not in {'mask','evidence'}},
                        'evidence_frames':[s.frame.index for s in event.get('evidence',())]} for event in events if event['kind']=='surface_change_confirmed'],
        provenance=provenance,image=str(output/f'{name}.png'))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/surface_change_validation/offline'))
    parser.add_argument('--controls-config',type=Path)
    args=parser.parse_args(argv);args.output.mkdir(parents=True,exist_ok=True)
    results=[];sources=[]
    for name in ['local_color_change','transient_change','unchanged','exposure','local_shadow','camera_translation','removed_food','uncertain_track']:
        sequence,expected=controlled_sequence(name)
        results.append(evaluate(name,sequence,expected,args.output,'Synthetic action/control; not evidence of real cutting accuracy'))
    if args.controls_config:
        cases,sources=load_cached_controls(args.controls_config)
        groups={}
        for case in cases:
            group=groups.setdefault(case.provenance['video'],{})
            for frame,components in [case.before,case.after]:group[frame.index]=(frame,components)
        for number,(video,frames) in enumerate(groups.items(),1):
            sequence=[frames[index] for index in sorted(frames)]
            results.append(evaluate(f'cached_static_video_{number}',sequence,False,args.output,dict(video=video,role='static-food video control; existing masks, no inference')))
    report=dict(settings=SURFACE_DEFAULTS,notice='No model, sensor or camera calls. Controlled positive fixture, not real new-surface accuracy.',
        source_sha256=hashlib.sha256(Path('src/surface_changes.py').read_bytes()).hexdigest(),sources=sources,
        all_passed=all(row['passed'] for row in results),cases=results)
    (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for result in results:print(f"{result['case']}: {'PASS' if result['passed'] else 'FAIL'}; confirmed={result['confirmed_surface']}; {result['mean_observation_ms']:.1f} ms/observation")
    if not report['all_passed']:raise SystemExit(1)


if __name__=='__main__':main()
