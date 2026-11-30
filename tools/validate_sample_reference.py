"""Reproduce a pending real sample's lost identity using cached evidence only.

Original trial files are read only. The reference match is scripted validation,
not a researcher decision on the running study or an observed physical identity.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import cv2

from src.experiment import StudySession,export_study,load_study
from src.local_ground_truth import context_fingerprint
from src.models import SampleEvent
from tools.validate_sample_assignment import captured,cached_association,ReplayRuntime


def run(args):
    raw=(args.trial/'trial.json').read_bytes();data=json.loads(raw)
    events=[json.loads(line) for line in (args.trial/'events.jsonl').read_text().splitlines()]
    pending=data.get('active_sampling_event')
    number=args.sample or (pending['sample_id'] if pending else data['samples'][-1]['sample_id'])
    source_record=pending if pending and pending['sample_id']==number else next(s for s in data['samples'] if s['sample_id']==number)
    analyzed=next(e for e in reversed(events) if e['event']=='tracked_sample_analyzed' and e['sample_id']==number)
    automatic=next(e for e in reversed(events) if e['event']=='researcher_sample_automatic_assignment' and e['sample_id']==number)
    metadata=deepcopy(analyzed['metadata']);metadata['researcher_review']=deepcopy(automatic)
    before_context=metadata['before_ground_truth_snapshot'];after_context=metadata['ground_truth_snapshot']
    confirmed=next(e for e in events if e['event']=='local_ground_truth_updated' and e.get('change')=='confirm' and e['revision']==before_context['revision'])
    truth=confirmed['ground_truth'];frame_index=truth['reference_frame_index']
    setup=json.loads((args.trial/'live_camera/setup/review.json').read_text())
    if setup['packet']['frame_id']!=frame_index:raise ValueError('Original setup frame does not match the captured truth revision')
    reference_record=next(s for s in data['component_snapshots'] if s['kind']=='live_setup' and s['frame_index']==frame_index)
    reference_event=dict(sample_id=0,before_frame_reference='live_camera/setup/initial_frame.png',frame_index=frame_index,timestamp=truth['reference_timestamp'])
    reference_frame,reference_foods=captured(args.trial,dict(component_snapshots=[{**reference_record,'kind':'sample_000_before'}]),reference_event,'before')
    if context_fingerprint(reference_frame,reference_foods)!=truth['reference_fingerprint']:
        raise ValueError('Original reference RGB/masks do not match the researcher-confirmed fingerprint')
    entry=dict(sample_id=number,frame_index=before_context['frame_index'],timestamp=before_context['timestamp'],
        before_frame_reference=source_record['before_frame_reference'],after_frame_reference=source_record['after_frame_reference'],
        after_frame_index=after_context['frame_index'],after_timestamp=after_context['timestamp'],
        comparison_metadata=metadata,detection_status=analyzed['detection_status'])
    before=captured(args.trial,data,entry,'before');after=captured(args.trial,data,entry,'after')
    analysis=cached_association(args.trial,entry)
    config=load_study('configs/study_live_meal.yaml');config['sample_review_mode']='assisted'
    scenario=deepcopy(data['experiment']['scenario']);scenario['ground_truth']=deepcopy(truth)
    config['scenarios']['meal_01']=scenario
    session=StudySession(config,'reference_replay',mode='dry-run',output=args.output/'sessions',
        order=[dict(condition='B',scenario_id='meal_01')],
        runtime_factory=lambda mode,scenario,sensor,logger:ReplayRuntime(before,after,sensor,logger,analysis))
    try:
        session.prepare_trial();setup=session.ground_truth_setup;setup.confirm(reference_frame,reference_foods)
        image_reference='ground_truth/reconstructed_reference.png'
        session.logger.save_image(image_reference,reference_frame.image);setup.set_reference_image(image_reference)
        session._save_ground_truth('validated_cached_reference')
        contexts={c['frame_index']:deepcopy(c) for c in (before_context,after_context)}
        for context in contexts.values():
            context.update(reference_regions=deepcopy(setup.reference_regions),reference_image_reference=image_reference,
                reference_frame_index=frame_index,reference_timestamp=truth['reference_timestamp'])
        class FrozenTruth:
            def capture(self,frame,foods):return deepcopy(contexts[frame.index])
        sampler=session.runtime.sampler;sampler.ground_truth_provider=FrozenTruth()
        sensor=sampler.sensor
        for old in data['samples']:
            if old['sample_id']>=number:continue
            sampler.samples.append(SampleEvent(old['sample_id'],old['timestamp'],old['frame_index'],old.get('x'),old.get('y'),
                old['food_component_id'],old['food_component_label'],old.get('sensor_result'),status=old['status']))
            evaluation=old.get('comparison_metadata',{}).get('simulated_sensor')
            if evaluation:
                sensor.measurement_count=evaluation['measurement_number']
                sensor.remember_evaluation(evaluation)
                if evaluation['probability_draw'] is not None:
                    if sensor.rng.random()!=evaluation['probability_draw']:raise ValueError('Cannot restore the original random-draw sequence')
        sensor.cursors['*']=sensor.measurement_count
        measurement_before=sensor.measurement_count;rng=sensor.rng.getstate()
        session.begin();session.sample_start();session.sample_complete();review=session.sample_assignment
        assert review is not None
        point=args.point or automatic['automatic_position']
        review.change_location();review.click(*point)
        blocked=review.state();assert blocked['location_ready'] and not blocked['can_confirm'] and blocked['reference_available']
        args.output.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(args.output/'original_areas.png'),review.reference_image())
        choices=blocked['reference_choices'];bound={b['subregion_id'] for b in review.context['bindings']}
        marked=next(c for c in choices if c['subregion_id'] in bound)
        review.choose_reference(marked['subregion_id']);assert review.state()['can_confirm']
        assert sensor.measurement_count==measurement_before and sensor.rng.getstate()==rng
        final=session.sample_review();evaluation=final.comparison_metadata['simulated_sensor']
        assert evaluation['expected_sensor_result']=='POSITIVE' and evaluation['measurement_number']==measurement_before+1
        assert final.sample_id==number and final.to_dict()['identity_resolution']=='reference_match'
        export_study(session.path,session.path/'export')
        report=dict(passed=True,scope='Read-only replay of the captured real sample; original-area selection scripted, no live mutation',
            source_trial=str(args.trial),source_sha256=hashlib.sha256(raw).hexdigest(),source_sample=number,
            source_reference_frame=frame_index,reference_fingerprint_verified=True,point=point,
            before_tracking=before_context['tracking'],captured_potato_regions=[dict(id=r['subregion_id'],status=r['status'],visible=r['visible'])
                for r in before_context['subregions'] if r['component_id']==marked['subregion_id'].split('_region_')[0]],
            initial_can_confirm=blocked['can_confirm'],reference_choices=[c['label'] for c in choices],
            selected_reference=marked['label'],true_sensor_state=evaluation['expected_sensor_result'],result=final.sensor_result,
            measurement_before=measurement_before,measurement_after=sensor.measurement_count,
            no_draw_before_confirmation=True,original_tracking_warning_preserved=before_context['tracking']==contexts[before_context['frame_index']]['tracking'],
            model_inference_run=False,session=str(session.path),ml_runtime_imported=any(k in sys.modules for k in ('torch','onnxruntime','coremltools')))
        assert not report['ml_runtime_imported']
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        return report
    finally:session.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial',type=Path,required=True)
    parser.add_argument('--sample',type=int,help='Pending sample by default, otherwise latest completed sample')
    parser.add_argument('--point',nargs=2,type=int)
    parser.add_argument('--output',type=Path,default=Path('results/sample_reference_validation/real_food'))
    print(json.dumps(run(parser.parse_args()),indent=2))


if __name__=='__main__':main()
