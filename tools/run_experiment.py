"""Run the pilot study in a local browser, or verify an entire model-free session."""
import argparse
import json
from pathlib import Path
import sys

from src.experiment import StudySession, export_study, load_study
from src.experiment_presentation import participant_state, participant_image, current_markers


def headless_demo(session,count=3):
    import cv2
    histories=[]
    while session.record.next_order_index<len(session.record.order):
        trial=session.prepare_trial();session.begin()
        for _ in range(count):
            session.sample_start('participant');session.sample_complete()
            if session.runtime.sampler.pending:session.sample_review()
        state=participant_state(session)
        history=[row['result'] for row in state['history']]
        markers=current_markers(session)
        if trial.condition=='A':assert not markers and not state['spatial_history']
        elif count:assert markers and state['spatial_history']
        session.logger.save_image('participant_sampling.png',participant_image(session))
        session.note('Scripted pilot validation; no model inference')
        histories.append({'condition':trial.condition,'scenario_id':trial.scenario_id,'results':history,'markers':len(markers)})
        session.finish_sampling()
        assert participant_state(session)['phase']=='DECISION'
        session.decide('DO_NOT_EAT');session.confidence(75)
        assert participant_state(session)['phase']=='COMPLETE'
        assert 'final' not in participant_state(session)
    for a in histories:
        for b in histories:
            if a['scenario_id']==b['scenario_id']:assert a['results']==b['results']
    exported=export_study(session.path,session.path/'exports')
    report={'participant_id':session.record.participant_id,'session':str(session.path.resolve()),
            'trials':histories,'export':exported,'validated':True,'notice':'Scripted synthetic software check, not real-food validation'}
    session.logger._json(session.path/'dry_run_validation.json',report)
    print(json.dumps(report,indent=2))
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/study_pilot.yaml')
    parser.add_argument('--participant')
    parser.add_argument('--mode',choices=['dry-run','live','webcam'],default='dry-run',help='live retains recorded-video behavior; webcam uses asynchronous Cutie')
    parser.add_argument('--camera-config', type=Path, help='Generic camera and frozen Cutie config; default configs/live_camera.yaml')
    parser.add_argument('--camera-index', type=int)
    parser.add_argument('--record-camera', action=argparse.BooleanOptionalAction, default=None, help='Optional incremental raw camera recording (default off)')
    parser.add_argument('--output')
    parser.add_argument('--session-id')
    parser.add_argument('--order',help='Condition order, e.g. B,A; uses --scenario')
    parser.add_argument('--scenario',help='Scenario for a CLI order override')
    parser.add_argument('--resume',help='Existing session.json or session directory; unfinished attempts are preserved and retried')
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--no-browser',action='store_true')
    parser.add_argument('--headless-demo',action='store_true',help='Complete the configured session with scripted sampling, decisions and confidence; no GUI/ML')
    parser.add_argument('--demo-samples',type=int,default=3,help='Samples per scripted demo trial; never a participant sample limit')
    args=parser.parse_args(argv)
    session=None
    try:
        if args.headless_demo and (args.mode!='dry-run' or args.demo_samples<1):raise ValueError('Headless demo requires dry-run and at least one scripted sample')
        if args.resume:
            session=StudySession.resume(args.resume);config=session.record.config
        else:
            config=load_study(args.config)
            for scenario in config['scenarios'].values():
                if args.camera_config: scenario['camera_config'] = str(args.camera_config.resolve())
                if args.camera_index is not None: scenario.setdefault('camera_overrides', {})['index'] = args.camera_index
                if args.record_camera is not None: scenario['record_camera'] = args.record_camera
            if args.participant:
                order=None
                if args.order:
                    if not args.scenario:raise ValueError('--order requires --scenario')
                    order=[{'condition':v.strip().upper(),'scenario_id':args.scenario} for v in args.order.split(',')]
                session=StudySession(config,args.participant,args.mode,args.output,args.session_id,order=order)
        if args.headless_demo:
            if not session:raise ValueError('--headless-demo requires --participant or --resume')
            if session.record.mode!='dry-run':raise ValueError('Cannot run a live session as a headless demo')
            headless_demo(session,args.demo_samples)
        else:
            from src.experiment_server import serve
            serve(config,session,args.port,not args.no_browser,args.mode)
        return 0
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print(f'Experiment failed: {exc}',file=sys.stderr);return 2
    finally:
        if session:session.close()


if __name__=='__main__':sys.exit(main())
