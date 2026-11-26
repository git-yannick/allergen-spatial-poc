"""Development preview using the same asynchronous webcam study runtime.

F freezes setup, TAB selects a component, C/B begins a polygon, ENTER commits,
A accepts masks, E freezes a permanent correction, SPACE/ENTER capture a sample,
Y confirms, Q exits. --fixture-masks is explicitly a software diagnostic only.
"""
import argparse
from collections import deque
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from src.camera_runtime import CameraRuntime
from src.data_logger import TrialLogger
from src.experiment import scenario_sensor
from src.live_cutie import load_live_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera-index', type=int, default=0)
    parser.add_argument('--tracker', choices=['cutie'], default='cutie')
    parser.add_argument('--config', type=Path, default=Path('configs/live_camera.yaml'))
    parser.add_argument('--labels', nargs='+', default=['rice', 'broccoli', 'tofu', 'fried chicken'])
    parser.add_argument('--masks', type=Path, help='Masks plus exact matching initial_frame.png; never reuse masks on an unrelated live RGB')
    parser.add_argument('--duration', type=float, default=0, help='Seconds after tracker becomes ready; 0 runs until Q')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--fixture-masks', action='store_true', help='Synthetic labeled rectangles for software testing ONLY, never a reviewed meal initialization')
    parser.add_argument('--exercise-sampling', action='store_true', help='Diagnostic BEFORE/AFTER + one confirmation, not a study trial')
    parser.add_argument('--exercise-correction', action='store_true', help='Recommit the existing full mask state permanently once, for API validation')
    parser.add_argument('--record-camera', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('results/live_camera_test'))
    args = parser.parse_args(argv)
    if args.duration < 0: parser.error('--duration must be nonnegative')
    if args.headless and (args.duration <= 0 or not (args.fixture_masks or args.masks)):
        parser.error('Headless test requires a finite --duration and --fixture-masks or --masks')
    config = load_live_config(args.config)
    config['camera']['index'] = args.camera_index
    config['record_camera'] = args.record_camera
    labels = [f'test_region_{i+1}' for i in range(4)] if args.fixture_masks else args.labels
    scenario = dict(components=labels, sensor_sequence=['NEGATIVE'], exhausted_result='INVALID')
    logger = TrialLogger(args.output, config, {'test':'live camera software diagnostic, not a tracking quality evaluation'})
    runtime = None
    report = {'pass':False, 'fixture_masks':args.fixture_masks, 'quality_evaluation':False}
    try:
        runtime = CameraRuntime(scenario, scenario_sensor(scenario), logger, live_config=config)
        if not runtime.source.healthy: raise OSError(runtime.message)
        if not args.headless:
            cv2.namedWindow('Live camera - researcher', cv2.WINDOW_NORMAL)
            def mouse(event, x, y, flags, param):
                if event == cv2.EVENT_LBUTTONDOWN:
                    try: runtime.mouse(x, y)
                    except ValueError as exc: print(exc, flush=True)
            cv2.setMouseCallback('Live camera - researcher', mouse)
        if args.fixture_masks or args.masks:
            runtime.freeze_setup()
            if args.fixture_masks:
                h, w = runtime.frozen.frame.image.shape[:2]
                r = runtime.roi; x, y, rw, rh = (r[k] for k in ('x','y','width','height'))
                for i, c in enumerate(runtime.review_components):
                    column, row = i%2, i//2
                    c.mask[y+rh//8+row*rh//2:y+3*rh//8+row*rh//2,
                           x+rw//8+column*rw//2:x+3*rw//8+column*rw//2] = True
                logger.event('diagnostic_fixture_initialization', notice='Synthetic rectangles on camera RGB. No meal semantics or tracking quality claimed')
            else: runtime.load_masks(args.masks)
            runtime.accept_masks()
        begin = time.monotonic(); ready_at = None; initialization_at = None; count = 0; last = -1
        last_print = 0.; sampled = corrected = correction_requested = False; sample_start_at = None
        timings = deque(maxlen=10000)  # Scalar intervals only, no RGB frames retained.
        previous = None
        while True:
            runtime.tick()
            now = time.monotonic()
            if runtime.worker.error: raise RuntimeError(runtime.worker.error)
            if not runtime.source.healthy: raise OSError(runtime.source.error or 'Camera frames stopped arriving')
            if runtime.ready and ready_at is None: ready_at = now
            if runtime.stage == 'INITIALIZING' and initialization_at is None: initialization_at = now
            if ready_at is None and initialization_at is not None and now-initialization_at > 60: raise RuntimeError('Initialization did not become ready within 60 seconds')
            packet = runtime.source.latest()
            if packet.frame.index != last:
                image = runtime.research_image()
                if args.headless:
                    ok, _ = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY,85])
                    if not ok: raise OSError('Preview JPEG encoding failed')
                else: cv2.imshow('Live camera - researcher', image)
                if ready_at is not None:
                    count += 1
                    if previous is not None: timings.append(now-previous)
                    previous = now
                last = packet.frame.index
            if now-last_print >= 1.:
                d = runtime.diagnostics(); t = d['tracking']
                latest = t['latest']
                latency = f"{latest['latency_seconds']*1000:.0f} ms" if latest else 'pending'
                age = f"{latest['tracking_age_seconds']*1000:.0f} ms" if latest else 'pending'
                print(f"Camera {d['camera']['capture_fps']:.2f} FPS | Cutie {t['tracking_fps']:.2f} FPS | latency {latency} | age {age} | {runtime.stage}", flush=True)
                last_print = now
            if args.exercise_sampling and ready_at is not None and runtime.ready:
                if sample_start_at is None and now-ready_at >= 2:
                    runtime.start(); sample_start_at = now
                elif sample_start_at is not None and not sampled and now-sample_start_at >= 2:
                    runtime.complete(); runtime.sampler.accept(); sampled = True
            if args.exercise_correction and ready_at is not None and now-ready_at >= 6 and runtime.ready and not runtime.sampler.pending and not correction_requested:
                runtime.freeze_setup(); correction_requested = True
            if correction_requested and not corrected and runtime.stage == 'CORRECTION REVIEW':
                runtime.accept_masks(); corrected = True
            if args.duration and ready_at is not None and now-ready_at >= args.duration: break
            key = (cv2.waitKey(1) & 255) if not args.headless else -1
            if key in {27, ord('q')}: break
            if key >= 0:
                try:
                    if key == 32: runtime.start()
                    elif key in {10,13} and not runtime.review: runtime.complete()
                    elif key == ord('y') and not runtime.review: runtime.sampler.accept()
                    else: runtime.key(key)
                except ValueError as exc: print(exc, flush=True)
            time.sleep(.002)
        elapsed = time.monotonic()-ready_at if ready_at is not None else 0.
        report.update(runtime.diagnostics(), preview_fps=(count-1)/elapsed if count>1 else 0.,
                      preview_frames=count, active_test_seconds=elapsed, total_seconds=time.monotonic()-begin,
                      preview_interval_p95_ms=float(np.percentile(list(timings),95)*1000) if timings else None,
                      sample_events=len(runtime.sampler.samples), sampling_exercised=sampled,
                      correction_exercised=corrected and runtime.worker.correction_count==1,
                      notice='Preview loop/display or JPEG production rate; browser paint FPS is not directly measured')
        report['pass'] = bool(runtime.ready and count>0 and
                              (not args.exercise_sampling or sampled) and
                              (not args.exercise_correction or report['correction_exercised']))
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        if runtime:
            try: runtime.close(); report['clean_shutdown'] = True
            except Exception as exc: report.update(clean_shutdown=False, shutdown_error=str(exc), **{'pass':False})
        else: logger.close('diagnostic_failed')
        if not args.headless: cv2.destroyAllWindows()
        logger._json(logger.path/'live_camera_test.json', report)
        print(json.dumps(dict(report=report, output=str(logger.path.resolve())), indent=2), flush=True)
    return 0 if report['pass'] else 2


if __name__ == '__main__': sys.exit(main())
