"""Discover generic OpenCV cameras and save diagnostic frames, without ML."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2

from src.camera_source import CameraSource


def inspect(index, args):
    source = CameraSource(dict(index=index, width=args.width, height=args.height, fps=args.fps,
                               startup_timeout=args.startup_timeout))
    directory = Path(args.output)/f'camera_{index}'
    directory.mkdir(parents=True, exist_ok=True)
    report = dict(camera_index=index, opened=False, frame_read_success=False)
    try:
        source.start()
        report['opened'] = True
        begin = time.monotonic(); first = source.latest().frame.index
        last = -1; saved = 0; last_saved = -1.
        while time.monotonic()-begin < args.duration:
            packet = source.buffer.wait_after(last, .1)
            if packet is None:
                if not source.healthy: raise OSError(source.error or 'Camera read timed out')
                continue
            report['frame_read_success'] = True
            last = packet.frame.index
            if saved < 3 and time.monotonic()-last_saved >= args.duration/3:
                if not cv2.imwrite(str(directory/f'frame_{saved:02d}.jpg'), packet.frame.image): raise OSError('Cannot save diagnostic frame')
                saved += 1; last_saved = time.monotonic()
            if args.display:
                cv2.imshow('Generic camera diagnostic - Q exits', packet.frame.image)
                if cv2.waitKey(1) & 255 in {27, ord('q')}: break
        report.update(source.metadata())
        report.update(average_capture_fps=(source.latest().frame.index-first)/max(time.monotonic()-begin, 1e-9),
                      test_frames_saved=saved, duration_seconds=time.monotonic()-begin)
    except (OSError, ValueError, cv2.error) as exc:
        report.update(source.metadata()); report['error'] = str(exc)
    finally:
        try: source.close()
        except OSError as exc: report['shutdown_error'] = str(exc)
        if args.display: cv2.destroyAllWindows()
    report['pass'] = bool(report['opened'] and report['frame_read_success'] and not report.get('error') and not report.get('shutdown_error'))
    (directory/'diagnostic.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera-index', type=int, help='Omit to probe indices 0 through --max-index')
    parser.add_argument('--max-index', type=int, default=2)
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--height', type=int, default=1080)
    parser.add_argument('--fps', type=float, default=30)
    parser.add_argument('--duration', type=float, default=3)
    parser.add_argument('--startup-timeout', type=float, default=8)
    parser.add_argument('--output', default='results/camera_test')
    parser.add_argument('--display', action='store_true')
    args = parser.parse_args(argv)
    if args.duration <= 0: parser.error('--duration must be positive')
    indices = [args.camera_index] if args.camera_index is not None else range(args.max_index+1)
    reports = [inspect(index, args) for index in indices]
    print('Available camera indices:', [r['camera_index'] for r in reports if r['pass']])
    return 0 if any(r['pass'] for r in reports) else 2


if __name__ == '__main__': sys.exit(main())
