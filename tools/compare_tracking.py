"""Side-by-side existing tracking MP4s. No inference or tracking is rerun."""
import argparse
from pathlib import Path
import cv2
import numpy as np


def compare_videos(old_path, new_path, output, old_title="LEGACY OPTICAL FLOW", new_title="SAM 2.1 VIDEO | SAME INITIAL MASKS"):
    output = Path(output).resolve()
    if output in {Path(old_path).resolve(), Path(new_path).resolve()}: raise ValueError("Output must differ from both input videos")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.stem+".tmp.mp4")
    left, right = cv2.VideoCapture(str(old_path)), cv2.VideoCapture(str(new_path))
    writer = None
    try:
        if not left.isOpened() or not right.isOpened(): raise ValueError("Both completed tracking videos must exist")
        fps = left.get(cv2.CAP_PROP_FPS)
        expected = int(left.get(cv2.CAP_PROP_FRAME_COUNT))
        if not np.isclose(fps, right.get(cv2.CAP_PROP_FPS), atol=.01) or expected != int(right.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise ValueError("Comparison requires matching source frame counts and FPS")
        written = 0
        while True:
            la, a = left.read(); rb, b = right.read()
            if not la and not rb: break
            if not la or not rb: raise ValueError("A comparison input stopped decoding early")
            height = max(a.shape[0], b.shape[0])
            width = a.shape[1]+b.shape[1]
            canvas = np.full((height+44+(height+44)%2, width+width%2, 3), 24, np.uint8)
            canvas[44:44+a.shape[0], :a.shape[1]] = a
            canvas[44:44+b.shape[0], a.shape[1]:a.shape[1]+b.shape[1]] = b
            for title, x, width in [(old_title, 8, a.shape[1]), (new_title, a.shape[1]+8, b.shape[1])]:
                scale = min(.58, .58*(width-16)/max(cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, .58, 1)[0][0], 1))
                cv2.putText(canvas, title, (x, 28), cv2.FONT_HERSHEY_SIMPLEX, scale, (240, 240, 240), 1, cv2.LINE_AA)
            if writer is None:
                size = (canvas.shape[1], canvas.shape[0])
                writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                if not writer.isOpened(): raise ValueError("MP4 writer unavailable")
            writer.write(canvas); written += 1
        writer.release(); writer = None
        if written != expected: raise ValueError("Comparison input frame count differs from metadata")
        capture = cv2.VideoCapture(str(temp))
        count = 0
        while True:
            ok, image = capture.read()
            if not ok: break
            if (image.shape[1], image.shape[0]) != size: raise ValueError("Comparison geometry changed")
            count += 1
        capture.release()
        if count != expected: raise ValueError("Comparison failed decode validation")
        temp.replace(output)
        return str(output)
    finally:
        left.release(); right.release()
        if writer is not None: writer.release()
        temp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", required=True)
    parser.add_argument("--new", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--old-title", default="LEGACY OPTICAL FLOW", help="Caption for the actual baseline; set this for SAM-to-SAM comparisons")
    parser.add_argument("--new-title", default="SAM 2.1 VIDEO | SAME INITIAL MASKS")
    args = parser.parse_args(argv)
    print(compare_videos(args.old, args.new, args.output, args.old_title, args.new_title))


if __name__ == "__main__":
    main()
