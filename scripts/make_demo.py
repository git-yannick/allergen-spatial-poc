"""Write synthetic prerecorded input for exercising actual file decoding."""
import argparse
from pathlib import Path
import cv2
from src.video_source import DemoVideoSource


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/demo")
    parser.add_argument("--images", action="store_true", help="Also export an image sequence")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    source = DemoVideoSource()
    writer = cv2.VideoWriter(str(output / "meal.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), source.fps, (640, 420))
    if not writer.isOpened():
        raise RuntimeError("MP4 writer unavailable in this OpenCV build")
    if args.images:
        (output / "frames").mkdir(exist_ok=True)
    try:
        for index in range(source.frame_count):
            image = source.read(index).image
            writer.write(image)
            if args.images and not cv2.imwrite(str(output / "frames" / f"frame_{index:04d}.png"), image):
                raise OSError("Could not save image sequence")
    finally:
        writer.release()
    print(f"Synthetic MP4 written: {(output / 'meal.mp4').resolve()}")


if __name__ == "__main__":
    main()
