"""Download/load the selected real checkpoints and export initial proposals only."""
import argparse
import logging
from src.config import load_config
from src.data_logger import TrialLogger
from src.segmentation import GroundedSAM2Segmenter
from src.ui import ResearchUI
from src.video_source import FileVideoSource


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--labels", nargs="+", default=["chicken", "rice", "broccoli"])
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config()
    config.update(video=args.image, food_labels=args.labels, device=args.device)
    source = FileVideoSource(args.image)
    logger = TrialLogger(config["output_path"], config)
    try:
        segmenter = GroundedSAM2Segmenter(config["model"], args.device)
        frame = source.read(0)
        components = segmenter.segment(frame.image, args.labels)
        logger.state["model"] = segmenter.metadata()
        logger.save_components(components, 0, "proposed")
        logger.save_image("frames/initial.png", frame.image)
        logger.save_image("segmentation.png", ResearchUI().render(frame, ["PRETRAINED PROPOSALS", "Review required; no samples created"], components))
        logger.close("segmentation_inspection")
        print(f"Model check: {len(components)} proposals; {logger.path.resolve()}")
    except BaseException:
        logger.close("failed")
        raise
    finally:
        source.close()


if __name__ == "__main__":
    main()
