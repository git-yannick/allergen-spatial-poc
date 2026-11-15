import cv2
import numpy as np
import pytest
from src.video_source import FileVideoSource


def test_image_sequence_sort_seek_and_shape_check(tmp_path):
    for index in [10, 2, 1]:
        assert cv2.imwrite(str(tmp_path / f"frame{index}.png"), np.full((30, 40, 3), index, np.uint8))
    source = FileVideoSource(tmp_path, sequence_fps=10)
    assert source.frame_count == 3
    assert [int(source.read(i).image[0, 0, 0]) for i in range(3)] == [1, 2, 10]
    assert source.read(2).timestamp == .2
    with pytest.raises(IndexError):
        source.read(3)
    cv2.imwrite(str(tmp_path / "frame10.png"), np.zeros((10, 10, 3), np.uint8))
    with pytest.raises(ValueError, match="dimensions"):
        source.read(2)
    source.close()


def test_mp4_roundtrip_and_backward_seek(tmp_path):
    path = tmp_path / "test.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (64, 48))
    assert writer.isOpened(), "Install a GUI-enabled OpenCV build with MP4 support"
    for index in range(8):
        writer.write(np.full((48, 64, 3), index*25, np.uint8))
    writer.release()
    source = FileVideoSource(path)
    assert source.frame_count == 8 and source.fps == pytest.approx(20)
    assert source.read(7).image.mean() > 150
    assert source.read(1).image.mean() < 40
    assert source.read(6).timestamp == .3
    source.close()
