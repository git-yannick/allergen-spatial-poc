from copy import deepcopy
import cv2
import numpy as np
import pytest
from src.change_detection import RGBChangeDetector
from src.config import DEFAULTS


def config(**overrides):
    return {**deepcopy(DEFAULTS["change_detection"]), "align": False, "margin_pixels": 0,
            "blur_kernel": 1, "min_region_area": 2, **overrides}


def test_known_normalized_change_score_and_noise():
    before = np.zeros((40, 40, 3), np.uint8)
    after = before.copy()
    after[10:20, 10:20] = 200
    mask = np.zeros((40, 40), bool)
    mask[5:25, 5:25] = True
    result = RGBChangeDetector(config()).compare(before, after, mask, mask)
    assert result.score == pytest.approx(.25)
    assert result.detected and result.mask.sum() == 100
    noisy = before+3
    assert not RGBChangeDetector(config()).compare(before, noisy, mask, mask).detected
    assert RGBChangeDetector(config()).compare(before, before, mask, mask).score == 0
    empty = np.zeros_like(mask)
    assert not RGBChangeDetector(config()).compare(before, after, empty, empty).valid


def test_background_alignment_suppresses_camera_translation():
    rng = np.random.default_rng(7)
    before = rng.integers(0, 200, (180, 240, 3), dtype=np.uint8)
    transform = np.float32([[1, 0, 5], [0, 1, 3]])
    after = cv2.warpAffine(before, transform, (240, 180))
    mask = np.zeros((180, 240), np.uint8)
    mask[60:100, 80:140] = 1
    moved = cv2.warpAffine(mask, transform, (240, 180)).astype(bool)
    result = RGBChangeDetector(config(align=True)).compare(before, after, mask.astype(bool), moved)
    assert result.valid and result.score < .02
    assert result.metadata["before_to_after_translation"] == pytest.approx([5, 3], abs=.1)
