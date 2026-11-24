import numpy as np
from benchmarks.validate_cutie_roi_resolution import CoordinateChain, validate
from src.tracking_roi import FixedTrackingROI


def test_crop_resize_coordinate_chain_and_existing_consumers():
    result=validate()
    assert result['passed'] and len(result['cases'])==6
    assert all(case['passed'] for case in result['cases'])


def test_half_open_edges_differ_from_pixel_centers():
    chain=CoordinateChain(FixedTrackingROI(0,48,360,464,(640,360)),(288,371))
    assert np.allclose(chain.box([0,48,360,512]),[0,0,288,371])
    assert np.allclose(chain.point((0,48)),[-.1,.5*371/464-.5])
    assert not np.allclose(chain.point((0,48)),[0,0])
