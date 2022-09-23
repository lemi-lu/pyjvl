import numpy as np
from pyjvl.core.utilities.region import (polygon_to_mask, mask_to_polygon,
                                         mask_to_rle, rle_to_mask)


def test_polygon_to_mask():
    poly = [[8.0, 4.0], [16.0, 4.0], [16.0, 9.0], [8.0, 9.0]]
    mask = polygon_to_mask(poly)
    new_poly = mask_to_polygon(mask)
    assert (np.array(poly) == np.array(new_poly)).all()


def test_mask_to_polygon():
    mask = np.zeros((10, 20), dtype=np.uint8)
    mask[5:10, 8:15] = 255
    poly = mask_to_polygon(mask)
    new_mask = polygon_to_mask(poly)
    assert (mask[:10, :15] == new_mask[:10, :15]).all()


def test_mask_to_rle():
    mask = np.zeros((10, 20), dtype=np.uint8)
    rle = mask_to_rle(mask)

    assert len(rle) == 0

    mask[0, 0] = 255
    rle = mask_to_rle(mask)
    assert (rle == np.array([[0, 0, 0]])).all()

    mask[:] = 0
    mask[0, -1] = 255
    rle = mask_to_rle(mask)
    assert (rle == np.array([[19, 19, 0]])).all()

    mask[:] = 0
    mask[-1, -1] = 255
    rle = mask_to_rle(mask)
    assert (rle == [[19, 19, 9]]).all()


def test_rle_to_mask():
    pass
