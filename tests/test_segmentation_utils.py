from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from gtpost.segmentation import segmentation_utils as seg_utils


@pytest.fixture
def sample_array():
    return np.array(
        [
            3,
            2,
            1.5,
            1,
            0.5,
            0.25,
            0,
            -0.25,
            -0.5,
            -1,
            -1.5,
            -2,
            -2.5,
            -3,
            -4,
            -5,
            -6,
            -8,
            -10,
        ],
        dtype=np.float32,
    )


@pytest.mark.unittest
def test_centered_log_normalization(sample_array):
    result = seg_utils.centered_log_normalization(
        array=sample_array, left_value=-8, right_value=2, center=0, k=3
    )
    assert result.shape == sample_array.shape
    assert result.dtype == np.uint8
