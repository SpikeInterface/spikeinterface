"""``row_median`` against ``np.median``: equal values and dtype for int8 to uint16 over the full range and with
ties, saturated channels, a median jumping outside the histogram, any channel count, and column-major, reversed
and strided input; other dtypes, byte-swapped included, take ``np.median`` itself."""

import numpy as np
import pytest

from spikeinterface.core.numerics import row_median
from spikeinterface.core.numerics.median import HAVE_NUMBA, _INT_WINDOW


def assert_matches_np_median(x):
    median = row_median(x)
    expected = np.median(x, axis=1, keepdims=True)
    assert median.dtype == expected.dtype
    np.testing.assert_array_equal(median, expected)


@pytest.mark.skipif(not HAVE_NUMBA, reason="integer rows fall back to np.median without numba")
@pytest.mark.parametrize("dtype", ["int16", "uint16", "int8", "uint8"])
@pytest.mark.parametrize("num_channels", [1, 2, 3, 384])
def test_row_median_int(dtype, num_channels):
    from spikeinterface.core.numerics.median import _int_row_median  # defined only with numba

    rng = np.random.default_rng(0)
    info = np.iinfo(dtype)
    full_range = rng.integers(info.min, info.max, (300, num_channels), endpoint=True).astype(dtype)
    ties = rng.integers(max(info.min, -3), 4, (300, num_channels)).astype(dtype)
    for x in (full_range, ties, full_range[:, ::-1], full_range[::2], np.asfortranarray(full_range)):
        assert_matches_np_median(x)
        # row_median sends few channels to np.median, so test the kernel there directly
        np.testing.assert_array_equal(_int_row_median(x, _INT_WINDOW), np.median(x, axis=1))


@pytest.mark.parametrize("dtype", [">i2", ">u2", "float32", "float16"])
def test_row_median_other_dtypes(dtype):
    x = np.random.default_rng(0).integers(0, 200, (300, 384)).astype(dtype)
    assert_matches_np_median(x)


@pytest.mark.skipif(not HAVE_NUMBA, reason="integer rows fall back to np.median without numba")
def test_row_median_int_outside_window():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 10, (1000, 384)).astype("int16")
    x[:, 10] = np.iinfo("int16").max  # a saturated channel
    x[:, 11] = np.iinfo("int16").min
    x[500:] += 5000  # the median jumps beyond the histogram window
    assert_matches_np_median(x)
