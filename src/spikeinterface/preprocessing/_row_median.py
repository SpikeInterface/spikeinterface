"""Exact per-row median of a ``(T, C)`` array, for common median referencing.

``np.median(axis=1)`` partitions each row with data-dependent branches, mispredicting about one per value.
Integer rows of at most 16 bits go through the histogram kernel in ``_row_median_numba`` instead, which equals
``np.median``.
"""

from __future__ import annotations

import importlib.util
from functools import cache

import numpy as np

HAVE_NUMBA = importlib.util.find_spec("numba") is not None

# Histogram bins; a row whose middle values fall outside the window is sorted instead.
_INT_WINDOW = 1024
# Below this channel count, np.median's partition costs less than the kernel's per-row setup.
_MIN_INT_CHANNELS = 4


def row_median(traces: np.ndarray) -> np.ndarray:
    """Median of each row of a 2D array, as ``(T, 1)`` in ``np.median``'s output dtype.

    Native-endian integer input of at most 16 bits and at least 4 channels uses a numba kernel when numba is
    installed. Other input uses ``np.median``.
    """
    if (
        HAVE_NUMBA
        and traces.ndim == 2
        and traces.shape[0] > 0
        and traces.dtype.kind in "iu"
        and traces.dtype.itemsize <= 2
        and traces.dtype.isnative  # numba rejects byte-swapped arrays
        and traces.shape[1] >= _MIN_INT_CHANNELS
    ):
        # The kernel reads column-major traces in place, which beats copying them.
        return _get_int_kernel()(traces, _INT_WINDOW)[:, np.newaxis]
    return np.median(traces, axis=1, keepdims=True)


@cache
def _get_int_kernel():
    from ._row_median_numba import int_row_median

    return int_row_median
