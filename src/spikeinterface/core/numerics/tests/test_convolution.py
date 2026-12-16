"""``OverlapSaveConvolver`` against ``oaconvolve(mode="valid")``: float and integer input, rounded integer output,
signals shorter and longer than one FFT block, and enough channels to span several channel blocks."""

import numpy as np
import pytest

from spikeinterface.core.numerics import OverlapSaveConvolver

# The core tests run without scipy, which the convolver needs.
pytest.importorskip("scipy")


@pytest.mark.parametrize("dtype", ["float32", "float64", "int16"])
@pytest.mark.parametrize("num_samples, num_taps", [(40, 31), (3000, 31), (30000, 503)])
def test_overlap_save_matches_oaconvolve(dtype, num_samples, num_taps):
    from scipy.signal import oaconvolve

    rng = np.random.default_rng(0)
    traces = (rng.standard_normal((num_samples, 300)) * 100).astype(dtype)
    kernel = rng.standard_normal(num_taps)
    convolver = OverlapSaveConvolver(kernel)
    expected = oaconvolve(traces.astype("float64"), kernel[:, np.newaxis], mode="valid", axes=0)

    out = convolver(traces, np.empty(expected.shape, dtype="float64"))
    atol = 1e-9 if dtype == "float64" else 1e-3 * np.abs(expected).max()
    np.testing.assert_allclose(out, expected, rtol=0, atol=atol)

    # Integer output is rounded. float32 error near a half-integer can round the other way.
    out_int = convolver(traces, np.empty(expected.shape, dtype="int32"))
    assert np.abs(out_int - np.rint(expected)).max() <= (0 if dtype == "float64" else 1)

    # The cached spectrum gives the same result on a second call.
    np.testing.assert_array_equal(convolver(traces, np.empty_like(out)), out)
