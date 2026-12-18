import pytest
import os
import numpy as np
from copy import deepcopy

import spikeinterface.core as si
import spikeinterface.preprocessing as spre
import spikeinterface.extractors as se
from spikeinterface.core import generate_recording, NumpyRecording
import importlib
import importlib.util

ON_GITHUB = bool(os.getenv("GITHUB_ACTIONS"))

DEBUG = False
if DEBUG:
    import matplotlib.pyplot as plt

    plt.ion()
    plt.show()

# ----------------------------------------------------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------------------------------------------------


@pytest.mark.skipif(
    importlib.util.find_spec("ibldsp") is None or importlib.util.find_spec("spikeglx") is None or ON_GITHUB,
    reason="Only local. Requires ibl-neuropixel install",
)
@pytest.mark.parametrize("lagc", [False, 1, 300])
def test_highpass_spatial_filter_real_data(lagc):
    """
    Test highpass spatial filter IBL vs. SI implimentations. Download
    a real dataset from SI repo, run both pipelines and check results.

    Requires a bit of exchanging argument types for differences in inputs
    between IBL and SI.

    Cycle through the lagc (automatic gain control) arguments (default
    is IBL default params, False and None are no lagc. Do this here rather
    than in larger test below to avoid unecessary tests, of every
    combination with False and None.

    Argument changes:
        - lagc is changed to a dictionary, so that sampling_interval
          can be easily passed to IBL helper function, and so that
          window_length can be specified in seconds.

        - ntr_pad can be None for SI, lagc can be "default", None or False.

    use DEBUG = true to visualise.

    """
    import ibldsp.voltage
    import neuropixel

    local_path = si.download_dataset(remote_path="spikeglx/Noise4Sam_g0")
    si_recording = se.read_spikeglx(local_path, stream_id="imec0.ap")
    si_recording = spre.astype(si_recording, "float")
    recording_ps = spre.phase_shift(si_recording)
    recording_hp = spre.highpass_filter(recording_ps, freq_min=300, filter_order=3)
    recording_hps = spre.highpass_spatial_filter(recording_hp)
    raw = si_recording.get_traces().astype(np.float32).T * neuropixel.S2V_AP
    si_filtered = recording_hps.get_traces().astype(np.float32).T * neuropixel.S2V_AP

    destripe = ibldsp.voltage.destripe(raw, fs=30_000, neuropixel_version=1)

    if DEBUG:
        from viewephys.gui import viewephys

        eqc = {}
        eqc["si_filtered"] = viewephys(si_filtered, fs=30_000, title="si_filtered")
        eqc["ibl_filtered"] = viewephys(destripe, fs=30_000, title="ibl_filtered")

    np.testing.assert_allclose(si_filtered[12:120, 300:800], destripe[12:120, 300:800], atol=1e-05, rtol=0)


@pytest.mark.parametrize("ntr_pad", [None, 0, 31])
@pytest.mark.parametrize("ntr_tap", [None, 5])
@pytest.mark.parametrize("lagc", [False, 300, 1232])
@pytest.mark.parametrize("butter_kwargs", [None, {"N": 5, "Wn": 0.12}])
@pytest.mark.parametrize("num_channels", [32, 64])
def test_highpass_spatial_filter_synthetic_data(num_channels, ntr_pad, ntr_tap, lagc, butter_kwargs):
    """
    Generate a short recording, run it through SI and IBL version, check outputs match. Used to
    check many combinations of possible inputs.
    """
    options = dict(lagc=lagc, ntr_pad=ntr_pad, ntr_tap=ntr_tap, butter_kwargs=butter_kwargs)

    durations = [2, 2]
    si_recording = generate_recording(num_channels=num_channels, durations=durations, seed=100)

    _, si_highpass_spatial_filter = run_si_highpass_filter(si_recording, get_traces=False, **options)
    frames = [(0, 500), (30000, 33000), (57000, 60000)]
    # only test trace retrieval here
    for seg in range(si_recording.get_num_segments()):
        for frame in frames:
            raw_traces = si_recording.get_traces(segment_index=seg, start_frame=frame[0], end_frame=frame[1])
            si_filtered = si_highpass_spatial_filter.get_traces(
                segment_index=seg, start_frame=frame[0], end_frame=frame[1]
            )
            assert raw_traces.shape == si_filtered.shape


def test_highpass_spatial_filter_with_dead_channels():
    """Regression test: AGC must handle dead (all-zero) channels without broadcast error.

    PR #4286 changed epsilon from a scalar to a per-channel array, but the agc()
    function indexed gain with ~dead_channels without applying the same mask to
    epsilons, causing a broadcast error when any channels had zero signal.
    """
    num_channels = 32
    rec = generate_recording(num_channels=num_channels, durations=[0.5])
    # Materialize traces and zero out 3 channels to make them "dead"
    traces = rec.get_traces().copy()
    traces[:, [0, 15, 31]] = 0.0
    rec_with_dead = NumpyRecording(
        traces_list=[traces], sampling_frequency=rec.sampling_frequency, channel_ids=rec.channel_ids
    )
    rec_with_dead.set_probe(rec.get_probe())
    filtered = spre.highpass_spatial_filter(rec_with_dead, n_channel_pad=2)
    result = filtered.get_traces()
    assert result.shape == traces.shape


@pytest.mark.parametrize("n_channel_pad", [0, 31])
@pytest.mark.parametrize("n_channel_taper", [0, 5])
@pytest.mark.parametrize("apply_agc", [True, False])
def test_filter_matrix_matches_scipy_filter(monkeypatch, n_channel_pad, n_channel_taper, apply_agc):
    """
    The spatial filter is applied as one precomputed matrix along the channel axis. Check it against
    running the scipy filter along every sample, which is still used for very wide recordings.
    """
    # `spikeinterface.preprocessing.highpass_spatial_filter` is the function, so get the module by name
    hsf_module = importlib.import_module("spikeinterface.preprocessing.highpass_spatial_filter")

    rec = generate_recording(num_channels=64, durations=[1.0], seed=0)
    kwargs = dict(n_channel_pad=n_channel_pad, n_channel_taper=n_channel_taper, apply_agc=apply_agc, dtype="float64")

    rec_matrix = spre.highpass_spatial_filter(rec, **kwargs)
    assert rec_matrix.segments[0].spatial_filter_matrix is not None

    monkeypatch.setattr(hsf_module, "MAX_CHANNELS_FOR_FILTER_MATRIX", 0)
    rec_scipy = spre.highpass_spatial_filter(rec, rms_values=rec_matrix._kwargs["rms_values"], **kwargs)
    assert rec_scipy.segments[0].spatial_filter_matrix is None

    traces_matrix = rec_matrix.get_traces(start_frame=1000, end_frame=20000)
    traces_scipy = rec_scipy.get_traces(start_frame=1000, end_frame=20000)
    scale = np.abs(traces_scipy).max()
    assert scale > 0
    # the scipy path filters in single precision when there is no taper, so compare at that level
    np.testing.assert_allclose(traces_matrix, traces_scipy, rtol=0, atol=1e-5 * scale)


def test_agc_with_and_without_dead_channels():
    """agc takes a shortcut when no channel is dead. Both branches must divide by max(epsilon, gain)."""
    from scipy.signal import fftconvolve
    from spikeinterface.preprocessing.highpass_spatial_filter import agc

    rng = np.random.default_rng(0)
    window = np.hanning(101)
    window /= window.sum()
    epsilons = np.full(8, 1e-3)

    for dead in ([], [2, 5]):
        traces = rng.normal(size=(2000, 8)).astype("float32")
        traces[:, dead] = 0
        gain_expected = fftconvolve(np.abs(traces), window[:, None], mode="same", axes=0)
        expected = traces / np.maximum(epsilons, gain_expected)
        expected[:, dead] = 0

        out, gain = agc(traces.copy(), window=window, epsilons=epsilons)
        np.testing.assert_array_equal(gain, gain_expected)
        np.testing.assert_allclose(out, expected, rtol=1e-6)


@pytest.mark.parametrize("dtype", [np.int16, np.float32, np.float64])
def test_dtype_stability(dtype):
    """
    Check that the dtype of the recording and
    output data is as expected, as data is cast to float32
    during filtering.
    """
    num_chan = 32
    si_recording = generate_recording(num_channels=num_chan, durations=[2])
    si_recording.set_property("gain_to_uV", np.ones(num_chan))
    si_recording.set_property("offset_to_uV", np.ones(num_chan))
    si_recording = spre.astype(si_recording, dtype)

    assert si_recording.dtype == dtype

    highpass_spatial_filter = spre.highpass_spatial_filter(si_recording, n_channel_pad=2)

    assert highpass_spatial_filter.dtype == dtype

    filtered_data_unscaled = highpass_spatial_filter.get_traces(return_in_uV=False)

    assert filtered_data_unscaled.dtype == dtype

    filtered_data_scaled = highpass_spatial_filter.get_traces(return_in_uV=True)

    assert filtered_data_scaled.dtype == np.float32


# ----------------------------------------------------------------------------------------------------------------------
# Test Utils
# ----------------------------------------------------------------------------------------------------------------------


def process_args_for_si(si_recording, lagc):
    """"""
    if isinstance(lagc, bool) and not lagc:
        agc_window_length_s = None
        apply_agc = False
    else:
        assert lagc > 0
        ts = 1 / si_recording.sampling_frequency
        window_s = lagc * ts
        agc_window_length_s = window_s
        apply_agc = True
    si_agc_params = {"apply_agc": apply_agc, "agc_window_length_s": agc_window_length_s}

    return si_agc_params


def process_args_for_ibl(butter_kwargs, ntr_pad, lagc):
    """"""
    if butter_kwargs is None:
        butter_kwargs_ = {"N": 3, "Wn": 0.01}
    else:
        butter_kwargs_ = deepcopy(butter_kwargs)
    if "btype" not in butter_kwargs_:
        butter_kwargs_["btype"] = "highpass"

    if ntr_pad is None:
        ntr_pad = 0

    if lagc in [None, False]:
        lagc = 0

    return butter_kwargs_, ntr_pad, lagc


def run_si_highpass_filter(si_recording, ntr_pad, ntr_tap, lagc, butter_kwargs, get_traces=True):
    """"""
    si_lagc = process_args_for_si(si_recording, lagc)
    if butter_kwargs is not None:
        highpass_butter_order = butter_kwargs["N"]
        highpass_butter_wn = butter_kwargs["Wn"]
        butter_kwargs = dict(highpass_butter_order=highpass_butter_order, highpass_butter_wn=highpass_butter_wn)
    else:
        butter_kwargs = {}

    si_highpass_spatial_filter = spre.highpass_spatial_filter(
        si_recording, n_channel_pad=ntr_pad, n_channel_taper=ntr_tap, **si_lagc, **butter_kwargs
    )

    if get_traces:
        si_filtered = si_highpass_spatial_filter.get_traces(return_in_uV=True)
    else:
        si_filtered = False

    return si_filtered, si_highpass_spatial_filter


def run_ibl_highpass_filter(ibl_data, ntr_pad, ntr_tap, lagc, butter_kwargs):
    import ibldsp.voltage

    butter_kwargs, ntr_pad, lagc = process_args_for_ibl(butter_kwargs, ntr_pad, lagc)
    ibl_filtered = ibldsp.voltage.kfilt(ibl_data, None, ntr_pad, ntr_tap, lagc, butter_kwargs).T

    return ibl_filtered


if __name__ == "__main__":
    test_highpass_spatial_filter_real_data(lagc=False)
    test_highpass_spatial_filter_synthetic_data(64, None, None, 1232, None)
