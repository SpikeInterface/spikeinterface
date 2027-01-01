import pytest
import os
import numpy as np
from copy import deepcopy

import spikeinterface.core as si
import spikeinterface.preprocessing as spre
import spikeinterface.extractors as se
from spikeinterface.core import generate_recording, NumpyRecording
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


def test_highpass_spatial_filter_agc_epsilon_matches_depth_order():
    """Reordering channels before highpass_spatial_filter must not change filtered traces.

    When channels are not already sorted by depth, HighPassSpatialFilterSegment sorts
    traces by ``order_f`` before calling ``agc()``, so ``epsilon_values_for_agc`` must
    be reordered with ``order_f`` as well.
    """
    rng = np.random.default_rng(0)
    num_channels = 32
    num_samples = 6000
    # Strongly varying per-channel scales so misaligned AGC epsilons are clearly visible.
    scales = np.geomspace(1.0, 1000.0, num_channels).astype(np.float32)
    traces_sorted = (rng.normal(0, 1.0, size=(num_samples, num_channels)) * scales).astype(np.float32)
    rms_sorted = np.sqrt(np.mean(traces_sorted**2, axis=0))

    locations_sorted = np.column_stack([np.zeros(num_channels), np.arange(num_channels) * 20.0])
    rec_sorted = NumpyRecording(traces_list=[traces_sorted], sampling_frequency=30000.0)
    rec_sorted.set_dummy_probe_from_locations(locations_sorted)

    # Same physical channels in a non-symmetric shuffled order (forces non-None order_f
    # with order_f != order_r, catching any confusion between forward and reverse order).
    perm = rng.permutation(num_channels)
    inv_perm = np.argsort(perm)
    assert not np.array_equal(perm, inv_perm)
    rec_permuted = NumpyRecording(traces_list=[traces_sorted[:, perm]], sampling_frequency=30000.0)
    rec_permuted.set_dummy_probe_from_locations(locations_sorted[perm])

    out_sorted = spre.highpass_spatial_filter(
        rec_sorted, n_channel_pad=2, epsilon=0.5, rms_values=rms_sorted
    ).get_traces()
    out_permuted = spre.highpass_spatial_filter(
        rec_permuted, n_channel_pad=2, epsilon=0.5, rms_values=rms_sorted[perm]
    ).get_traces()

    np.testing.assert_allclose(out_permuted[:, inv_perm], out_sorted, rtol=1e-5, atol=1e-5)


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
