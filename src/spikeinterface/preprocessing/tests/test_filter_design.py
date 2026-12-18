import numpy as np
import pytest

from spikeinterface import NumpyRecording, load
from spikeinterface.core.testing import check_chunk_invariance
from spikeinterface.preprocessing import design_fir_bandpass, design_fir_highpass, filter

FS = 30_000.0


def center_filter(recording, taps, **kwargs):
    return filter(recording, coeff=(np.asarray(taps), [1.0]), filter_mode="ba", direction="center", **kwargs)


def symmetric_taps(num_taps, seed):
    half = np.random.default_rng(seed).standard_normal(num_taps // 2 + 1)
    return np.concatenate([half, half[-2::-1]])


@pytest.fixture(scope="module")
def recording():
    rng = np.random.default_rng(0)
    traces = (rng.standard_normal((20_000, 6)) * 50).astype(np.float32)
    return NumpyRecording(traces, FS)


def test_center_matches_direct_convolution(recording):
    taps = symmetric_taps(31, seed=1)
    traces = recording.get_traces().astype(np.float64)
    expected = np.stack([np.convolve(traces[:, c], taps, mode="same") for c in range(traces.shape[1])], axis=1)
    out = center_filter(recording, taps).get_traces()
    np.testing.assert_allclose(out, expected, atol=1e-5 * np.abs(expected).max())


def test_center_chunk_invariance(recording):
    rec = center_filter(recording, design_fir_bandpass(300.0, 6000.0, FS))
    scale = np.abs(rec.get_traces()).max()
    for chunk_size in (997, 7001):
        check_chunk_invariance(rec, chunk_size, atol=1e-5 * scale)


def test_center_save_load(tmp_path):
    from spikeinterface.core import generate_recording

    parent = generate_recording(num_channels=4, durations=[1.0], sampling_frequency=FS, seed=0)
    rec = center_filter(parent, symmetric_taps(15, seed=4))
    rec.dump_to_json(tmp_path / "rec.json")
    np.testing.assert_array_equal(load(tmp_path / "rec.json").get_traces(), rec.get_traces())


def test_center_invalid_arguments(recording):
    with pytest.raises(ValueError, match="FIR"):
        filter(recording, coeff=([1.0, 2.0, 1.0], [1.0, 0.5]), filter_mode="ba", direction="center")
    with pytest.raises(ValueError, match="symmetric"):
        center_filter(recording, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="symmetric"):
        center_filter(recording, [1.0, 1.0])
    with pytest.raises(ValueError, match="margin"):
        center_filter(recording, symmetric_taps(31, seed=1), margin_ms=0.1)


def response_db(taps, freqs):
    import scipy.signal

    return 20 * np.log10(np.abs(scipy.signal.freqz(taps, worN=np.asarray(freqs, dtype=float), fs=FS)[1]))


@pytest.mark.parametrize(
    "freq_min, freq_max, transition_low_hz, transition_high_hz, stopband_db",
    [(300.0, 6000.0, 175.0, 2000.0, 45.0), (300.0, 6000.0, 400.0, 2000.0, 60.0), (500.0, 3000.0, 600.0, 300.0, 40.0)],
)
def test_design_fir_bandpass_meets_spec(freq_min, freq_max, transition_low_hz, transition_high_hz, stopband_db):
    taps = design_fir_bandpass(freq_min, freq_max, FS, transition_low_hz, transition_high_hz, stopband_db)
    assert taps.size % 2 == 1
    np.testing.assert_allclose(taps, taps[::-1], atol=1e-15)
    np.testing.assert_allclose(response_db(taps, [freq_min, freq_max]), -6.02, atol=0.1)
    stop_low = np.linspace(0.0, freq_min - transition_low_hz / 2, 2000)
    stop_high = np.linspace(freq_max + transition_high_hz / 2, FS / 2, 2000)
    assert response_db(taps, np.r_[stop_low, stop_high]).max() <= -stopband_db
    passband = np.linspace(freq_min + transition_low_hz / 2, freq_max - transition_high_hz / 2, 2000)
    delta = 10 ** (-stopband_db / 20)
    gain = 10 ** (response_db(taps, passband) / 20)
    assert np.abs(gain - 1).max() <= 2 * delta
    # Each edge keeps its own width: a quarter of the way into the wider transition, one window sized for the
    # narrower edge would already be in its stopband.
    width = max(transition_low_hz, transition_high_hz)
    inside = freq_min - width / 4 if transition_low_hz >= transition_high_hz else freq_max + width / 4
    assert response_db(taps, [inside])[0] > -30


@pytest.mark.parametrize("freq_min, transition_low_hz, stopband_db", [(300.0, 175.0, 45.0), (300.0, 400.0, 60.0)])
def test_design_fir_highpass_meets_spec(freq_min, transition_low_hz, stopband_db):
    taps = design_fir_highpass(freq_min, FS, transition_low_hz, stopband_db)
    assert taps.size % 2 == 1
    np.testing.assert_allclose(taps, taps[::-1], atol=1e-15)
    np.testing.assert_allclose(response_db(taps, [freq_min]), -6.02, atol=0.1)
    assert response_db(taps, np.linspace(0.0, freq_min - transition_low_hz / 2, 2000)).max() <= -stopband_db
    passband = np.linspace(freq_min + transition_low_hz / 2, FS / 2, 4000)
    gain = 10 ** (response_db(taps, passband) / 20)
    assert np.abs(gain - 1).max() <= 2 * 10 ** (-stopband_db / 20)


def test_design_fir_highpass_invalid_arguments():
    with pytest.raises(ValueError, match="transition band"):
        design_fir_highpass(80.0, FS)
    with pytest.raises(ValueError, match="positive"):
        design_fir_highpass(300.0, FS, stopband_db=0.0)


def test_center_bandpass_attenuates_out_of_band():
    t = np.arange(60_000) / FS
    tones = {50.0: 1.0, 1000.0: 1.0, 12_000.0: 1.0}
    traces = sum(np.sin(2 * np.pi * f * t) for f in tones)[:, np.newaxis].astype(np.float32)
    out = center_filter(NumpyRecording(traces, FS), design_fir_bandpass(300.0, 6000.0, FS)).get_traces()[
        10_000:-10_000, 0
    ]
    t = t[10_000:-10_000]
    np.testing.assert_allclose(out, np.sin(2 * np.pi * 1000.0 * t), atol=4 * 10 ** (-45 / 20))


def test_design_fir_bandpass_invalid_arguments():
    with pytest.raises(ValueError, match="transition bands"):
        design_fir_bandpass(80.0, 6000.0, FS)
    with pytest.raises(ValueError, match="transition bands"):
        design_fir_bandpass(300.0, 14_500.0, FS)
    with pytest.raises(ValueError, match="transition bands"):
        design_fir_bandpass(6000.0, 300.0, FS)
    with pytest.raises(ValueError, match="positive"):
        design_fir_bandpass(300.0, 6000.0, FS, stopband_db=0.0)
