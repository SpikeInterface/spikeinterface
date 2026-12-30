import numpy as np
import pytest

from spikeinterface.core import NumpyRecording
from spikeinterface.preprocessing import bandpass_filter, decimate
from spikeinterface.exporters import export_to_ibl_gui


required_output_files = [
    "spikes.times.npy",
    "spikes.clusters.npy",
    "spikes.depths.npy",
    "spikes.amps.npy",
    "clusters.waveforms.npy",
    "clusters.peakToTrough.npy",
    "clusters.channels.npy",
    "clusters.metrics.csv",
    "channels.localCoordinates.npy",
    "channels.rawInd.npy",
]
ap_output_files = ["_iblqc_ephysTimeRmsAP.rms.npy", "_iblqc_ephysTimeRmsAP.timestamps.npy"]
lfp_output_files = [
    "_iblqc_ephysTimeRmsLF.rms.npy",
    "_iblqc_ephysTimeRmsLF.timestamps.npy",
    "_iblqc_ephysSpectralDensityLF.power.npy",
    "_iblqc_ephysSpectralDensityLF.freqs.npy",
]

good_units_query = "amplitude_median < -30"


def test_export_ap_to_ibl(sorting_analyzer_sparse_for_export, create_cache_folder):
    cache_folder = create_cache_folder
    output_folder = cache_folder / "ibl_ap_output"

    sorting_analyzer = sorting_analyzer_sparse_for_export
    # AP, but no LFP
    export_to_ibl_gui(
        sorting_analyzer,
        output_folder,
        # good_units_query=good_units_query,
        verbose=True,
        n_jobs=-1,
    )
    for f in required_output_files:
        assert (output_folder / f).exists(), f"Missing file: {f}"
    for f in ap_output_files:
        assert (output_folder / f).exists(), f"Missing file: {f}"
    for f in lfp_output_files:
        assert not (output_folder / f).exists(), f"Unexpected file: {f}"


def test_export_recordingless_to_ibl(sorting_analyzer_sparse_for_export, create_cache_folder):
    cache_folder = create_cache_folder
    output_folder = cache_folder / "ibl_recordingless_output"

    sorting_analyzer = sorting_analyzer_sparse_for_export
    recording = sorting_analyzer.recording
    sorting_analyzer._recording = None

    try:
        # AP, but no LFP
        export_to_ibl_gui(
            sorting_analyzer_sparse_for_export, output_folder, good_units_query=good_units_query, n_jobs=-1
        )
        for f in required_output_files:
            assert (output_folder / f).exists(), f"Missing file: {f}"
        for f in ap_output_files:
            assert not (output_folder / f).exists(), f"Missing file: {f}"
        for f in lfp_output_files:
            assert not (output_folder / f).exists(), f"Unexpected file: {f}"
    finally:
        # restore the shared module-scoped fixture so later tests still have the recording
        sorting_analyzer._recording = recording


def test_export_lfp_to_ibl(sorting_analyzer_sparse_for_export, create_cache_folder):
    cache_folder = create_cache_folder
    output_folder = cache_folder / "ibl_lfp_output"

    sorting_analyzer = sorting_analyzer_sparse_for_export
    recording = sorting_analyzer.recording
    recording_lfp = bandpass_filter(recording, freq_min=0.5, freq_max=300, ignore_low_freq_error=True)
    recording_lfp = decimate(recording_lfp, 10)
    # LFP, but no AP
    export_to_ibl_gui(
        sorting_analyzer, output_folder, lfp_recording=recording_lfp, good_units_query=good_units_query, n_jobs=-1
    )
    for f in required_output_files:
        assert (output_folder / f).exists(), f"Missing file: {f}"
    for f in ap_output_files:
        assert (output_folder / f).exists(), f"Unexpected file: {f}"
    for f in lfp_output_files:
        assert (output_folder / f).exists(), f"Missing file: {f}"


def test_lfp_psd_does_not_mix_chunks(sorting_analyzer_sparse_for_export, create_cache_folder):
    output_folder = create_cache_folder / "ibl_lfp_psd_output"

    # a pure sine has no power far from its frequency, unless windows span the jump between two chunks
    sampling_frequency = 2500.0
    sine_frequency = 50.0
    times = np.arange(int(60 * sampling_frequency)) / sampling_frequency
    traces = 100 * np.sin(2 * np.pi * sine_frequency * times)[:, np.newaxis]
    recording_lfp = NumpyRecording([traces.astype("float32")], sampling_frequency)
    recording_lfp.set_channel_gains(1.0)
    recording_lfp.set_channel_offsets(0.0)

    welch_win_length_samples = 2**14
    export_to_ibl_gui(
        sorting_analyzer_sparse_for_export,
        output_folder,
        lfp_recording=recording_lfp,
        good_units_query=good_units_query,
        welch_win_length_samples=welch_win_length_samples,
        n_jobs=1,
    )
    psd = np.load(output_folder / "_iblqc_ephysSpectralDensityLF.power.npy")
    freqs = np.load(output_folder / "_iblqc_ephysSpectralDensityLF.freqs.npy")

    assert psd.shape == (welch_win_length_samples // 2 + 1, 1)
    assert freqs.shape == (welch_win_length_samples // 2 + 1,)
    assert abs(freqs[np.argmax(psd[:, 0])] - sine_frequency) < 0.5
    # the total power is the variance of the sine
    np.testing.assert_allclose(np.sum(psd[:, 0]) * (freqs[1] - freqs[0]), 100**2 / 2, rtol=0.01)
    far_from_sine = np.abs(freqs - sine_frequency) > 20
    assert np.max(psd[far_from_sine, 0]) < 1e-6 * np.max(psd[:, 0])


def test_missing_info(sorting_analyzer_sparse_for_export, create_cache_folder):
    cache_folder = create_cache_folder
    output_folder = cache_folder / "ibl_missing_info_output"

    sorting_analyzer = sorting_analyzer_sparse_for_export

    # missing metrics
    good_units_query = "rp_violations < 0.2"

    with pytest.raises(ValueError, match="Missing required quality metrics"):
        export_to_ibl_gui(sorting_analyzer, output_folder, good_units_query=good_units_query, n_jobs=-1)

    sorting_analyzer.delete_extension("spike_amplitudes")

    with pytest.raises(ValueError, match="Missing required extension"):
        export_to_ibl_gui(sorting_analyzer, output_folder, n_jobs=-1)
