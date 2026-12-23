import csv

import pytest
import numpy as np

from spikeinterface.core import NumpyRecording, generate_recording
from spikeinterface.preprocessing import common_reference, highpass_filter
from spikeinterface.qualitycontrol import raw_data_quality_metrics, write_rms_summary_csvs
from spikeinterface.qualitycontrol.raw_data_quality_metrics import _generate_skipped_chunk_slices

GAIN = 2.0
OFFSET = 10.0
CHANNEL_AMPLITUDES = np.array([1, 3])
RMS_QUANTILE_FRACTION = np.array([1.2, 2.8])  # 10-90th percentiles of [1, 3]
ROLLING_RMS_WINDOW_TIMES = [0.49975, 1.49975, 2.49975]  # centers of 1 s windows at 2000 Hz


class TestRawDataQualityMetrics:
    """
    Test the raw data quality metrics. The strategy is to build recordings
    from whole-cycle sines of known amplitude and frequency, so the expected
    RMS (amplitude / sqrt(2)) and the peak frequency of the PSD are known.
    """

    def make_recording(self, traces, sampling_frequency=2000, t_starts=None):
        """
        Make a two-channel recording with non-unit gain and offset,
        so tests check that metrics are computed in microvolts.
        `t_starts` optionally sets the start time of each segment.
        """
        recording = NumpyRecording(traces, sampling_frequency, t_starts=t_starts, channel_ids=["a", "b"])
        recording.set_channel_gains(GAIN)
        recording.set_channel_offsets(OFFSET)
        return recording

    def make_sine(self, frequency, num_samples=2000, sampling_frequency=2000):
        """
        A sine of unit amplitude as a (num_samples, 1) column.
        """
        times = np.arange(num_samples) / sampling_frequency
        return np.sin(2 * np.pi * frequency * times)[:, None]

    def test_quality_metrics_are_computed_correctly(self):
        """
        Test RMS, RMS quantiles and rolling RMS against analytical values
        for every recording type and segment. Each segment is three seconds of
        sine waves with a different amplitude every second, so each one-second
        chunk (and rolling window) has a different, known RMS.

        This checks the rolling RMS per window, that the summary RMS is the
        median over chunks (the scales 1, 4, 2 have median 2 but mean ~2.33)
        and that the PSD peaks at the frequency of the sine on each channel.
        """
        frequencies = [100, 200]
        sines = np.hstack([self.make_sine(frequency) for frequency in frequencies]) * CHANNEL_AMPLITUDES

        recording_scales = {"raw_ap": 1, "preprocessed_ap": 2, "raw_lfp": 3}
        segment_scales = [1, 2]
        chunk_scales = [1, 4, 2]
        dc_shift = 20

        recordings = {}
        for recording_name, recording_scale in recording_scales.items():
            segment_traces = []
            for segment_scale in segment_scales:
                # One second of sines per chunk, each with a different amplitude.
                chunk_traces = []
                for chunk_scale in chunk_scales:
                    chunk_traces.append(sines * recording_scale * segment_scale * chunk_scale + dc_shift)

                segment_traces.append(np.concatenate(chunk_traces))

            recordings[recording_name] = self.make_recording(segment_traces)

        results = raw_data_quality_metrics(
            **recordings,
            chunk_size_s=1.0,
            num_chunks=len(chunk_scales),
            rolling_rms_window_size_s=1.0,
            compute_rolling_rms_for="all",
        )

        median_chunk_scale = np.median(chunk_scales)

        for recording_name, recording_scale in recording_scales.items():
            chunked_metrics = results["chunked_results"][recording_name]
            rolling_rms = results["rolling_rms"][recording_name]

            assert np.array_equal(chunked_metrics["channel_ids"], ["a", "b"])

            for segment_index, segment_scale in enumerate(segment_scales):
                # Amplitude and RMS per channel for a chunk with scale 1
                amplitude_uv = CHANNEL_AMPLITUDES * recording_scale * segment_scale * GAIN
                unit_chunk_rms = amplitude_uv / np.sqrt(2)

                # Traces are scaled to uV in float32, so results are not exact
                # to float64 precision. An absolute tolerance (in uV) is used.

                # The rolling RMS has one row per window, following the chunk scales
                expected_rolling_rms = np.outer(chunk_scales, unit_chunk_rms)
                assert np.allclose(rolling_rms["rms"][segment_index], expected_rolling_rms, rtol=0, atol=1e-5)
                assert np.allclose(rolling_rms["times"][segment_index], ROLLING_RMS_WINDOW_TIMES)

                # The summary RMS is the median over chunks
                assert np.allclose(
                    chunked_metrics["rms_median"][segment_index],
                    unit_chunk_rms * median_chunk_scale,
                    rtol=0,
                    atol=1e-5,
                )
                assert np.allclose(
                    chunked_metrics["rms_quantile"][segment_index],
                    RMS_QUANTILE_FRACTION * recording_scale * segment_scale * GAIN * median_chunk_scale / np.sqrt(2),
                    rtol=0,
                    atol=1e-5,
                )

                # The PSD of each channel peaks at the frequency of its sine
                freqs = chunked_metrics["freqs"][segment_index]
                peak_frequencies = freqs[np.argmax(chunked_metrics["psd"][segment_index], axis=0)]
                assert np.array_equal(peak_frequencies, frequencies)

    @pytest.mark.parametrize("t_starts", [None, [100.0, 200.0]])
    @pytest.mark.parametrize(
        "first_chunk_time_s, chunk_size_s, num_chunks, expected_slices",
        [
            (0, 1, 2, [(0, 0, 1000), (0, 2000, 3000), (1, 0, 1000), (1, 1500, 2500)]),
            (
                0.5,
                0.5,
                3,
                [(0, 500, 1000), (0, 1500, 2000), (0, 2500, 3000), (1, 500, 1000), (1, 1250, 1750), (1, 2000, 2500)],
            ),
            (0.25, 0.25, 1, [(0, 250, 500), (1, 250, 500)]),
        ],
    )
    def test_generate_skipped_chunk_slices(
        self, first_chunk_time_s, chunk_size_s, num_chunks, expected_slices, t_starts
    ):
        """
        Test chunks start at `first_chunk_time_s`, the last chunk ends on the
        final sample and the rest are spaced uniformly, for segments of different lengths.

        The `expected_slices` take the form (segment_idx, start_sample, stop_sample).
        The cases are two chunks from the segment start, three chunks from a later
        start time (so the middle chunk position depends on the segment length) and a
        single chunk, which starts at `first_chunk_time_s`. The slices are relative
        to the segment start, so are the same when the segments have a start time.
        """
        recording = self.make_recording(
            [np.zeros((3000, 2)), np.zeros((2500, 2))], sampling_frequency=1000, t_starts=t_starts
        )

        chunk_slices = _generate_skipped_chunk_slices(recording, chunk_size_s, num_chunks, first_chunk_time_s)

        assert chunk_slices == expected_slices

    @pytest.mark.parametrize("t_starts", [None, [100.0, 200.0]])
    @pytest.mark.parametrize(
        "window_size_s, expected_times",
        [
            (1.0, [[0.4995, 1.4995, 2.4995], [0.4995, 1.4995, 2.2495]]),
            (2.0, [[0.9995, 2.4995], [0.9995, 2.2495]]),
        ],
    )
    def test_rolling_rms_different_windows(self, window_size_s, expected_times, t_starts):
        """
        Test the rolling RMS uses consecutive windows of `rolling_rms_window_size_s`,
        that a shorter final window is kept and times are the window centers.

        The recording is made of half-second blocks of sine, each with a different
        amplitude. The expected RMS of a window is computed from the blocks it should
        contain, so this checks the data are split into the correct windows.

        The `expected_times` are relative to the segment start. When the segments
        have a start time, the times should be shifted by it.
        """
        block_size_s = 0.5
        block_scales_per_segment = [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5]]  # 3 s and 2.5 s segments
        block_sine = self.make_sine(100, num_samples=500, sampling_frequency=1000) * CHANNEL_AMPLITUDES

        segment_traces = []
        for block_scales in block_scales_per_segment:
            segment_traces.append(np.concatenate([block_sine * block_scale for block_scale in block_scales]))

        recording = self.make_recording(segment_traces, sampling_frequency=1000, t_starts=t_starts)

        results = raw_data_quality_metrics(
            recording,
            chunk_size_s=0.5,
            num_chunks=2,
            rolling_rms_window_size_s=window_size_s,
            compute_rolling_rms_for=("raw_ap",),
        )
        rolling_rms = results["rolling_rms"]["raw_ap"]

        unit_block_rms = CHANNEL_AMPLITUDES * GAIN / np.sqrt(2)
        blocks_per_window = round(window_size_s / block_size_s)

        for segment_index, block_scales in enumerate(block_scales_per_segment):
            # The RMS of a window is the root of the mean squared RMS of its blocks
            expected_rms = []
            for first_block in range(0, len(block_scales), blocks_per_window):
                window_block_scales = block_scales[first_block : first_block + blocks_per_window]
                expected_rms.append(unit_block_rms * np.sqrt(np.mean(np.square(window_block_scales))))

            assert np.allclose(rolling_rms["rms"][segment_index], np.stack(expected_rms), rtol=0, atol=1e-5)

            segment_t_start = 0 if t_starts is None else t_starts[segment_index]
            assert np.allclose(
                rolling_rms["times"][segment_index], np.array(expected_times[segment_index]) + segment_t_start
            )

    @pytest.mark.parametrize(
        "compute_rolling_rms_for, with_lfp, expected_rolling_rms_names",
        [
            (None, True, {"raw_ap", "preprocessed_ap"}),
            ((), True, set()),
            (("raw_lfp",), True, {"raw_lfp"}),
            ("all", False, {"raw_ap", "preprocessed_ap"}),
            ("all", True, {"raw_ap", "preprocessed_ap", "raw_lfp"}),
        ],
    )
    def test_rolling_rms_selection(self, compute_rolling_rms_for, with_lfp, expected_rolling_rms_names):
        """
        Test the rolling RMS is only computed for the requested recordings (`None`
        uses the default), while the chunked metrics are always computed for all.
        """
        recording = self.make_recording(np.zeros((2000, 2)))
        metrics_kwargs = dict(chunk_size_s=1.0, num_chunks=1, rolling_rms_window_size_s=1.0)
        if with_lfp:
            metrics_kwargs["raw_lfp"] = recording
        if compute_rolling_rms_for is not None:
            metrics_kwargs["compute_rolling_rms_for"] = compute_rolling_rms_for

        results, recordings = raw_data_quality_metrics(recording, return_recordings_dict=True, **metrics_kwargs)

        # All metrics are always computed when available
        expected_chunked_names = {"raw_ap", "preprocessed_ap"}
        if with_lfp:
            expected_chunked_names.add("raw_lfp")

        # Rolling RMS is
        assert set(results["rolling_rms"]) == expected_rolling_rms_names
        assert set(results["chunked_results"]) == expected_chunked_names
        assert set(recordings) == expected_chunked_names
        assert recordings["raw_ap"] is recording
        if with_lfp:
            assert recordings["raw_lfp"] is recording
        for chunked_metrics in results["chunked_results"].values():
            assert set(chunked_metrics) == {"rms_median", "rms_quantile", "psd", "freqs", "channel_ids"}

    def test_default_preprocessing(self):
        """
        Test that when `preprocessed_ap` is not given, the metrics match
        those of a 300 Hz highpass filter followed by common median reference.
        """
        recording = generate_recording(num_channels=4, durations=[2.0], seed=0)
        metrics_kwargs = dict(chunk_size_s=0.5, num_chunks=2, compute_rolling_rms_for=())

        results, recordings = raw_data_quality_metrics(recording, return_recordings_dict=True, **metrics_kwargs)

        expected_preprocessed = common_reference(highpass_filter(recording, freq_min=300), operator="median")
        expected_results, supplied = raw_data_quality_metrics(
            recording, preprocessed_ap=expected_preprocessed, return_recordings_dict=True, **metrics_kwargs
        )
        assert supplied["preprocessed_ap"] is expected_preprocessed
        np.testing.assert_allclose(
            recordings["preprocessed_ap"].get_traces(end_frame=100), expected_preprocessed.get_traces(end_frame=100)
        )

        chunked_metrics = results["chunked_results"]["preprocessed_ap"]
        expected_chunked_metrics = expected_results["chunked_results"]["preprocessed_ap"]
        for metric_name in ["rms_median", "rms_quantile", "psd"]:
            assert np.allclose(chunked_metrics[metric_name][0], expected_chunked_metrics[metric_name][0])
        assert not np.allclose(chunked_metrics["rms_median"][0], results["chunked_results"]["raw_ap"]["rms_median"][0])

    def test_multiprocessing_gives_same_results(self):
        """
        Test the results are the same when computed with one job or in parallel.
        """
        recording = generate_recording(num_channels=4, durations=[3.0, 2.0], seed=0)
        kwargs = dict(chunk_size_s=0.5, num_chunks=3, rolling_rms_window_size_s=0.5)

        results = raw_data_quality_metrics(recording, n_jobs=1, **kwargs)
        results_parallel = raw_data_quality_metrics(recording, n_jobs=2, **kwargs)

        for recording_name in ["raw_ap", "preprocessed_ap"]:
            chunked_metrics = results["chunked_results"][recording_name]
            chunked_metrics_parallel = results_parallel["chunked_results"][recording_name]

            for metric_name in ["rms_median", "rms_quantile", "psd", "freqs"]:
                for segment_index in range(recording.get_num_segments()):
                    assert np.array_equal(
                        chunked_metrics[metric_name][segment_index],
                        chunked_metrics_parallel[metric_name][segment_index],
                    )

        rolling_rms = results["rolling_rms"]["preprocessed_ap"]
        rolling_rms_parallel = results_parallel["rolling_rms"]["preprocessed_ap"]

        for segment_index in range(recording.get_num_segments()):
            assert np.array_equal(rolling_rms["rms"][segment_index], rolling_rms_parallel["rms"][segment_index])
            assert np.array_equal(rolling_rms["times"][segment_index], rolling_rms_parallel["times"][segment_index])

    def test_input_validation(self):
        """
        Test errors are raised for `raw_lfp` rolling RMS without an LFP recording,
        chunking arguments in `job_kwargs` and segments too short for the requested chunks.
        """
        recording = self.make_recording(np.zeros((2000, 2)))

        with pytest.raises(ValueError, match="requires raw_lfp"):
            raw_data_quality_metrics(recording, num_chunks=1, compute_rolling_rms_for=("raw_lfp",))

        with pytest.raises(ValueError, match="sets the chunk size internally"):
            raw_data_quality_metrics(recording, num_chunks=1, chunk_duration=1.0)

        with pytest.raises(ValueError, match="shorter than chunk_size_s"):
            _generate_skipped_chunk_slices(recording, chunk_size_s=2.0, num_chunks=1)

        with pytest.raises(ValueError, match="not long enough"):
            _generate_skipped_chunk_slices(recording, chunk_size_s=0.5, num_chunks=3, first_chunk_time_s=0.5)

    def test_write_rms_summary_csvs(self, tmp_path):
        """
        Check segment filenames and verify that only the first channel row
        contains the segment's all-channel quantiles.
        """
        # Alternating signs give an RMS equal to the amplitude after scaling.
        signs = np.tile([1.0, -1.0], 1000)[:, None]
        first = signs * [1.0, 2.0] / GAIN
        second = signs * [3.0, 4.0] / GAIN
        results, _ = raw_data_quality_metrics(
            self.make_recording(first),
            raw_lfp=self.make_recording([first, second]),
            num_chunks=1,
            rolling_rms_window_size_s=1.0,
            return_recordings_dict=True,
        )
        folder = tmp_path / "csvs"
        write_rms_summary_csvs(folder, results)
        assert {path.name for path in folder.glob("*.csv")} == {
            "raw_ap.csv",
            "preprocessed_ap.csv",
            "raw_lfp_seg_0.csv",
            "raw_lfp_seg_1.csv",
        }

        header = ["channel_id", "rms_median", "rms_median_all_channels_q10", "rms_median_all_channels_q90"]
        for filename in ("raw_ap.csv", "raw_lfp_seg_0.csv"):
            with (folder / filename).open(newline="") as file:
                assert list(csv.reader(file)) == [header, ["a", "1.0", "1.1", "1.9"], ["b", "2.0", "", ""]]

        with (folder / "raw_lfp_seg_1.csv").open(newline="") as file:
            assert list(csv.reader(file)) == [header, ["a", "3.0", "3.1", "3.9"], ["b", "4.0", "", ""]]
