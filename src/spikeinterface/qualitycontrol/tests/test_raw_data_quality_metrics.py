import csv
from unittest.mock import patch

import pytest
import numpy as np

from spikeinterface.core import NumpyRecording, generate_recording
from spikeinterface.preprocessing import common_reference, highpass_filter
from spikeinterface.qualitycontrol import (
    plot_raw_data_quality_metrics,
    raw_data_quality_metrics,
    write_rms_summary_csvs,
)
from spikeinterface.qualitycontrol.raw_data_quality_metrics import (
    _compute_rms_psd_chunk,
    _compute_rolling_rms_chunk,
    _generate_skipped_chunk_slices,
)

GAIN = 2.0
OFFSET = 10.0
CHANNEL_AMPLITUDES = np.array([1, 3])
RMS_QUANTILE_FRACTION = np.array([1.2, 2.8])  # 10-90th percentiles of [1, 3]
ROLLING_RMS_WINDOW_TIMES = [0.49975, 1.49975, 2.49975]  # centers of 1 s windows at 2000 Hz
RECORDING_NAMES = ("raw_ap", "preprocessed_ap", "raw_lfp")

# The "known" recordings whose metrics can be derived analytically, see `make_known_recordings`.
KNOWN_FREQUENCIES = [100, 200]  # Hz, one per channel
KNOWN_RECORDING_SCALES = {"raw_ap": 1, "preprocessed_ap": 2, "raw_lfp": 3}
KNOWN_SEGMENT_SCALES = [1, 2]
KNOWN_CHUNK_SCALES = [1, 4, 2]  # one per second. The median is 2 but the mean is ~2.33
KNOWN_DC_SHIFT = 20


class TestRawDataQualityMetrics:
    """
    Test the raw data quality metrics. The strategy is to build recordings
    from whole-cycle sines of known amplitude and frequency, so the expected
    RMS (amplitude / sqrt(2)) and the Hann-windowed PSD are known.
    """

    def make_recording(self, traces, sampling_frequency=2000, t_starts=None, channel_ids=("a", "b")):
        """
        Make a two-channel recording with non-unit gain and offset,
        so tests check that metrics are computed in microvolts.
        `t_starts` optionally sets the start time of each segment.
        """
        recording = NumpyRecording(traces, sampling_frequency, t_starts=t_starts, channel_ids=list(channel_ids))
        recording.set_channel_gains(GAIN)
        recording.set_channel_offsets(OFFSET)
        return recording

    def make_sine(self, frequency, num_samples=2000, sampling_frequency=2000):
        """
        A sine of unit amplitude as a (num_samples, 1) column.
        """
        times = np.arange(num_samples) / sampling_frequency
        return np.sin(2 * np.pi * frequency * times)[:, None]

    def make_constant_rms_recording(self, rms_uv):
        """
        Make one second of alternating +/- `rms_uv` (after scaling to uV),
        so the RMS of both channels is exactly `rms_uv` over any even number of samples.
        """
        signs = np.tile([1.0, -1.0], 1000)[:, None]
        return self.make_recording(signs * [rms_uv, rms_uv] / GAIN)

    def make_known_recordings(self, recording_names):
        """
        Make a two-segment recording per name, whose metrics are known analytically.

        Each segment is three seconds of bin-centered sines (one frequency per
        channel) with a different amplitude every second, so each one-second chunk
        and rolling window has a different, known RMS. The amplitudes are also
        scaled per recording and per segment and the channel IDs are different
        per recording, so results cannot be mixed up between them. A DC shift is
        added to check the mean is removed.
        """
        sines = np.hstack([self.make_sine(frequency) for frequency in KNOWN_FREQUENCIES]) * CHANNEL_AMPLITUDES

        recordings = {}
        for recording_name in recording_names:
            recording_scale = KNOWN_RECORDING_SCALES[recording_name]
            segment_traces = []
            for segment_scale in KNOWN_SEGMENT_SCALES:
                chunk_traces = [
                    sines * recording_scale * segment_scale * chunk_scale + KNOWN_DC_SHIFT
                    for chunk_scale in KNOWN_CHUNK_SCALES
                ]
                segment_traces.append(np.concatenate(chunk_traces))

            channel_ids = [f"{recording_name}_0", f"{recording_name}_1"]
            recordings[recording_name] = self.make_recording(segment_traces, channel_ids=channel_ids)

        return recordings

    def compute_known_metrics(self, recording_names, **kwargs):
        """
        Compute the metrics for the known recordings, sampling every one-second
        chunk and using one-second rolling windows.
        """
        recordings = self.make_known_recordings(recording_names)

        return raw_data_quality_metrics(
            **recordings,
            chunk_size_s=1.0,
            num_chunks=len(KNOWN_CHUNK_SCALES),
            rolling_rms_window_size_s=1.0,
            **kwargs,
        )

    def check_known_metrics(self, results, recording_name):
        """
        Check the median RMS, RMS quantiles, PSD and rolling RMS of a
        known recording against their analytical values, for every segment.
        """
        recording_scale = KNOWN_RECORDING_SCALES[recording_name]
        chunked_metrics = results["chunked_results"][recording_name]
        rolling_rms = results["rolling_rms"][recording_name]

        assert set(chunked_metrics) == {"rms_median", "rms_quantile", "psd", "freqs", "channel_ids"}
        assert list(chunked_metrics["channel_ids"]) == [f"{recording_name}_0", f"{recording_name}_1"]

        # One entry per segment, so no segment is left unchecked below
        for metric_name in ("rms_median", "rms_quantile", "psd", "freqs"):
            assert len(chunked_metrics[metric_name]) == len(KNOWN_SEGMENT_SCALES)
        for metric_name in ("rms", "times"):
            assert len(rolling_rms[metric_name]) == len(KNOWN_SEGMENT_SCALES)

        for segment_index, segment_scale in enumerate(KNOWN_SEGMENT_SCALES):
            # RMS (in uV) of a unit-amplitude sine in this segment, then
            # the RMS of each channel for a chunk with scale 1
            unit_rms = recording_scale * segment_scale * GAIN / np.sqrt(2)
            unit_chunk_rms = CHANNEL_AMPLITUDES * unit_rms

            # Traces are scaled to uV in float32, so results are not exact
            # to float64 precision. An absolute tolerance (in uV) is used.
            tolerance = dict(rtol=0, atol=1e-5)

            # The rolling RMS has one row per window, following the chunk scales
            expected_rolling_rms = np.outer(KNOWN_CHUNK_SCALES, unit_chunk_rms)
            np.testing.assert_allclose(rolling_rms["rms"][segment_index], expected_rolling_rms, **tolerance)
            np.testing.assert_allclose(rolling_rms["times"][segment_index], ROLLING_RMS_WINDOW_TIMES)

            # The summary RMS is the median (not the mean) over chunks,
            # and the quantiles are taken over this across channels
            median_chunk_scale = np.median(KNOWN_CHUNK_SCALES)
            np.testing.assert_allclose(
                chunked_metrics["rms_median"][segment_index], unit_chunk_rms * median_chunk_scale, **tolerance
            )
            np.testing.assert_allclose(
                chunked_metrics["rms_quantile"][segment_index],
                RMS_QUANTILE_FRACTION * unit_rms * median_chunk_scale,
                **tolerance,
            )

            # The PSD is the mean over chunks. With 1 Hz bins, a Hann window distributes
            # a bin-centered sine's power across three bins in the ratio 1:4:1.
            expected_freqs = np.arange(1001)
            expected_psd = np.zeros((len(expected_freqs), len(KNOWN_FREQUENCIES)))
            mean_power = np.mean(expected_rolling_rms**2, axis=0)
            for channel, frequency in enumerate(KNOWN_FREQUENCIES):
                expected_psd[frequency - 1 : frequency + 2, channel] = mean_power[channel] * np.array([1, 4, 1]) / 6

            np.testing.assert_array_equal(chunked_metrics["freqs"][segment_index], expected_freqs)
            np.testing.assert_allclose(chunked_metrics["psd"][segment_index], expected_psd, rtol=1e-5, atol=1e-9)

    def test_ap_metrics(self):
        """
        Test the median RMS, RMS quantiles, PSD and rolling RMS of the raw and
        preprocessed AP recordings against analytical values, for all segments.
        By default the rolling RMS is computed for both, and there are no LFP results.
        """
        recording_names = ["raw_ap", "preprocessed_ap"]
        results = self.compute_known_metrics(recording_names)

        assert list(results["chunked_results"]) == recording_names
        assert list(results["rolling_rms"]) == recording_names
        for recording_name in recording_names:
            self.check_known_metrics(results, recording_name)

    def test_lfp_metrics(self):
        """
        Test the same metrics for the LFP recording when it is passed,
        and that the AP results are not changed by it.
        """
        results = self.compute_known_metrics(RECORDING_NAMES, compute_rolling_rms_for="all")

        assert list(results["chunked_results"]) == list(RECORDING_NAMES)
        assert list(results["rolling_rms"]) == list(RECORDING_NAMES)
        for recording_name in RECORDING_NAMES:
            self.check_known_metrics(results, recording_name)

    def test_plot_recording_order(self):
        """Each column uses its own recording's channel IDs and depth order."""
        recordings = self.make_known_recordings(RECORDING_NAMES)
        raw_ap, preprocessed_ap, raw_lfp = (recordings[name] for name in RECORDING_NAMES)
        raw_ap.set_dummy_probe_from_locations([[0, 0], [0, 20]])
        preprocessed_ap.set_dummy_probe_from_locations([[0, 20], [0, 0]])
        raw_lfp.set_dummy_probe_from_locations([[0, 0], [0, 20]])
        results = raw_data_quality_metrics(raw_ap, preprocessed_ap, raw_lfp, num_chunks=3)

        with pytest.raises(ValueError, match="raw_lfp"):
            plot_raw_data_quality_metrics(results, raw_ap, preprocessed_ap, immediate_plot=False)

        widget = plot_raw_data_quality_metrics(results, raw_ap, preprocessed_ap, raw_lfp, immediate_plot=False)
        for name, recording in recordings.items():
            order = [1, 0] if name == "preprocessed_ap" else [0, 1]
            column = widget.data_plot["recording_data"][name]
            np.testing.assert_array_equal(column["channel_ids"], recording.channel_ids[order])
            np.testing.assert_array_equal(column["psd"], results["chunked_results"][name]["psd"][0][:, order])

    @pytest.mark.parametrize("t_starts", [None, [100.0, 200.0]])
    @pytest.mark.parametrize(
        "first_chunk_time_s, chunk_size_s, num_chunks, expected_slices",
        [
            (0.0, 1.0, 2, [(0, 0, 1000), (0, 2000, 3000), (1, 0, 1000), (1, 1500, 2500)]),
            (
                0.5,
                0.5,
                3,
                [(0, 500, 1000), (0, 1500, 2000), (0, 2500, 3000), (1, 500, 1000), (1, 1250, 1750), (1, 2000, 2500)],
            ),
            (0.25, 0.25, 1, [(0, 250, 500), (1, 250, 500)]),
        ],
    )
    def test_sampled_chunks(self, first_chunk_time_s, chunk_size_s, num_chunks, expected_slices, t_starts):
        """
        Test chunks start at `first_chunk_time_s`, the last chunk ends on the
        final sample and the rest are spaced uniformly, for segments of different lengths.

        The `expected_slices` take the form (segment_idx, start_sample, stop_sample).
        The cases are two chunks from the segment start, three chunks from a later
        start time (so the middle chunk position depends on the segment length) and a
        single chunk, which starts at `first_chunk_time_s`. The slices are relative
        to the segment start, so are the same when the segments have a start time.
        """
        rng = np.random.default_rng(0)
        traces = [rng.normal(size=(length, 2)) for length in (3000, 2500)]
        recording = self.make_recording(traces, sampling_frequency=1000, t_starts=t_starts)
        with patch(
            "spikeinterface.qualitycontrol.raw_data_quality_metrics._compute_rms_psd_chunk",
            wraps=_compute_rms_psd_chunk,
        ) as worker:
            results = raw_data_quality_metrics(
                recording,
                preprocessed_ap=recording,
                first_chunk_time_s=first_chunk_time_s,
                chunk_size_s=chunk_size_s,
                num_chunks=num_chunks,
                compute_rolling_rms_for=(),
                n_jobs=1,
            )

        # Each AP recording is processed once, using the same segment-relative slices.
        assert [call.args[:3] for call in worker.call_args_list] == expected_slices * 2

        # The results are those of the expected chunks: the RMS is taken over their
        # samples and the frequency resolution of the PSD is set by their duration.
        expected_freqs = np.arange(0, 500 + 1e-9, 1 / chunk_size_s)
        for segment_index, segment in enumerate(traces):
            expected_rms = [
                segment[start:stop].std(axis=0) * GAIN
                for slice_segment_index, start, stop in expected_slices
                if slice_segment_index == segment_index
            ]
            expected_median = np.median(expected_rms, axis=0)
            for metrics in results["chunked_results"].values():
                np.testing.assert_allclose(metrics["rms_median"][segment_index], expected_median, atol=1e-6)
                np.testing.assert_allclose(metrics["freqs"][segment_index], expected_freqs)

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

        with patch(
            "spikeinterface.qualitycontrol.raw_data_quality_metrics._compute_rolling_rms_chunk",
            wraps=_compute_rolling_rms_chunk,
        ) as worker:
            results = raw_data_quality_metrics(
                recording,
                preprocessed_ap=recording,
                chunk_size_s=0.5,
                num_chunks=2,
                rolling_rms_window_size_s=window_size_s,
                compute_rolling_rms_for=("raw_ap",),
                n_jobs=1,
            )
        window_samples = int(window_size_s * 1000)
        expected_slices = [
            (i, start, min(start + window_samples, len(segment)))
            for i, segment in enumerate(segment_traces)
            for start in range(0, len(segment), window_samples)
        ]
        assert [call.args[:3] for call in worker.call_args_list] == expected_slices
        rolling_rms = results["rolling_rms"]["raw_ap"]

        unit_block_rms = CHANNEL_AMPLITUDES * GAIN / np.sqrt(2)
        blocks_per_window = round(window_size_s / block_size_s)

        for segment_index, block_scales in enumerate(block_scales_per_segment):
            # The RMS of a window is the root of the mean squared RMS of its blocks
            expected_rms = []
            for first_block in range(0, len(block_scales), blocks_per_window):
                window_block_scales = block_scales[first_block : first_block + blocks_per_window]
                expected_rms.append(unit_block_rms * np.sqrt(np.mean(np.square(window_block_scales))))

            np.testing.assert_allclose(rolling_rms["rms"][segment_index], np.stack(expected_rms), rtol=0, atol=1e-5)

            segment_t_start = 0 if t_starts is None else t_starts[segment_index]
            np.testing.assert_allclose(
                rolling_rms["times"][segment_index], np.array(expected_times[segment_index]) + segment_t_start
            )

    @pytest.mark.parametrize(
        "compute_rolling_rms_for, with_lfp, expected_rolling_rms_names",
        [
            (None, True, {"raw_ap", "preprocessed_ap"}),
            ((), True, set()),
            (("raw_ap",), True, {"raw_ap"}),
            (("preprocessed_ap",), True, {"preprocessed_ap"}),
            (("raw_lfp",), True, {"raw_lfp"}),
            (("raw_ap", "preprocessed_ap"), True, {"raw_ap", "preprocessed_ap"}),
            (("raw_ap", "raw_lfp"), True, {"raw_ap", "raw_lfp"}),
            (("preprocessed_ap", "raw_lfp"), True, {"preprocessed_ap", "raw_lfp"}),
            (("raw_ap", "preprocessed_ap", "raw_lfp"), True, {"raw_ap", "preprocessed_ap", "raw_lfp"}),
            ("all", False, {"raw_ap", "preprocessed_ap"}),
            ("all", True, {"raw_ap", "preprocessed_ap", "raw_lfp"}),
        ],
    )
    def test_rolling_rms_selection(self, compute_rolling_rms_for, with_lfp, expected_rolling_rms_names):
        """
        Test the rolling RMS is only computed for the requested recordings (`None`
        uses the default) even when all recordings are passed, while the chunked
        metrics are always computed for all.

        Each recording has a different RMS (1, 2 or 3 uV), to check each rolling
        RMS is computed from the recording it is named after.
        """
        recording_rms = {"raw_ap": 1.0, "preprocessed_ap": 2.0}
        if with_lfp:
            recording_rms["raw_lfp"] = 3.0
        recordings = {name: self.make_constant_rms_recording(rms) for name, rms in recording_rms.items()}

        metrics_kwargs = dict(chunk_size_s=1.0, num_chunks=1, rolling_rms_window_size_s=1.0)
        if compute_rolling_rms_for is not None:
            metrics_kwargs["compute_rolling_rms_for"] = compute_rolling_rms_for

        results = raw_data_quality_metrics(**recordings, **metrics_kwargs)

        assert set(results["rolling_rms"]) == expected_rolling_rms_names
        for recording_name, rolling_rms in results["rolling_rms"].items():
            # A single segment with a single window, for two channels
            np.testing.assert_allclose(rolling_rms["rms"], [[[recording_rms[recording_name]] * 2]], atol=1e-6)

        # The chunked metrics are always computed for all recordings
        assert set(results["chunked_results"]) == set(recordings)
        for recording_name, chunked_metrics in results["chunked_results"].items():
            np.testing.assert_allclose(chunked_metrics["rms_median"], [[recording_rms[recording_name]] * 2], atol=1e-6)

    @pytest.mark.parametrize("verbose", [False, True])
    def test_verbose(self, verbose, capsys):
        """
        Test each recording is reported, in the order computed, only when `verbose`.
        """
        recordings = {name: self.make_constant_rms_recording(1.0) for name in RECORDING_NAMES}

        raw_data_quality_metrics(
            **recordings, num_chunks=1, rolling_rms_window_size_s=1.0, verbose=verbose, progress_bar=False
        )

        prefix = "Running quality metrics for: "
        messages = [line for line in capsys.readouterr().out.splitlines() if line.startswith(prefix)]
        assert messages == ([prefix + name for name in RECORDING_NAMES] if verbose else [])

    def test_rms_summary_folder(self, tmp_path):
        """Check both exported AP summaries against the returned metrics."""
        recording = generate_recording(num_channels=4, durations=[2.0], seed=0)
        preprocessed = common_reference(highpass_filter(recording, freq_min=300), operator="median")
        folder = tmp_path / "summaries"
        results = raw_data_quality_metrics(
            recording,
            preprocessed,
            chunk_size_s=0.5,
            num_chunks=2,
            compute_rolling_rms_for=(),
            folder=folder,
        )
        for name in ("raw_ap", "preprocessed_ap"):
            with (folder / f"{name}.csv").open(newline="") as file:
                medians = [float(row["rms_median"]) for row in csv.DictReader(file)]
            np.testing.assert_allclose(medians, results["chunked_results"][name]["rms_median"][0])

    def test_multiprocessing_gives_same_results(self):
        """
        Test the results are the same when computed with one job or in parallel.
        """
        recording = generate_recording(num_channels=4, durations=[3.0, 2.0], seed=0)
        kwargs = dict(chunk_size_s=0.5, num_chunks=3, rolling_rms_window_size_s=0.5)

        preprocessed = highpass_filter(recording, freq_min=300)
        results = raw_data_quality_metrics(recording, preprocessed, n_jobs=1, **kwargs)
        results_parallel = raw_data_quality_metrics(recording, preprocessed, n_jobs=2, **kwargs)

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
            raw_data_quality_metrics(recording, recording, num_chunks=1, compute_rolling_rms_for=("raw_lfp",))

        with pytest.raises(ValueError, match="sets the chunk size internally"):
            raw_data_quality_metrics(recording, recording, num_chunks=1, chunk_duration=1.0)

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
        results = raw_data_quality_metrics(
            self.make_recording(first),
            preprocessed_ap=self.make_recording(second),
            raw_lfp=self.make_recording([first, second]),
            num_chunks=1,
            rolling_rms_window_size_s=1.0,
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
