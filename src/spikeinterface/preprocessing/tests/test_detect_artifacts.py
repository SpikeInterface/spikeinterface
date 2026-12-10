import warnings

import numpy as np

from spikeinterface.core import NumpyRecording
from spikeinterface.preprocessing import (
    detect_artifact_periods,
    detect_saturation_periods,
    detect_artifact_periods_by_envelope,
    detect_and_remove_artifacts,
)


def test_detect_artifact_by_envelope(debug_plots):
    # one segment only
    num_chans = 32
    sampling_frequency = 30000
    chunk_size = 30000  # This value is critical to ensure hard-coded start / stops below

    # Generate some data in uV
    sat_value = 1200
    noise_level = 10
    rng = np.random.default_rng(42)
    data = noise_level * rng.uniform(low=-0.5, high=0.5, size=(150000, num_chans)) * 10

    artifact_starts = rng.choice(np.arange(0, data.shape[0] - 1000), size=10, replace=False)
    artifact_stops = artifact_starts + 100
    for start, stop in zip(artifact_starts, artifact_stops):
        data[start:stop, :] = sat_value

    # one long artifact straddling a chunk boundary, to check that periods split across chunks
    # are recovered as a single period
    data[chunk_size - 500 : chunk_size + 500, :] = sat_value

    recording = NumpyRecording(data, sampling_frequency)

    artifacts, envelope = detect_artifact_periods_by_envelope(
        recording,
        apply_envelope_common_reference=False,
        return_envelope=True,
        random_slices_kwargs={"seed": 2308},
        job_kwargs={"chunk_size": chunk_size, "n_jobs": 1},
    )

    if debug_plots:
        import matplotlib.pyplot as plt

        plt.plot(envelope.get_traces(), color="r", lw=3)
        plt.title("data float")
        plt.show()

    # it finds some artifacts
    assert len(artifacts) > 0

    # chunking must not change the result: the same periods are found when the whole
    # recording is processed as a single chunk (edges can differ by a few samples because
    # the gaussian filter is applied chunk-wise)
    artifacts_single_chunk = detect_artifact_periods_by_envelope(
        recording,
        apply_envelope_common_reference=False,
        random_slices_kwargs={"seed": 2308},
        job_kwargs={"chunk_size": data.shape[0], "n_jobs": 1},
    )
    assert artifacts.size == artifacts_single_chunk.size
    for field in ("start_sample_index", "end_sample_index"):
        assert np.allclose(artifacts[field], artifacts_single_chunk[field], atol=100)

    # the artifact straddling the chunk boundary is detected as one single period
    straddling = artifacts[artifacts["start_sample_index"] < chunk_size]
    straddling = straddling[straddling["end_sample_index"] > chunk_size]
    assert straddling.size == 1


def test_detect_saturation_periods(debug_plots):
    """
    This tests the saturation detection method. First a mock recording is created with
    saturation events. Events may be single-sample or a multi-sample period. We create a multi-segment
    recording with the stop-sample of each event offset by one, so the segments are distinguishable.

    Saturation detection is performed on chunked data (we set to 30k sample chunks) and so injected
    events are hard-coded in order to cross a chunk boundary to test this case.

    The saturation detection function tests both a) saturation threshold exceeded
    and b) first derivative (velocity) threshold exceeded. Because the forward
    derivative is taken, the sample before the first saturated sample is also flagged.
    Also, because of the way the mask is computed in the function, the sample after the
    last saturated sample is flagged.
    """
    import scipy.signal

    num_chans = 32
    sampling_frequency = 30000
    chunk_size = 30000  # This value is critical to ensure hard-coded start / stops below
    job_kwargs = {"chunk_size": chunk_size}

    # Generate some data in uV
    sat_value = 1200
    diff_threshold_uV = 200  # 200 uV/sample
    noise_level = 10
    rng = np.random.default_rng()
    data = noise_level * rng.uniform(low=-0.5, high=0.5, size=(150000, num_chans)) * 10

    # Design the Butterworth filter
    sos = scipy.signal.butter(N=3, Wn=8000 / (sampling_frequency / 2), btype="low", output="sos")

    # Apply the filter to the data
    data_seg_1 = scipy.signal.sosfiltfilt(sos, data, axis=0)
    data_seg_2 = data_seg_1.copy()

    # Add test saturation at the start, end of recording
    # as well as across and within chunks (30k samples).
    # Two cases which are not tested are a single event
    # exactly on the border, as it makes testing complex
    # This was checked manually and any future breaking change
    # on this function would be extremely unlikely only to break this case.
    all_starts = np.array([0, 29950, 45123, 90005, 149500])
    all_stops = np.array([1001, 30011, 45126, 90006, 149999])

    second_seg_stop_offset = 10
    for start, stop in zip(all_starts, all_stops):
        data_seg_1[start:stop, :] = sat_value
        # differentiate the second segment for testing purposes
        data_seg_2[start : stop + second_seg_stop_offset, :] = sat_value

    # Add slow artifact
    start_slow_artifact = 6100
    stop_slow_artifact = 6300
    accepted_slope = diff_threshold_uV * 0.9
    start_rising_sample = int(np.floor(start_slow_artifact - sat_value / accepted_slope))
    stop_falling_sample = int(np.ceil(stop_slow_artifact + sat_value / accepted_slope))

    offsets = [0, second_seg_stop_offset]
    data_segs = [data_seg_1, data_seg_2]
    for offset, data_seg in zip(offsets, data_segs):
        start_rising = start_rising_sample
        stop_rising = start_slow_artifact
        start_falling = stop_slow_artifact + offset
        stop_falling = stop_falling_sample + offset
        data_seg[stop_rising:start_falling, :] = sat_value
        data_seg[start_rising:stop_rising, :] = np.tile(
            (accepted_slope * np.arange(stop_rising - start_rising))[:, None], (1, num_chans)
        )
        data_seg[start_falling:stop_falling, :] = np.tile(
            (sat_value - accepted_slope * np.arange(stop_falling - start_falling))[:, None], (1, num_chans)
        )

    # Add start and stop of slow artifact to start/stops
    all_starts = np.sort(np.append(all_starts, start_slow_artifact))
    all_stops = np.clip(np.sort(np.append(all_stops, stop_slow_artifact)), a_min=0, a_max=data_seg_1.shape[0] - 1)

    gain = 2.34  # mimic NP1.0
    offset = 0

    if debug_plots:
        import matplotlib.pyplot as plt

        plt.plot(data_seg_1)
        plt.title("data float")
        plt.show()
        plt.plot(np.diff(data_seg_1, axis=0))
        plt.title("diff float")
        plt.show()

    seg_1_int16 = np.clip(np.rint((data_seg_1 - offset) / gain), -32768, 32767).astype(np.int16)
    seg_2_int16 = np.clip(np.rint((data_seg_2 - offset) / gain), -32768, 32767).astype(np.int16)

    if debug_plots:
        plt.plot(seg_1_int16)
        plt.title("data int")
        plt.show()
        plt.plot(np.diff(seg_1_int16, axis=0))
        plt.title("diff int")
        plt.show()

    recording = NumpyRecording([seg_1_int16, seg_2_int16], sampling_frequency)
    recording.set_channel_gains(gain)
    recording.set_channel_offsets([offset] * num_chans)

    periods = detect_saturation_periods(
        recording,
        saturation_threshold_uV=sat_value * 0.98,
        diff_threshold_uV=diff_threshold_uV,
        job_kwargs=job_kwargs,
    )

    seg_1_periods = periods[np.where(periods["segment_index"] == 0)]
    seg_2_periods = periods[np.where(periods["segment_index"] == 1)]

    # For the start times, all are one sample before the actual saturated
    # period starts because the derivative threshold is exceeded at one
    # sample before the saturation starts. Therefore this one-sample-offset
    # on the start times is an implicit test that the derivative
    # threshold is working properly.
    tolerance_samples = 1
    offsets = np.array([0, second_seg_stop_offset])
    for seg_periods, offset in zip([seg_1_periods, seg_2_periods], offsets):
        starts = seg_periods["start_sample_index"]
        stops = seg_periods["end_sample_index"]
        start_diffs = np.abs(starts - all_starts)
        assert np.all(start_diffs <= tolerance_samples)
        stop_diffs = np.abs(stops - np.clip(all_stops + offset, a_min=0, a_max=data_seg_1.shape[0] - 1))
        assert np.all(stop_diffs <= tolerance_samples)

    # Check that slow rising and falling phases are not in periods
    # The ramp slope is 90% of diff_threshold_uV, so they should not be detected.
    for seg_periods, seg_offset in zip([seg_1_periods, seg_2_periods], offsets):
        slow_period_idx = np.argmin(np.abs(seg_periods["start_sample_index"] - start_slow_artifact))
        slow_period = seg_periods[slow_period_idx]
        assert slow_period["start_sample_index"] >= start_rising_sample + tolerance_samples, (
            "Slow artifact period starts in the rising phase"
        )
        assert slow_period["end_sample_index"] <= stop_falling_sample + seg_offset - tolerance_samples, (
            "Slow artifact period ends in the falling phase"
        )

    # Just do a quick test that a threshold slightly over the sat value is not detected.
    # In this case we only see the derivative threshold detection. We do not play around with this
    # threshold because the derivative threshold is not easy to predict (the baseline sample is random).
    periods_only_diff = detect_saturation_periods(
        recording,
        saturation_threshold_uV=sat_value * 1.02,
        diff_threshold_uV=diff_threshold_uV,
        job_kwargs=job_kwargs,
    )
    assert abs(periods_only_diff["start_sample_index"][0] - 1000) <= tolerance_samples
    assert abs(periods_only_diff["end_sample_index"][0] - 1001) <= tolerance_samples

    # Test that the same result is obtained with the detect_artifact_periods function with method="saturation" and the
    # same parameters.
    periods_entry_function = detect_artifact_periods(
        recording,
        method="saturation",
        method_kwargs=dict(
            saturation_threshold_uV=sat_value * 0.98,
            diff_threshold_uV=diff_threshold_uV,
        ),
        job_kwargs=job_kwargs,
    )
    assert np.array_equal(periods, periods_entry_function)

    # Test that the same result is obtained with multiple jobs
    job_kwargs = {"chunk_size": chunk_size, "n_jobs": 2}
    periods_entry_function_parallel = detect_artifact_periods(
        recording,
        method="saturation",
        method_kwargs=dict(
            saturation_threshold_uV=sat_value * 0.98,
            diff_threshold_uV=diff_threshold_uV,
        ),
        job_kwargs=job_kwargs,
    )
    assert np.array_equal(periods, periods_entry_function_parallel)

    # Test that the same result is obtained with saturation_threshold_uV annotation
    recording.annotate(saturation_threshold_uV=sat_value * 0.98)
    periods_entry_with_annotation = detect_artifact_periods(
        recording,
        method="saturation",
        method_kwargs=dict(
            saturation_threshold_uV=None,
            diff_threshold_uV=diff_threshold_uV,
        ),
        job_kwargs=job_kwargs,
    )
    assert np.array_equal(periods, periods_entry_with_annotation)


def test_detect_saturation_signed():
    import scipy.signal

    num_chans = 32
    sampling_frequency = 30000
    chunk_size = 30000
    job_kwargs = {"chunk_size": chunk_size}

    sat_value = 1200
    noise_level = 10
    rng = np.random.default_rng(0)
    data = noise_level * rng.uniform(low=-0.5, high=0.5, size=(90000, num_chans)) * 10

    sos = scipy.signal.butter(N=3, Wn=8000 / (sampling_frequency / 2), btype="low", output="sos")
    data = scipy.signal.sosfiltfilt(sos, data, axis=0)

    # Inject positive saturation in first third, negative in second third
    pos_start, pos_stop = 15000, 15500
    neg_start, neg_stop = 45000, 45500
    data[pos_start:pos_stop, :] = sat_value
    data[neg_start:neg_stop, :] = -sat_value

    gain = 2.34
    offset = 0
    data_int16 = np.clip(np.rint((data - offset) / gain), -32768, 32767).astype(np.int16)

    recording = NumpyRecording(data_int16, sampling_frequency)
    recording.set_channel_gains(gain)
    recording.set_channel_offsets([offset] * num_chans)

    periods = detect_saturation_periods(
        recording,
        saturation_threshold_uV=sat_value * 0.98,
        signed=True,
        job_kwargs=job_kwargs,
    )

    # Output dtype must include the "sign" field
    assert "sign" in periods.dtype.names

    pos_periods = periods[periods["sign"] == "positive"]
    neg_periods = periods[periods["sign"] == "negative"]
    assert len(pos_periods) > 0, "No positive saturation periods detected"
    assert len(neg_periods) > 0, "No negative saturation periods detected"

    # Positive period should be near the injected positive saturation
    tolerance = 1
    assert np.any(np.abs(pos_periods["start_sample_index"] - pos_start) <= tolerance)
    assert np.any(np.abs(pos_periods["end_sample_index"] - pos_stop) <= tolerance)

    # Negative period should be near the injected negative saturation
    assert np.any(np.abs(neg_periods["start_sample_index"] - neg_start) <= tolerance)
    assert np.any(np.abs(neg_periods["end_sample_index"] - neg_stop) <= tolerance)

    # Positive periods must not contain any sample indices from the negative injection
    for p in pos_periods:
        assert not (p["start_sample_index"] < neg_stop and p["end_sample_index"] > neg_start)

    # Negative periods must not contain any sample indices from the positive injection
    for p in neg_periods:
        assert not (p["start_sample_index"] < pos_stop and p["end_sample_index"] > pos_start)


def test_detect_and_remove_artifacts():
    import scipy.signal
    from spikeinterface.core import load

    num_chans = 32
    sampling_frequency = 30000
    chunk_size = 30000
    job_kwargs = {"chunk_size": chunk_size}

    sat_value = 1200
    noise_level = 10
    rng = np.random.default_rng(0)
    data = noise_level * rng.uniform(low=-0.5, high=0.5, size=(90000, num_chans)) * 10

    sos = scipy.signal.butter(N=3, Wn=8000 / (sampling_frequency / 2), btype="low", output="sos")
    data = scipy.signal.sosfiltfilt(sos, data, axis=0)

    sat_start, sat_stop = 15000, 15500
    data[sat_start:sat_stop, :] = sat_value

    gain = 2.34
    offset = 0
    data_int16 = np.clip(np.rint((data - offset) / gain), -32768, 32767).astype(np.int16)

    recording = NumpyRecording(data_int16, sampling_frequency)
    recording.set_channel_gains(gain)
    recording.set_channel_offsets([offset] * num_chans)

    # Basic usage: detect and zero out saturation in one step
    cleaned = detect_and_remove_artifacts(
        recording,
        method="saturation",
        method_kwargs=dict(saturation_threshold_uV=sat_value * 0.98),
        job_kwargs=job_kwargs,
    )
    traces = cleaned.get_traces(segment_index=0)
    assert traces[sat_start + 100, 0] == 0, "Saturated samples should be zeroed"
    assert traces[0, 0] != 0, "Non-saturated samples should not be zeroed"

    # noise mode on an int16 recording
    filled = detect_and_remove_artifacts(
        recording,
        method="saturation",
        method_kwargs=dict(saturation_threshold_uV=sat_value * 0.98),
        job_kwargs=job_kwargs,
        mode="noise",
    )
    assert filled.get_traces().dtype == recording.dtype

    # a wider taper reaches samples that the default one (7 samples) leaves untouched
    tapered = detect_and_remove_artifacts(
        recording,
        method="saturation",
        method_kwargs=dict(saturation_threshold_uV=sat_value * 0.98),
        job_kwargs=job_kwargs,
        mode="apodization",
        apodization_samples=101,
    )
    assert np.all(tapered.get_traces(start_frame=sat_start - 50, end_frame=sat_start - 49) == 0)
    # recordings saved before 0.107.0 store the taper length as `apodization`
    old_dict = tapered.to_dict()
    old_dict["kwargs"]["apodization"] = old_dict["kwargs"].pop("apodization_samples")
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        reloaded = load(old_dict)
    assert np.array_equal(reloaded.get_traces(), tapered.get_traces())

    # recording_to_detect: detect on raw recording, silence a separate (processed) recording
    # We use the same recording here just to exercise the code path
    cleaned_with_detect = detect_and_remove_artifacts(
        recording,
        recording_to_detect=recording,
        method="saturation",
        method_kwargs=dict(saturation_threshold_uV=sat_value * 0.98),
        job_kwargs=job_kwargs,
    )
    assert np.array_equal(cleaned.get_traces(), cleaned_with_detect.get_traces())

    # without a seed, a copy rebuilt from the recording's dict generates the same noise
    filled = detect_and_remove_artifacts(
        recording.astype("float32"),
        method="saturation",
        method_kwargs=dict(saturation_threshold_uV=sat_value * 0.98),
        job_kwargs=job_kwargs,
        mode="noise",
    )
    assert np.array_equal(filled.get_traces(), load(filled.to_dict()).get_traces())


def test_detect_and_remove_artifacts_json_roundtrip(tmp_path):
    from spikeinterface.core import load

    num_chans = 8
    data = np.zeros((30000, num_chans), dtype="float32")
    data[100:110, :] = 2000
    data[5000:5003, :] = -2000
    recording = NumpyRecording(data, 30000.0)
    recording.set_channel_gains(1.0)
    recording.set_channel_offsets(0.0)
    # save to binary so that the recording is JSON-serializable
    recording = recording.save(folder=tmp_path / "raw")

    # signed periods (with events) and empty periods (no events) must survive a JSON round-trip
    for name, threshold in [("signed", 1000.0), ("empty", 5000.0)]:
        cleaned = detect_and_remove_artifacts(
            recording, method="saturation", method_kwargs=dict(saturation_threshold_uV=threshold, signed=True)
        )
        cleaned.dump_to_json(tmp_path / f"{name}.json")
        reloaded = load(tmp_path / f"{name}.json")
        # compare values: empty signed periods reload with the base dtype (no "sign" field to infer)
        assert reloaded.periods.tolist() == cleaned.periods.tolist()
        assert np.array_equal(reloaded.get_traces(), cleaned.get_traces())
        if name == "signed":
            assert list(reloaded.periods["sign"]) == ["positive", "negative"]
        else:
            assert len(reloaded.periods) == 0


if __name__ == "__main__":
    # test_detect_artifact_by_envelope(True)
    test_detect_saturation_periods(False)
