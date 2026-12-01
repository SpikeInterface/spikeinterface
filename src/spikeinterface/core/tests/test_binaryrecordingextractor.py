import mmap
import pytest
import numpy as np
from pathlib import Path

import spikeinterface
from spikeinterface.core import BinaryRecordingExtractor, MockRecording
from spikeinterface.core.base import BaseExtractor
from spikeinterface.core.numpyextractors import NumpyRecording


def test_BinaryRecordingExtractor(create_cache_folder):
    cache_folder = create_cache_folder
    num_seg = 2
    num_channels = 3
    num_samples = 30
    sampling_frequency = 10000
    dtype = "int16"

    file_paths = [cache_folder / f"test_BinaryRecordingExtractor_{i}.raw" for i in range(num_seg)]
    for i in range(num_seg):
        np.memmap(file_paths[i], dtype=dtype, mode="w+", shape=(num_samples, num_channels))

    rec = BinaryRecordingExtractor(
        file_paths=file_paths,
        sampling_frequency=sampling_frequency,
        num_channels=num_channels,
        dtype=dtype,
    )

    file_paths = [cache_folder / f"test_BinaryRecordingExtractor_copied_{i}.raw" for i in range(num_seg)]
    BinaryRecordingExtractor.write_recording(rec, file_paths)

    file_paths = [cache_folder / f"test_BinaryRecordingExtractor_{i}.raw" for i in range(num_seg)]
    assert (cache_folder / "test_BinaryRecordingExtractor_copied_0.raw").is_file()


def test_round_trip(tmp_path):
    num_channels = 10
    num_samples = 500
    traces_list = [np.ones(shape=(num_samples, num_channels), dtype="int32")]
    sampling_frequency = 30_000.0
    recording = NumpyRecording(traces_list=traces_list, sampling_frequency=sampling_frequency)

    file_path = tmp_path / "test_BinaryRecordingExtractor.raw"
    dtype = recording.get_dtype()
    BinaryRecordingExtractor.write_recording(recording=recording, dtype=dtype, file_paths=file_path)

    sampling_frequency = recording.get_sampling_frequency()
    num_channels = recording.get_num_channels()
    binary_recorder = BinaryRecordingExtractor(
        file_paths=file_path,
        sampling_frequency=sampling_frequency,
        num_channels=num_channels,
        dtype=dtype,
    )

    # Test for full traces
    assert np.allclose(recording.get_traces(), binary_recorder.get_traces())

    # Ttest for a sub-set of the traces
    start_frame = 20
    end_frame = 40
    smaller_traces = recording.get_traces(start_frame=start_frame, end_frame=end_frame)
    binary_smaller_traces = binary_recorder.get_traces(start_frame=start_frame, end_frame=end_frame)

    np.allclose(smaller_traces, binary_smaller_traces)


@pytest.fixture(scope="module")
def folder_with_binary_files(tmpdir_factory):
    tmp_path = Path(tmpdir_factory.mktemp("spike_interface_test"))
    folder = tmp_path / "test_binary_recording"
    num_channels = 32
    sampling_frequency = 30_000.0
    dtype = "float32"
    recording = MockRecording(
        durations=[1.0],
        sampling_frequency=sampling_frequency,
        num_channels=num_channels,
        dtype=dtype,
    )
    dtype = recording.get_dtype()
    recording.save(folder=folder, overwrite=True)

    return folder


def test_sequential_reading_of_small_traces(folder_with_binary_files):
    # Test that memmap is read correctly when pointing to specific frames
    folder = folder_with_binary_files
    num_channels = 32
    sampling_frequency = 30_000.0
    dtype = "float32"

    file_paths = [folder / "traces_cached_seg0.raw"]
    recording = BinaryRecordingExtractor(
        num_channels=num_channels,
        file_paths=file_paths,
        sampling_frequency=sampling_frequency,
        dtype=dtype,
    )

    full_traces = recording.get_traces()

    # Test for a sub-set of the traces
    start_frame = 10
    end_frame = 15
    small_traces = recording.get_traces(start_frame=start_frame, end_frame=end_frame)
    expected_traces = full_traces[start_frame:end_frame, :]
    assert np.allclose(small_traces, expected_traces)

    # Test for a sub-set of the traces
    start_frame = 1000
    end_frame = 1100
    small_traces = recording.get_traces(start_frame=start_frame, end_frame=end_frame)
    expected_traces = full_traces[start_frame:end_frame, :]
    assert np.allclose(small_traces, expected_traces)

    # Test for a sub-set of the traces
    start_frame = 10_000
    end_frame = 11_000
    small_traces = recording.get_traces(start_frame=start_frame, end_frame=end_frame)
    expected_traces = full_traces[start_frame:end_frame, :]
    assert np.allclose(small_traces, expected_traces)


def test_num_chan_backward_compatibility_within_same_version(tmp_path):
    # A dict written by the same major.minor can still carry a kwarg that the current
    # constructor no longer accepts, so the repair hook must run whatever version it records.
    num_channels = 3
    num_samples = 30
    sampling_frequency = 10_000.0
    dtype = "int16"

    file_path = tmp_path / "test_num_chan_backward_compatibility.raw"
    np.memmap(file_path, dtype=dtype, mode="w+", shape=(num_samples, num_channels))

    recording = BinaryRecordingExtractor(
        file_paths=file_path,
        sampling_frequency=sampling_frequency,
        num_channels=num_channels,
        dtype=dtype,
    )

    dictionary = recording.to_dict()
    assert dictionary["version"] == spikeinterface.__version__
    dictionary["kwargs"]["num_chan"] = dictionary["kwargs"].pop("num_channels")

    loaded_recording = BaseExtractor.from_dict(dictionary)
    assert loaded_recording.get_num_channels() == num_channels


if __name__ == "__main__":
    test_BinaryRecordingExtractor()


@pytest.mark.parametrize("time_axis", [0, 1])
def test_cache_false_matches_cache_true(tmp_path, time_axis):
    num_channels = 5
    num_samples = 3001
    file_offset = 13
    dtype = "int16"
    data = np.random.default_rng(0).integers(-1000, 1000, size=(num_samples, num_channels), dtype=dtype)
    file_path = tmp_path / "traces.raw"
    with open(file_path, "wb") as f:
        f.write(b"\0" * file_offset)
        f.write((data if time_axis == 0 else data.T.copy()).tobytes())

    kwargs = dict(
        file_paths=file_path,
        sampling_frequency=30_000.0,
        num_channels=num_channels,
        dtype=dtype,
        time_axis=time_axis,
        file_offset=file_offset,
    )
    rec_cached = BinaryRecordingExtractor(**kwargs)
    rec_uncached = BinaryRecordingExtractor(**kwargs, cache=False)
    assert rec_uncached._kwargs["cache"] is False

    channel_ids = rec_cached.channel_ids[[0, 2, 4]]
    for start_frame, end_frame, ids in [
        (None, None, None),
        (5, 2049, None),
        (2000, num_samples, channel_ids),
    ]:
        expected = rec_cached.get_traces(start_frame=start_frame, end_frame=end_frame, channel_ids=ids)
        traces = rec_uncached.get_traces(start_frame=start_frame, end_frame=end_frame, channel_ids=ids)
        np.testing.assert_array_equal(traces, expected)
    np.testing.assert_array_equal(rec_uncached.get_traces(), data)

    # the flag survives a dump/load round trip
    rec_loaded = BaseExtractor.from_dict(rec_uncached.to_dict())
    assert rec_loaded._recording_segments[0].cache is False


def test_save_binary_cache_false(tmp_path):
    recording = MockRecording(num_channels=4, sampling_frequency=10_000.0, durations=[0.5])
    saved = recording.save(folder=tmp_path / "binary", cache=False)
    assert saved._recording_segments[0].cache is False
    np.testing.assert_array_equal(saved.get_traces(), recording.get_traces())


@pytest.mark.skipif(not hasattr(mmap, "MADV_SEQUENTIAL"), reason="madvise(MADV_SEQUENTIAL) not available")
@pytest.mark.parametrize("cache", [True, False])
def test_cache_false_advises_sequential(tmp_path, monkeypatch, cache):
    advice = []

    class SpyMmap(mmap.mmap):
        def madvise(self, option, *args):
            advice.append(option)
            return super().madvise(option, *args)

    monkeypatch.setattr(mmap, "mmap", SpyMmap)
    file_path = tmp_path / "traces.raw"
    np.zeros((1000, 4), dtype="int16").tofile(file_path)
    rec = BinaryRecordingExtractor(file_path, sampling_frequency=30_000.0, num_channels=4, dtype="int16", cache=cache)
    rec.get_traces(start_frame=10, end_frame=500)
    assert advice == ([] if cache else [mmap.MADV_SEQUENTIAL])
