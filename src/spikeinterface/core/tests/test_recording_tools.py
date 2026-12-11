import numpy as np

from spikeinterface.core import NumpyRecording, generate_recording, MockRecording
from probeinterface import Probe

from spikeinterface.core.binaryrecordingextractor import BinaryRecordingExtractor


from spikeinterface.core.recording_tools import (
    write_binary_recording,
    write_memory_recording,
    get_random_data_chunks,
    get_chunk_with_margin,
    get_closest_channels,
    get_noise_levels,
    order_channels_by_depth,
    do_recording_attributes_match,
    get_rec_attributes,
)


def test_write_binary_recording(tmp_path):
    # Test write_binary_recording() with loop (n_jobs=1)
    # Setup
    sampling_frequency = 30_000
    num_channels = 2
    dtype = "float32"

    durations = [10.0]
    recording = MockRecording(
        durations=durations,
        num_channels=num_channels,
        sampling_frequency=sampling_frequency,
        strategy="tile_pregenerated",
    )
    file_paths = [tmp_path / "binary01.raw"]

    # Write binary recording
    job_kwargs = dict(n_jobs=1)
    write_binary_recording(recording, file_paths=file_paths, dtype=dtype, verbose=False, **job_kwargs)

    # Check if written data matches original data
    recorder_binary = BinaryRecordingExtractor(
        file_paths=file_paths, sampling_frequency=sampling_frequency, num_channels=num_channels, dtype=dtype
    )
    assert np.allclose(recorder_binary.get_traces(), recording.get_traces())


def test_write_binary_recording_offset(tmp_path):
    # Test write_binary_recording() with loop (n_jobs=1)
    # Setup
    sampling_frequency = 30_000
    num_channels = 2
    dtype = "float32"

    durations = [10.0]
    recording = MockRecording(
        durations=durations,
        num_channels=num_channels,
        sampling_frequency=sampling_frequency,
        strategy="tile_pregenerated",
    )
    file_paths = [tmp_path / "binary01.raw"]

    # Write binary recording
    job_kwargs = dict(n_jobs=1)
    byte_offset = 125
    write_binary_recording(
        recording, file_paths=file_paths, dtype=dtype, byte_offset=byte_offset, verbose=False, **job_kwargs
    )

    # Check if written data matches original data
    recorder_binary = BinaryRecordingExtractor(
        file_paths=file_paths,
        sampling_frequency=sampling_frequency,
        num_channels=num_channels,
        dtype=dtype,
        file_offset=byte_offset,
    )
    assert np.allclose(recorder_binary.get_traces(), recording.get_traces())


def test_write_binary_recording_parallel(tmp_path):
    # Test write_binary_recording() with parallel processing (n_jobs=2)

    # Setup
    sampling_frequency = 30_000
    num_channels = 2
    dtype = "float32"
    durations = [10.30, 3.5]
    recording = MockRecording(
        durations=durations,
        num_channels=num_channels,
        sampling_frequency=sampling_frequency,
        dtype=dtype,
        strategy="tile_pregenerated",
    )
    file_paths = [tmp_path / "binary01.raw", tmp_path / "binary02.raw"]

    # Write binary recording
    job_kwargs = dict(n_jobs=2, chunk_memory="100k", mp_context="spawn")
    write_binary_recording(recording, file_paths=file_paths, dtype=dtype, verbose=False, **job_kwargs)

    # Check if written data matches original data
    recorder_binary = BinaryRecordingExtractor(
        file_paths=file_paths, sampling_frequency=sampling_frequency, num_channels=num_channels, dtype=dtype
    )
    for segment_index in range(recording.get_num_segments()):
        binary_traces = recorder_binary.get_traces(segment_index=segment_index)
        recording_traces = recording.get_traces(segment_index=segment_index)
        assert np.allclose(binary_traces, recording_traces)


def test_write_binary_recording_multiple_segment(tmp_path):
    # Test write_binary_recording() with multiple segments (n_jobs=2)
    # Setup
    sampling_frequency = 30_000
    num_channels = 10
    dtype = "float32"

    durations = [10.30, 3.5]
    recording = MockRecording(
        durations=durations,
        num_channels=num_channels,
        sampling_frequency=sampling_frequency,
        strategy="tile_pregenerated",
    )
    file_paths = [tmp_path / "binary01.raw", tmp_path / "binary02.raw"]

    # Write binary recording
    job_kwargs = dict(n_jobs=2, chunk_memory="100k", mp_context="spawn")
    write_binary_recording(recording, file_paths=file_paths, dtype=dtype, verbose=False, **job_kwargs)

    # Check if written data matches original data
    recorder_binary = BinaryRecordingExtractor(
        file_paths=file_paths, sampling_frequency=sampling_frequency, num_channels=num_channels, dtype=dtype
    )

    for segment_index in range(recording.get_num_segments()):
        binary_traces = recorder_binary.get_traces(segment_index=segment_index)
        recording_traces = recording.get_traces(segment_index=segment_index)
        assert np.allclose(binary_traces, recording_traces)


def test_write_memory_recording():
    # 2 segments
    recording = MockRecording(
        num_channels=2, durations=[10.325, 3.5], sampling_frequency=30_000, strategy="tile_pregenerated"
    )

    # write with loop
    traces_list, shms = write_memory_recording(recording, dtype=None, verbose=True, n_jobs=1)

    traces_list, shms = write_memory_recording(
        recording, dtype=None, verbose=True, n_jobs=1, chunk_memory="100k", progress_bar=True
    )

    # write parallel
    traces_list, shms = write_memory_recording(recording, dtype=None, verbose=False, n_jobs=2, chunk_memory="100k")
    # need to clean the buffer
    del traces_list
    for shm in shms:
        shm.unlink()


def test_get_random_data_chunks():
    rec = generate_recording(num_channels=1, sampling_frequency=1000.0, durations=[10.0, 20.0])
    chunks = get_random_data_chunks(rec, num_chunks_per_segment=50, chunk_size=500, seed=0)
    assert chunks.shape == (50000, 1)


def test_get_closest_channels():
    rec = generate_recording(num_channels=32, sampling_frequency=1000.0, durations=[0.1])
    closest_channels_inds, distances = get_closest_channels(rec)
    closest_channels_inds, distances = get_closest_channels(rec, num_channels=4)


def test_channel_distances_can_use_3d_probe_geometry():
    recording = NumpyRecording(np.zeros((10, 3), dtype="float32"), sampling_frequency=30_000)
    probe = Probe(ndim=3, si_units="um")
    probe.set_contacts(
        positions=np.array([[0, 0, 0], [50, 0, 50], [100, 0, 0]]),
        plane_axes=np.broadcast_to(np.eye(3)[:2], (3, 2, 3)),
    )
    probe.set_device_channel_indices(np.arange(3))
    recording.set_probe(probe)

    assert get_channel_distances(recording)[0, 1] == 50
    assert np.isclose(get_channel_distances(recording, axes="xyz")[0, 1], np.sqrt(5000))
    _, distances_xy = get_closest_channels(recording)
    _, distances_xyz = get_closest_channels(recording, axes="xyz")
    assert distances_xy[0, 0] == 50
    assert np.isclose(distances_xyz[0, 0], np.sqrt(5000))


def test_get_noise_levels():
    job_kwargs = dict(n_jobs=1, progress_bar=True)
    rec = generate_recording(num_channels=2, sampling_frequency=1000.0, durations=[60.0])

    noise_levels_1 = get_noise_levels(rec, return_in_uV=False, **job_kwargs)
    noise_levels_2 = get_noise_levels(rec, return_in_uV=False, **job_kwargs)

    rec.set_channel_gains(0.1)
    rec.set_channel_offsets(0)
    _ = get_noise_levels(rec, return_in_uV=True, force_recompute=True, **job_kwargs)
    _ = get_noise_levels(rec, return_in_uV=True, method="std", **job_kwargs)

    # Generate a recording following a gaussian distribution to check the result of get_noise.
    std = 6.0
    seed = 0
    rng = np.random.default_rng(seed=seed)
    traces = rng.normal(loc=10.0, scale=std, size=(1_000_000, 2))
    recording = NumpyRecording(traces, 30000)

    assert np.all(noise_levels_1 == noise_levels_2)
    assert np.allclose(get_noise_levels(recording, return_in_uV=False, **job_kwargs), [std, std], rtol=1e-2, atol=1e-3)
    assert np.allclose(
        get_noise_levels(recording, method="std", return_in_uV=False, **job_kwargs), [std, std], rtol=1e-2, atol=1e-3
    )

    def mad_raw(**random_slices_kwargs):
        return get_noise_levels(rec, return_in_uV=False, random_slices_kwargs=random_slices_kwargs, **job_kwargs)

    # a call gets noise levels drawn with its random_slices_kwargs, where no seed accepts any seed
    fewer_chunks = mad_raw(num_chunks_per_segment=5, seed=1)
    assert not np.array_equal(fewer_chunks, noise_levels_1)
    assert np.array_equal(mad_raw(num_chunks_per_segment=5), fewer_chunks)
    unseeded = mad_raw()
    assert not np.array_equal(unseeded, fewer_chunks)
    seeded = mad_raw(seed=1)
    assert not np.array_equal(seeded, unseeded)
    assert np.array_equal(mad_raw(), seeded)

    # calls that leave random_slices_kwargs at their defaults get noise levels set by hand, which drop the stored ones
    rec.set_property("noise_level_mad_raw", [1.0, 2.0])
    assert np.array_equal(mad_raw(), [1.0, 2.0])
    assert np.array_equal(mad_raw(seed=1), seeded)


def test_get_noise_levels_output():
    # Generate a recording following a gaussian distribution to check the result of get_noise.
    std = 6.0
    seed = 0
    rng = np.random.default_rng(seed=seed)
    num_channels = 2
    num_samples = 10_000
    sampling_frequency = 30_000.0
    traces = rng.normal(loc=10.0, scale=std, size=(num_samples, num_channels))
    recording = NumpyRecording(traces_list=traces, sampling_frequency=sampling_frequency)

    std_estimated_with_mad = get_noise_levels(
        recording,
        method="mad",
        return_in_uV=False,
        random_slices_kwargs=dict(num_chunks_per_segment=40, chunk_size=1_000, seed=seed),
    )
    print(std_estimated_with_mad)
    assert np.allclose(std_estimated_with_mad, [std, std], rtol=1e-2, atol=1e-3)

    std_estimated_with_std = get_noise_levels(
        recording,
        method="std",
        return_in_uV=False,
        random_slices_kwargs=dict(num_chunks_per_segment=40, chunk_size=1_000, seed=seed),
    )
    assert np.allclose(std_estimated_with_std, [std, std], rtol=1e-2, atol=1e-3)


def test_get_chunk_with_margin():
    rec = generate_recording(num_channels=1, sampling_frequency=1000.0, durations=[10.0])
    rec_seg = rec.segments[0]
    length = rec_seg.get_num_samples()

    #  rec_segment, start_frame, end_frame, channel_indices, sample_margin

    traces, l, r = get_chunk_with_margin(rec_seg, None, None, None, 10)
    assert l == 0 and r == 0

    traces, l, r = get_chunk_with_margin(rec_seg, 5, None, None, 10)
    assert l == 5 and r == 0

    traces, l, r = get_chunk_with_margin(rec_seg, length - 1000, length - 5, None, 10)
    assert l == 10 and r == 5
    assert traces.shape[0] == 1010

    traces, l, r = get_chunk_with_margin(rec_seg, 2000, 3000, None, 10)
    assert l == 10 and r == 10
    assert traces.shape[0] == 1020

    # add zeros
    traces, l, r = get_chunk_with_margin(rec_seg, 5, 1005, None, 10, add_zeros=True)
    assert traces.shape[0] == 1020
    assert l == 10
    assert r == 10
    assert np.all(traces[:5] == 0)

    traces, l, r = get_chunk_with_margin(rec_seg, length - 1005, length - 5, None, 10, add_zeros=True)
    assert traces.shape[0] == 1020
    assert np.all(traces[-5:] == 0)
    assert l == 10
    assert r == 10

    traces, l, r = get_chunk_with_margin(rec_seg, length - 500, length + 500, None, 10, add_zeros=True)
    assert traces.shape[0] == 1020
    assert np.all(traces[-510:] == 0)
    assert l == 10
    assert r == 510

    # add zeros + window and/or dtype
    traces_windowed, l, r = get_chunk_with_margin(rec_seg, 5, 1005, None, 20, add_zeros=True, window_on_margin=True)
    traces_windowed, l, r = get_chunk_with_margin(
        rec_seg, length - 1005, length - 5, None, 20, add_zeros=True, window_on_margin=True
    )
    traces_windowed, l, r = get_chunk_with_margin(
        rec_seg, length - 500, length + 500, None, 10, add_zeros=True, window_on_margin=True
    )
    traces, l, r = get_chunk_with_margin(rec_seg, length - 1005, length - 5, None, 20, add_zeros=True, dtype="float64")
    assert traces.dtype == "float64"

    # import matplotlib.pyplot as plt
    # fig, ax = plt.subplots()
    # ax.plot(traces_windowed[:, 0], color='r', ls='--')
    # plt.show()


def test_order_channels_by_depth():
    rec = generate_recording(num_channels=10, sampling_frequency=1000.0, durations=[10.0], set_probe=False)
    locations = np.zeros((10, 2))
    locations[:, 1] = np.arange(10) // 2 * 50
    locations[:, 0] = np.arange(10) % 2 * 30

    locations_copy = locations.copy()
    locations_copy = locations_copy[::-1]
    rec.set_channel_locations(locations_copy)

    order_1d, _ = order_channels_by_depth(rec, dimensions="y")
    order_2d, order_r2d = order_channels_by_depth(rec, dimensions=("x", "y"))
    order_2d_fliped, _ = order_channels_by_depth(rec, dimensions=("x", "y"), flip=True)

    assert np.array_equal(locations[:, 1], locations_copy[order_1d][:, 1])
    assert np.array_equal(locations_copy[order_1d][:, 1], locations_copy[order_2d][:, 1])
    assert np.array_equal(locations, locations_copy[order_2d])
    assert np.array_equal(locations_copy, locations_copy[order_2d][order_r2d])
    assert np.array_equal(order_2d[::-1], order_2d_fliped)


def test_do_recording_attributes_match():
    recording = MockRecording(
        num_channels=2, durations=[10.325, 3.5], sampling_frequency=30_000, strategy="tile_pregenerated"
    )
    rec_attributes = get_rec_attributes(recording)
    do_match, _ = do_recording_attributes_match(recording, rec_attributes)
    assert do_match

    rec_attributes = get_rec_attributes(recording)
    rec_attributes["sampling_frequency"] = 1.0
    do_match, exc = do_recording_attributes_match(recording, rec_attributes)
    assert not do_match
    assert "sampling_frequency" in exc

    # check dtype options
    rec_attributes = get_rec_attributes(recording)
    rec_attributes["dtype"] = "int16"
    do_match, exc = do_recording_attributes_match(recording, rec_attributes)
    assert not do_match
    assert "dtype" in exc
    do_match, exc = do_recording_attributes_match(recording, rec_attributes, check_dtype=False)
    assert do_match

    # check missing dtype
    rec_attributes.pop("dtype")
    do_match, exc = do_recording_attributes_match(recording, rec_attributes)
    assert do_match


if __name__ == "__main__":
    # Create a temporary folder using the standard library
    # import tempfile

    # with tempfile.TemporaryDirectory() as tmpdirname:
    #     tmp_path = Path(tmpdirname)
    #     test_write_binary_recording(tmp_path)
    # test_write_memory_recording()

    # test_get_random_data_chunks()
    # test_get_closest_channels()
    # test_get_noise_levels()
    # test_get_noise_levels_output()
    test_order_channels_by_depth()
