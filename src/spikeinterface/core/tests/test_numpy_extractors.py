import pytest
import numpy as np

from spikeinterface.core import (
    NumpyRecording,
    SharedMemoryRecording,
    NumpySorting,
    SharedMemorySorting,
    NumpyEvent,
    create_sorting_npz,
    load,
    NpzSortingExtractor,
    generate_recording,
)

from spikeinterface.core.base import minimum_spike_dtype
from spikeinterface.core.testing import check_sortings_equal


@pytest.fixture(scope="module")
def setup_NumpyRecording(tmp_path_factory):
    sampling_frequency = 30000
    timeseries_list = []
    for seg_index in range(3):
        traces = np.zeros((1000, 5), dtype="float64")
        timeseries_list.append(traces)

    rec = NumpyRecording(timeseries_list, sampling_frequency)
    # print(rec)
    cache_folder = tmp_path_factory.mktemp("cache_folder")
    rec.save(folder=cache_folder / "test_NumpyRecording")
    return cache_folder


def test_NumpyRecording_traces_read_only():
    traces = np.zeros((100, 4), dtype="float32")
    rec = NumpyRecording(traces, 30000.0)
    with pytest.raises(ValueError):
        rec.get_traces()[:] = 1
    assert np.all(rec.get_traces() == 0)
    assert traces.flags.writeable  # the caller's array is untouched


def test_SharedMemoryRecording():
    rec0 = generate_recording(num_channels=2, durations=[4.0, 3.0])
    # print(rec0)
    job_kwargs = dict(n_jobs=1, progress_bar=True)
    rec = SharedMemoryRecording.from_recording(rec0, **job_kwargs)

    d = rec.to_dict()
    rec_clone = load(d)
    traces = rec_clone.get_traces(start_frame=0, end_frame=30000, segment_index=0)

    assert rec.shms[0].name == rec_clone.shms[0].name

    del traces
    del rec_clone
    del rec


def test_NumpySorting(setup_NumpyRecording):
    sampling_frequency = 30000

    # empty
    unit_ids = []
    spikes = np.zeros(0, dtype=minimum_spike_dtype)
    sorting = NumpySorting(spikes, sampling_frequency, unit_ids)
    # print(sorting)

    # 2 columns
    samples = np.arange(0, 1000, 10)
    labels = np.zeros(samples.size, dtype="int64")
    labels[0::3] = 0
    labels[1::3] = 1
    labels[2::3] = 2
    sorting = NumpySorting.from_samples_and_labels(samples, labels, sampling_frequency)
    # print(sorting)
    assert sorting.get_num_segments() == 1

    # labels that are not in unit_ids, or that have another type
    for unit_ids in ([0, 1], ["0", "1", "2"]):
        with pytest.raises(ValueError, match="not in `unit_ids`"):
            NumpySorting.from_samples_and_labels(samples, labels, sampling_frequency, unit_ids=unit_ids)

    times = samples / sampling_frequency
    sorting_from_times = NumpySorting.from_times_and_labels(times, labels, sampling_frequency)
    check_sortings_equal(sorting, sorting_from_times)

    sorting = NumpySorting.from_samples_and_labels([samples] * 3, [labels] * 3, sampling_frequency)
    # print(sorting)
    assert sorting.get_num_segments() == 3

    # from other extracrtor
    num_seg = 2

    cache_folder = setup_NumpyRecording

    file_path = cache_folder / "test_NpzSortingExtractor.npz"
    create_sorting_npz(num_seg, file_path)
    other_sorting = NpzSortingExtractor(file_path)

    sorting = NumpySorting.from_sorting(other_sorting)
    # print(sorting)

    # Verify recording segment offsets and shifted sorting times survive conversion to NumpySorting.
    recording = generate_recording(num_channels=2, durations=[1.0, 1.0])
    recording.shift_times(shift=5.0, segment_index=0)
    recording.shift_times(shift=120.0, segment_index=1)
    other_sorting.register_recording(recording)
    other_sorting.shift_times(2.0)
    sorting_with_times = NumpySorting.from_sorting(other_sorting)

    for segment_index in range(other_sorting.get_num_segments()):
        assert sorting_with_times.get_start_time(segment_index) == other_sorting.get_start_time(segment_index)
        for unit_id in other_sorting.unit_ids:
            assert np.array_equal(
                sorting_with_times.get_unit_spike_train(unit_id, segment_index=segment_index, return_times=True),
                other_sorting.get_unit_spike_train(unit_id, segment_index=segment_index, return_times=True),
            )

    # construct back from kwargs keep the same array
    sorting2 = load(sorting.to_dict())
    assert np.shares_memory(sorting2._cached_time_ordered["spikes"], sorting._cached_time_ordered["spikes"])


def test_NumpySorting_num_segments():
    sampling_frequency = 30000
    spikes = np.zeros(2, dtype=minimum_spike_dtype)
    spikes["sample_index"] = [10, 20]

    # by default, the number of segments is inferred from the last spike
    assert NumpySorting(spikes, sampling_frequency, ["a"]).get_num_segments() == 1

    # trailing segments without spikes, which must also survive a round trip through the kwargs
    sorting = NumpySorting(spikes, sampling_frequency, ["a"], num_segments=3)
    assert sorting.get_num_segments() == 3
    assert sorting.get_unit_spike_train("a", segment_index=2).size == 0
    assert load(sorting.to_dict()).get_num_segments() == 3
    assert NumpySorting.from_sorting(sorting).get_num_segments() == 3

    # no spikes at all
    no_spikes = np.zeros(0, dtype=minimum_spike_dtype)
    assert NumpySorting(no_spikes, sampling_frequency, ["a"], num_segments=2).get_num_segments() == 2

    # fewer segments than the spikes span
    spikes["segment_index"] = [0, 1]
    with pytest.raises(ValueError, match="num_segments"):
        NumpySorting(spikes, sampling_frequency, ["a"], num_segments=1)


def test_SharedMemorySorting():
    sampling_frequency = 30000
    unit_ids = ["a", "b", "c"]
    spikes = np.zeros(100, dtype=minimum_spike_dtype)
    spikes["sample_index"][:] = np.arange(0, 1000, 10, dtype="int64")
    spikes["unit_index"][0::3] = 0
    spikes["unit_index"][1::3] = 1
    spikes["unit_index"][2::3] = 2
    np_sorting = NumpySorting(spikes, sampling_frequency, unit_ids)
    # print(np_sorting)

    sorting = SharedMemorySorting.from_sorting(np_sorting)
    # print(sorting)
    assert sorting._cached_time_ordered is not None

    # print(sorting.to_spike_vector())
    d = sorting.to_dict()

    sorting_reload = load(d)
    # print(sorting_reload)
    # print(sorting_reload.to_spike_vector())

    assert sorting.shm.name == sorting_reload.shm.name


def test_NumpyEvent():
    # one segment - dtype simple
    d = {
        "trig0": np.array([1, 10, 100]),
        "trig1": np.array([1, 50, 150]),
    }
    event = NumpyEvent.from_dict(d)

    times = event.get_events("trig0")
    assert times[2] == 100

    times = event.get_events("trig1")
    assert times[2] == 150

    # 2 segments - dtype simple
    event = NumpyEvent.from_dict([d, d])
    times = event.get_events("trig1", segment_index=1)
    assert times[2] == 150

    # 2 segments - dtype structured for one trig
    d = {
        "trig0": np.array([1, 10, 100]),
        "trig1": np.array([1, 50, 150]),
        "trig3": np.array([(1, 20), (50, 30), (150, 60)], dtype=[("time", "int64"), ("duration", "int64")]),
    }
    event = NumpyEvent.from_dict([d, d])
    times = event.get_events("trig1", segment_index=1)
    assert times[2] == 150

    times = event.get_events("trig3", segment_index=1)
    assert times.dtype.fields is not None
    assert times["time"][2] == 150
    assert times["duration"][2] == 60

    times = event.get_events("trig3", segment_index=1, end_time=100)
    assert times.size == 2


if __name__ == "__main__":
    # test_NumpyRecording()
    # test_SharedMemoryRecording()
    test_NumpySorting()
    # test_SharedMemorySorting()
    # test_NumpyEvent()
