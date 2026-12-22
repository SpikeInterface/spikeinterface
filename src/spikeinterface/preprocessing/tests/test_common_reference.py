import pytest

from spikeinterface.core import generate_recording, NumpyRecording
from probeinterface import Probe

from spikeinterface.preprocessing import common_reference

import numpy as np


def _generate_test_recording():
    recording = generate_recording(durations=[1.0], num_channels=4)
    recording = recording.rename_channels(np.array(["a", "b", "c", "d"]))
    return recording


@pytest.fixture
def recording():
    return _generate_test_recording()


def test_common_reference(recording, create_cache_folder):
    # Test simple case
    rec_cmr = common_reference(recording, reference="global", operator="median")
    rec_cmr_ref = common_reference(recording, reference="global", operator="median", ref_channel_ids=["a", "b", "c"])
    rec_car = common_reference(recording, reference="global", operator="average")
    rec_sin = common_reference(recording, reference="single", ref_channel_ids=["a"])
    rec_local_cmr = common_reference(
        recording, reference="local", local_radius=(25, 65), operator="median", min_local_neighbors=1
    )
    rec_local_car = common_reference(
        recording, reference="local", local_radius=(25, 65), operator="average", min_local_neighbors=1
    )

    traces = recording.get_traces()
    assert np.allclose(traces, rec_cmr.get_traces() + np.median(traces, axis=1, keepdims=True), atol=0.01)
    assert np.allclose(traces, rec_cmr_ref.get_traces() + np.median(traces[:, :3], axis=1, keepdims=True), atol=0.01)
    assert np.allclose(traces, rec_car.get_traces() + np.mean(traces, axis=1, keepdims=True), atol=0.01)
    assert not np.all(rec_sin.get_traces()[0])
    assert np.allclose(rec_sin.get_traces()[:, 1], traces[:, 1] - traces[:, 0])

    assert np.allclose(traces[:, 0], rec_local_cmr.get_traces()[:, 0] + np.median(traces[:, [2, 3]], axis=1), atol=0.01)
    assert np.allclose(traces[:, 1], rec_local_cmr.get_traces()[:, 1] + np.median(traces[:, [3]], axis=1), atol=0.01)

    assert np.allclose(traces[:, 0], rec_local_car.get_traces()[:, 0] + np.mean(traces[:, [2, 3]], axis=1), atol=0.01)
    assert np.allclose(traces[:, 1], rec_local_car.get_traces()[:, 1] + np.mean(traces[:, [3]], axis=1), atol=0.01)

    # Saving tests
    rec_cmr.save(folder=create_cache_folder / "rec_cmr", verbose=False)
    rec_car.save(folder=create_cache_folder / "rec_car", verbose=False)
    rec_sin.save(folder=create_cache_folder / "rec_sin", verbose=False)
    rec_local_cmr.save(folder=create_cache_folder / "rec_local_cmr", verbose=False)
    rec_local_car.save(folder=create_cache_folder / "rec_local_car", verbose=False)


def test_common_reference_channel_slicing(recording):
    recording_cmr = common_reference(recording, reference="global", operator="median")
    recording_car = common_reference(recording, reference="global", operator="average")
    recording_single_reference = common_reference(recording, reference="single", ref_channel_ids=["b"])
    recording_local_cmr = common_reference(recording, reference="local", local_radius=(20, 65), operator="median")
    recording_local_car = common_reference(recording, reference="local", local_radius=(20, 65), operator="average")

    channel_ids = ["b", "d"]
    indices = recording.ids_to_indices(channel_ids)

    all_channel_ids = recording.channel_ids
    all_indices = recording.ids_to_indices(all_channel_ids)

    original_traces = recording.get_traces()

    cmr_trace = recording_cmr.get_traces(channel_ids=channel_ids)
    expected_trace = original_traces[:, indices] - np.median(original_traces, axis=1, keepdims=True)
    assert np.allclose(cmr_trace, expected_trace, atol=0.01)

    car_trace = recording_car.get_traces(channel_ids=channel_ids)
    expected_trace = original_traces[:, indices] - np.mean(original_traces, axis=1, keepdims=True)
    assert np.allclose(car_trace, expected_trace, atol=0.01)

    single_reference_trace = recording_single_reference.get_traces(channel_ids=channel_ids)
    single_reference_index = recording.ids_to_indices(["b"])
    expected_trace = original_traces[:, indices] - original_traces[:, single_reference_index]

    assert np.allclose(single_reference_trace, expected_trace, atol=0.01)

    local_trace = recording_local_cmr.get_traces(channel_ids=all_channel_ids)
    local_trace_sub = recording_local_cmr.get_traces(channel_ids=channel_ids)
    assert np.all(local_trace[:, indices] == local_trace_sub)

    local_trace = recording_local_car.get_traces(channel_ids=all_channel_ids)
    local_trace_sub = recording_local_car.get_traces(channel_ids=channel_ids)
    assert np.all(local_trace[:, indices] == local_trace_sub)

    # test segment slicing

    start_frame = 0
    end_frame = 10

    recording_segment_cmr = recording_cmr.segments[0]
    traces_cmr_all = recording_segment_cmr.get_traces(
        start_frame=start_frame, end_frame=end_frame, channel_indices=all_indices
    )
    traces_cmr_sub = recording_segment_cmr.get_traces(
        start_frame=start_frame, end_frame=end_frame, channel_indices=indices
    )

    assert np.all(traces_cmr_all[:, indices] == traces_cmr_sub)

    recording_segment_car = recording_car.segments[0]
    traces_car_all = recording_segment_car.get_traces(
        start_frame=start_frame, end_frame=end_frame, channel_indices=all_indices
    )
    traces_car_sub = recording_segment_car.get_traces(
        start_frame=start_frame, end_frame=end_frame, channel_indices=indices
    )

    assert np.all(traces_car_all[:, indices] == traces_car_sub)

    recording_segment_local = recording_local_car.segments[0]
    traces_local_all = recording_segment_local.get_traces(
        start_frame=start_frame, end_frame=end_frame, channel_indices=all_indices
    )
    traces_local_sub = recording_segment_local.get_traces(
        start_frame=start_frame, end_frame=end_frame, channel_indices=indices
    )

    assert np.all(traces_local_all[:, indices] == traces_local_sub)


def test_common_reference_groups(recording):
    original_traces = recording.get_traces()
    groups = [["a", "c", "d"], ["b"]]

    # median - global
    recording_cmr = common_reference(recording, reference="global", operator="median", groups=groups)
    traces = recording_cmr.get_traces(channel_ids=["c", "b", "d"])
    # c/d
    assert np.allclose(
        traces[:, 0], original_traces[:, 2] - np.median(original_traces[:, [0, 2, 3]], axis=1), atol=0.01
    )
    assert np.allclose(
        traces[:, 2], original_traces[:, 3] - np.median(original_traces[:, [0, 2, 3]], axis=1), atol=0.01
    )
    # b will be all zeros
    assert np.allclose(traces[:, 1], 0)

    traces = recording_cmr.get_traces(channel_ids=["a"])
    assert np.allclose(
        traces[:, 0], original_traces[:, 0] - np.median(original_traces[:, [0, 2, 3]], axis=1), atol=0.01
    )

    # single
    groups = [["a", "c"], ["b", "d"]]
    recording_single = common_reference(recording, reference="single", ref_channel_ids=["a", "b"], groups=groups)
    traces = recording_single.get_traces(channel_ids=["c", "b", "a", "d"])
    # c - referenced to a
    assert np.allclose(traces[:, 0], original_traces[:, 2] - original_traces[:, 0], atol=0.01)
    # b - all zeros
    assert np.allclose(traces[:, 1], 0)
    # a - all zeros
    assert np.allclose(traces[:, 2], 0)
    # d - referenced to b
    assert np.allclose(traces[:, 3], original_traces[:, 3] - original_traces[:, 1], atol=0.01)

    # TODO: fix this!
    traces = recording_single.get_traces(channel_ids=["d", "b"])
    # d - referenced to b
    assert np.allclose(traces[:, 0], original_traces[:, 3] - original_traces[:, 1], atol=0.01)
    # b - all zeros
    assert np.allclose(traces[:, 1], 0)


def test_common_reference_groups_cross(recording):
    # "global" reference with groups AND a per-group ref_channel_ids: each group is
    # referenced to a (possibly external) set of channels -> enables cross-group referencing.
    original_traces = recording.get_traces()
    groups = [["a", "c"], ["b", "d"]]
    ref_channel_ids = [["b", "d"], ["a", "c"]]  # reference each group to the OTHER group's channels

    rec_cross = common_reference(
        recording, reference="global", operator="median", groups=groups, ref_channel_ids=ref_channel_ids
    )
    traces = rec_cross.get_traces(channel_ids=["a", "b", "c", "d"])
    # a, c (group 0) referenced to median of b, d
    ref0 = np.median(original_traces[:, [1, 3]], axis=1)
    assert np.allclose(traces[:, 0], original_traces[:, 0] - ref0, atol=0.01)
    assert np.allclose(traces[:, 2], original_traces[:, 2] - ref0, atol=0.01)
    # b, d (group 1) referenced to median of a, c
    ref1 = np.median(original_traces[:, [0, 2]], axis=1)
    assert np.allclose(traces[:, 1], original_traces[:, 1] - ref1, atol=0.01)
    assert np.allclose(traces[:, 3], original_traces[:, 3] - ref1, atol=0.01)

    # mismatched lengths raise
    with pytest.raises(AssertionError):
        common_reference(recording, reference="global", groups=groups, ref_channel_ids=[["b", "d"]])


def test_out_of_group_common_reference(recording):
    # ref_channel_ids="out_of_group" shortcut: reference each group to all channels NOT in it.
    groups = [["a", "c"], ["b", "d"]]
    # out-of-group channels for these groups within {a,b,c,d} are exactly [["b","d"], ["a","c"]]
    explicit = common_reference(
        recording, reference="global", operator="median", groups=groups, ref_channel_ids=[["b", "d"], ["a", "c"]]
    )
    sugar = common_reference(
        recording, reference="global", operator="median", groups=groups, ref_channel_ids="out_of_group"
    )
    assert np.allclose(sugar.get_traces(), explicit.get_traces(), atol=1e-6)

    # "out_of_group" requires groups
    with pytest.raises(ValueError):
        common_reference(recording, reference="global", ref_channel_ids="out_of_group")


def test_common_reference_int_dtype_rounds():
    # Casting the re-referenced float traces down to an integer dtype must round
    # to the nearest integer, not truncate toward zero (b3).
    traces = np.array([[0.0, 10.4], [0.0, -10.4]], dtype="float32")
    recording = NumpyRecording([traces], sampling_frequency=1.0)
    recording = recording.rename_channels(np.array(["a", "b"]))

    rec_sin = common_reference(recording, reference="single", ref_channel_ids=["a"], dtype="int16")
    result = rec_sin.get_traces(channel_ids=["b"])

    # 10.4 rounds to 10, -10.4 rounds to -10: truncation toward zero would give the
    # same values here, so also check a case where rounding and truncation differ.
    assert result[0, 0] == 10
    assert result[1, 0] == -10

    traces2 = np.array([[0.0, 10.6], [0.0, -10.6]], dtype="float32")
    recording2 = NumpyRecording([traces2], sampling_frequency=1.0)
    recording2 = recording2.rename_channels(np.array(["a", "b"]))
    rec_sin2 = common_reference(recording2, reference="single", ref_channel_ids=["a"], dtype="int16")
    result2 = rec_sin2.get_traces(channel_ids=["b"])

    # Truncation toward zero would give 10 / -10; correct rounding gives 11 / -11.
    assert result2[0, 0] == 11
    assert result2[1, 0] == -11


def test_min_local_radius():
    # Test that local radius smaller than the number of channels is handled correctly
    recording = generate_recording(durations=[1.0], num_channels=32)
    # remove closest channel to first channel
    recording = recording.remove_channels(recording.channel_ids[1:5])
    with pytest.warns(UserWarning):
        _ = common_reference(
            recording, reference="local", local_radius=(60, 150), operator="average", min_local_neighbors=5
        )


def test_local_reference_can_use_3d_probe_geometry():
    traces = np.tile(np.array([[10, 2, 1]], dtype="float32"), (10, 1))
    recording = NumpyRecording(traces, sampling_frequency=30_000)
    probe = Probe(ndim=3, si_units="um")
    probe.set_contacts(
        positions=np.array([[0, 0, 0], [50, 0, 50], [100, 0, 0]]),
        plane_axes=np.broadcast_to(np.eye(3)[:2], (3, 2, 3)),
    )
    probe.set_device_channel_indices(np.arange(3))
    recording.set_probe(probe)

    with pytest.warns(UserWarning, match="not have enough neighbors"):
        reference_xy = common_reference(recording, reference="local", local_radius=(60, 80), min_local_neighbors=1)
    reference_xyz = common_reference(
        recording, reference="local", local_radius=(60, 80), min_local_neighbors=1, local_axes="xyz"
    )
    assert np.all(reference_xy.get_traces()[:, 0] == 9)
    assert np.all(reference_xyz.get_traces()[:, 0] == 8)


@pytest.mark.parametrize("operator", ["median", "average"])
def test_local_reference_no_channel_beyond_exclude_radius(operator):
    # When no channel at all lies beyond the exclude (inner) radius, there is nothing to build a
    # local reference from. This used to raise a ZeroDivisionError at init. The channels should now
    # be left unreferenced and a warning should be raised instead.
    recording = generate_recording(durations=[1.0], num_channels=4, set_probe=False)
    recording = recording.rename_channels(np.array(["a", "b", "c", "d"]))
    # Tetrode-like geometry: every channel is within 30 um of every other one
    recording.set_dummy_probe_from_locations(np.array([[0.0, 0.0], [0.0, 20.0], [20.0, 0.0], [20.0, 20.0]]))

    with pytest.warns(UserWarning, match="left unreferenced"):
        rec_local = common_reference(recording, reference="local", local_radius=(30.0, 55.0), operator=operator)

    traces = recording.get_traces()
    assert np.array_equal(rec_local.get_traces(), traces)


@pytest.mark.parametrize("operator", ["median", "average"])
def test_local_reference_partially_empty_annulus(operator):
    # Only some channels have no channel beyond the exclude radius. Those are left unreferenced while
    # the others are referenced normally.
    recording = generate_recording(durations=[1.0], num_channels=5, set_probe=False)
    recording = recording.rename_channels(np.array(["a", "b", "c", "d", "e"]))
    # "a" sits at the center of a cross, so the farthest channel from it is 100 um away. Every other
    # channel has the opposite arm of the cross 200 um away.
    locations = np.array([[0.0, 0.0], [-100.0, 0.0], [100.0, 0.0], [0.0, -100.0], [0.0, 100.0]])
    recording.set_dummy_probe_from_locations(locations)

    with pytest.warns(UserWarning, match="left unreferenced"):
        rec_local = common_reference(
            recording,
            reference="local",
            local_radius=(150.0, 400.0),
            operator=operator,
            min_local_neighbors=1,
        )

    traces = recording.get_traces()
    referenced_traces = rec_local.get_traces()

    # "a" has no channel beyond 150 um, so it is passed through unchanged
    assert np.array_equal(referenced_traces[:, 0], traces[:, 0])
    # the four arms are each referenced to the single opposite arm, which is 200 um away
    for channel_index, opposite_index in ((1, 2), (2, 1), (3, 4), (4, 3)):
        expected = traces[:, channel_index] - traces[:, opposite_index]
        assert np.allclose(referenced_traces[:, channel_index], expected, atol=1e-5)


@pytest.mark.skip(reason="This test can be used to check local CAR vs local CMR performance")
def test_local_car_vs_cmr_performance():
    import time

    # Test that local CAR is faster than local CMR when there are many channels
    recording = generate_recording(durations=[10.0], num_channels=384)

    rec_local_cmr = common_reference(
        recording, reference="local", local_radius=(20, 65), operator="median", min_local_neighbors=1
    )
    t_start_cmr = time.perf_counter()
    rec_local_cmr.get_traces()
    t_end_cmr = time.perf_counter()
    cmr_time = t_end_cmr - t_start_cmr

    rec_local_car = common_reference(
        recording, reference="local", local_radius=(20, 65), operator="average", min_local_neighbors=1
    )
    t_start_car = time.perf_counter()
    rec_local_car.get_traces()
    t_end_car = time.perf_counter()
    car_time = t_end_car - t_start_car

    print(f"Local CMR time: {cmr_time:.4f} seconds")
    print(f"Local CAR time: {car_time:.4f} seconds")
    assert car_time < cmr_time


@pytest.mark.parametrize("dtype", ["int16", "float32"])
def test_common_reference_median_matches_np_median(dtype):
    x = np.random.default_rng(0).normal(0, 20, (3000, 64)).astype(dtype)
    recording = NumpyRecording(x, 30000.0)
    expected = x - np.median(x, axis=1, keepdims=True)
    if dtype == "int16":
        expected = np.round(expected)
    np.testing.assert_array_equal(common_reference(recording).get_traces(), expected.astype(dtype))


if __name__ == "__main__":
    test_local_car_vs_cmr_performance()
