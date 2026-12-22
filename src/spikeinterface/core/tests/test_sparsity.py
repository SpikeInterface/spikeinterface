import pytest

import numpy as np
import json

import probeinterface as pi

from spikeinterface.core import ChannelSparsity, estimate_sparsity, compute_sparsity, get_noise_levels
from spikeinterface.core.core_tools import check_json
from spikeinterface.core import NumpyRecording, generate_ground_truth_recording
from spikeinterface.core import create_sorting_analyzer
from spikeinterface.core import NumpyRecording, NumpySorting


def test_ChannelSparsity():
    for unit_ids in (["a", "b", "c", "d"], [4, 5, 6, 7]):
        channel_ids = [1, 2, 3]
        mask = np.zeros((4, 3), dtype="bool")
        mask[
            0,
            [
                0,
            ],
        ] = True
        mask[1, [0, 1, 2]] = True
        mask[2, [0, 2]] = True
        mask[
            3,
            [
                0,
            ],
        ] = True

        sparsity = ChannelSparsity(mask, unit_ids, channel_ids)
        print(sparsity)

        with pytest.raises(AssertionError):
            sparsity = ChannelSparsity(mask, unit_ids, channel_ids[:2])

        for key, v in sparsity.unit_id_to_channel_ids.items():
            assert key in unit_ids
            assert np.all(np.isin(v, channel_ids))

        for key, v in sparsity.unit_id_to_channel_indices.items():
            assert key in unit_ids
            assert np.all(v < len(channel_ids))

        sparsity2 = ChannelSparsity.from_unit_id_to_channel_ids(sparsity.unit_id_to_channel_ids, unit_ids, channel_ids)
        # print(sparsity2)
        assert np.array_equal(sparsity.mask, sparsity2.mask)

        d = sparsity.to_dict()
        # print(d)
        sparsity3 = ChannelSparsity.from_dict(d)
        assert np.array_equal(sparsity.mask, sparsity3.mask)
        # print(sparsity3)

        d2 = json.loads(json.dumps(check_json(d)))
        sparsity4 = ChannelSparsity.from_dict(d2)
        assert np.array_equal(sparsity.mask, sparsity4.mask)


def test_sparsify_waveforms():
    seed = 0
    rng = np.random.default_rng(seed=seed)

    num_units = 3
    num_samples = 5
    num_channels = 4

    is_mask_valid = False
    while not is_mask_valid:
        sparsity_mask = rng.integers(0, 1, size=(num_units, num_channels), endpoint=True, dtype="bool")
        is_mask_valid = np.all(sparsity_mask.sum(axis=1) > 0)

    unit_ids = np.arange(num_units)
    channel_ids = np.arange(num_channels)
    sparsity = ChannelSparsity(mask=sparsity_mask, unit_ids=unit_ids, channel_ids=channel_ids)

    for unit_id in unit_ids:
        waveforms_dense = rng.random(size=(num_units, num_samples, num_channels))

        # Test are_waveforms_dense
        assert sparsity.are_waveforms_dense(waveforms_dense)

        # Test sparsify
        waveforms_sparse = sparsity.sparsify_waveforms(waveforms_dense, unit_id=unit_id)
        non_zero_indices = sparsity.unit_id_to_channel_indices[unit_id]
        num_active_channels = len(non_zero_indices)
        assert waveforms_sparse.shape == (num_units, num_samples, num_active_channels)

        # Test round-trip (note that this is lossy)
        unit_id = unit_ids[unit_id]
        non_zero_indices = sparsity.unit_id_to_channel_indices[unit_id]
        waveforms_dense2 = sparsity.densify_waveforms(waveforms_sparse, unit_id=unit_id)
        assert np.array_equal(waveforms_dense[..., non_zero_indices], waveforms_dense2[..., non_zero_indices])

        # Test sparsify with one waveform (template)
        template_dense = waveforms_dense.mean(axis=0)
        template_sparse = sparsity.sparsify_waveforms(template_dense, unit_id=unit_id)
        assert template_sparse.shape == (num_samples, num_active_channels)

        # Test round trip with template
        template_dense2 = sparsity.densify_waveforms(template_sparse, unit_id=unit_id)
        assert np.array_equal(template_dense[..., non_zero_indices], template_dense2[:, non_zero_indices])


def test_densify_waveforms():
    seed = 0
    rng = np.random.default_rng(seed=seed)

    num_units = 3
    num_samples = 5
    num_channels = 4

    is_mask_valid = False
    while not is_mask_valid:
        sparsity_mask = rng.integers(0, 1, size=(num_units, num_channels), endpoint=True, dtype="bool")
        is_mask_valid = np.all(sparsity_mask.sum(axis=1) > 0)

    unit_ids = np.arange(num_units)
    channel_ids = np.arange(num_channels)
    sparsity = ChannelSparsity(mask=sparsity_mask, unit_ids=unit_ids, channel_ids=channel_ids)

    for unit_id in unit_ids:
        non_zero_indices = sparsity.unit_id_to_channel_indices[unit_id]
        num_active_channels = len(non_zero_indices)
        waveforms_sparse = rng.random(size=(num_units, num_samples, num_active_channels))

        # Test are waveforms sparse
        assert sparsity.are_waveforms_sparse(waveforms_sparse, unit_id=unit_id)

        # Test densify
        waveforms_dense = sparsity.densify_waveforms(waveforms_sparse, unit_id=unit_id)
        assert waveforms_dense.shape == (num_units, num_samples, num_channels)

        # Test round-trip
        waveforms_sparse2 = sparsity.sparsify_waveforms(waveforms_dense, unit_id=unit_id)
        assert np.array_equal(waveforms_sparse, waveforms_sparse2)

        # Test densify with one waveform (template)
        template_sparse = waveforms_sparse.mean(axis=0)
        template_dense = sparsity.densify_waveforms(template_sparse, unit_id=unit_id)
        assert template_dense.shape == (num_samples, num_channels)

        # Test round trip with template
        template_sparse2 = sparsity.sparsify_waveforms(template_dense, unit_id=unit_id)
        assert np.array_equal(template_sparse, template_sparse2)


def get_dataset():
    recording, sorting = generate_ground_truth_recording(
        durations=[30.0],
        sampling_frequency=16000.0,
        num_channels=10,
        num_units=5,
        generate_sorting_kwargs=dict(firing_rates=10.0, refractory_period_ms=4.0),
        noise_kwargs=dict(noise_levels=1.0, strategy="tile_pregenerated"),
        seed=2205,
    )
    recording.set_property("group", ["a"] * 5 + ["b"] * 5)
    sorting.set_property("group", ["a"] * 3 + ["b"] * 2)
    return recording, sorting


def test_estimate_sparsity_uses_single_probe_3d_geometry():
    positions = np.array([[0, 0, 0], [50, 0, 50], [100, 0, 0], [0, 0, 200]])
    probe = pi.Probe(ndim=3, si_units="um")
    probe.set_contacts(
        positions=positions,
        plane_axes=np.broadcast_to(np.eye(3)[:2], (len(positions), 2, 3)),
    )
    probe.set_device_channel_indices(np.arange(len(positions)))

    rng = np.random.default_rng(0)
    traces = rng.normal(0, 0.1, (4000, len(positions))).astype("float32")
    spike_samples = np.array([400, 900, 1400, 1900, 2400, 2900, 3400])
    traces[spike_samples, 0] -= 20
    recording = NumpyRecording(traces, sampling_frequency=20_000)
    recording.set_probe(probe)
    sorting = NumpySorting.from_unit_dict({1: spike_samples}, sampling_frequency=20_000)
    expected_mask = [[True, True, False, False]]

    direct = estimate_sparsity(sorting, recording, method="radius", radius_um=80, main_channel_indices=[0])
    np.testing.assert_array_equal(direct.mask, expected_mask)

    estimated = estimate_sparsity(
        sorting,
        recording,
        method="radius",
        radius_um=80,
        num_spikes_for_sparsity=len(spike_samples),
        n_jobs=1,
    )
    np.testing.assert_array_equal(estimated.mask, expected_mask)

    closest = estimate_sparsity(
        sorting,
        recording,
        method="closest_channels",
        num_channels=2,
        num_spikes_for_sparsity=len(spike_samples),
        n_jobs=1,
    )
    np.testing.assert_array_equal(closest.mask, expected_mask)


def test_estimate_sparsity():
    recording, sorting = get_dataset()
    num_units = sorting.unit_ids.size

    # small radius should give a very sparse = one channel per unit
    sparsity = estimate_sparsity(
        sorting,
        recording,
        num_spikes_for_sparsity=50,
        ms_before=1.0,
        ms_after=2.0,
        method="radius",
        radius_um=1.0,
        chunk_duration="1s",
        progress_bar=True,
        n_jobs=2,
    )
    # print(sparsity)
    assert np.array_equal(np.sum(sparsity.mask, axis=1), np.ones(num_units))

    # best_channel : the mask should exactly 3 channels per units
    sparsity = estimate_sparsity(
        sorting,
        recording,
        num_spikes_for_sparsity=50,
        ms_before=1.0,
        ms_after=2.0,
        method="best_channels",
        num_channels=3,
        chunk_duration="1s",
        progress_bar=True,
        n_jobs=1,
    )
    assert np.array_equal(np.sum(sparsity.mask, axis=1), np.ones(num_units) * 3)

    # closest_channels : the mask should exactly 3 channels per units
    sparsity = estimate_sparsity(
        sorting,
        recording,
        num_spikes_for_sparsity=50,
        ms_before=1.0,
        ms_after=2.0,
        method="closest_channels",
        num_channels=3,
        chunk_duration="1s",
        progress_bar=True,
        n_jobs=1,
    )
    assert np.array_equal(np.sum(sparsity.mask, axis=1), np.ones(num_units) * 3)

    # regression for #4126: closest_channels must work even when there are more units than channels
    recording_small, sorting_many_units = generate_ground_truth_recording(
        num_channels=4, num_units=6, durations=[10], seed=0
    )
    sparsity = estimate_sparsity(
        sorting_many_units,
        recording_small,
        num_spikes_for_sparsity=20,
        ms_before=1.0,
        ms_after=2.0,
        method="closest_channels",
        num_channels=2,
        chunk_duration="1s",
        progress_bar=True,
        n_jobs=1,
    )
    assert sparsity.mask.shape == (sorting_many_units.unit_ids.size, recording_small.channel_ids.size)
    assert np.array_equal(np.sum(sparsity.mask, axis=1), np.ones(sorting_many_units.unit_ids.size) * 2)

    # by_property
    sparsity = estimate_sparsity(
        sorting,
        recording,
        num_spikes_for_sparsity=50,
        ms_before=1.0,
        ms_after=2.0,
        method="by_property",
        by_property="group",
        progress_bar=True,
        n_jobs=1,
    )
    assert np.array_equal(np.sum(sparsity.mask, axis=1), np.ones(num_units) * 5)

    # amplitude
    sparsity = estimate_sparsity(
        sorting,
        recording,
        num_spikes_for_sparsity=50,
        ms_before=1.0,
        ms_after=2.0,
        method="amplitude",
        threshold=5,
        amplitude_mode="peak_to_peak",
        chunk_duration="1s",
        progress_bar=True,
        n_jobs=1,
    )

    # snr: fails without noise levels
    with pytest.raises(AssertionError):
        sparsity = estimate_sparsity(
            sorting,
            recording,
            num_spikes_for_sparsity=50,
            ms_before=1.0,
            ms_after=2.0,
            method="snr",
            threshold=5,
            chunk_duration="1s",
            progress_bar=True,
            n_jobs=1,
        )
    # snr: works with noise levels
    noise_levels = get_noise_levels(recording)
    sparsity = estimate_sparsity(
        sorting,
        recording,
        num_spikes_for_sparsity=50,
        ms_before=1.0,
        ms_after=2.0,
        method="snr",
        threshold=5,
        noise_levels=noise_levels,
        chunk_duration="1s",
        progress_bar=True,
        n_jobs=1,
    )


def test_compute_sparsity():
    recording, sorting = get_dataset()

    sorting_analyzer = create_sorting_analyzer(sorting=sorting, recording=recording, sparse=False, return_in_uV=True)

    # Check that we can still pass sparsity kwargs using the old signature (e.g. passing radius_um)
    with pytest.warns(FutureWarning):
        # radius_um is a sparsity kwarg
        _ = create_sorting_analyzer(sorting=sorting, recording=recording, radius_um=50)
    with pytest.warns(FutureWarning):
        # n_jobs is a job kwarg
        _ = create_sorting_analyzer(sorting=sorting, recording=recording, n_jobs=2)

    sorting_analyzer.compute("random_spikes")
    sorting_analyzer.compute(
        "waveforms",
    )
    sorting_analyzer.compute("templates")
    sorting_analyzer.compute("noise_levels")
    # this is needed for method="energy"

    # using object SortingAnalyzer
    _ = compute_sparsity(sorting_analyzer, method="best_channels", num_channels=2)
    _ = compute_sparsity(sorting_analyzer, method="radius", radius_um=50.0)
    _ = compute_sparsity(sorting_analyzer, method="closest_channels", num_channels=2)
    _ = compute_sparsity(sorting_analyzer, method="snr", threshold=5)
    _ = compute_sparsity(sorting_analyzer, method="amplitude", threshold=5)
    _ = compute_sparsity(sorting_analyzer, method="energy", threshold=5)
    _ = compute_sparsity(sorting_analyzer, method="by_property", by_property="group")

    # using object Templates
    templates = sorting_analyzer.get_extension("templates").get_data(outputs="Templates")
    noise_levels = sorting_analyzer.get_extension("noise_levels").get_data()
    _ = compute_sparsity(templates, method="best_channels", num_channels=2, peak_sign="neg", amplitude_mode="extremum")
    _ = compute_sparsity(templates, method="radius", radius_um=50.0, peak_sign="both", amplitude_mode="peak_to_peak")
    _ = compute_sparsity(
        templates, method="snr", noise_levels=noise_levels, threshold=5, peak_sign="neg", amplitude_mode="extremum"
    )
    _ = compute_sparsity(templates, method="amplitude", threshold=5, peak_sign="neg", amplitude_mode="peak_to_peak")
    _ = compute_sparsity(
        templates, method="closest_channels", num_channels=2, peak_sign="neg", amplitude_mode="extremum"
    )


@pytest.mark.parametrize("method, threshold", [("amplitude", 40.0), ("snr", 5.0)])
def test_estimate_sparsity_scaled_recording(method, threshold):
    # the same signal in uV must give the same sparsity for any gain and offset
    recording, sorting = generate_ground_truth_recording(durations=[10.0], num_channels=16, num_units=5, seed=0)
    masks = []
    for gain, offset in ((1.0, 0.0), (0.2, 50.0)):
        traces = (recording.get_traces() - offset) / gain
        scaled_recording = NumpyRecording([traces], recording.sampling_frequency)
        scaled_recording.set_probe(recording.get_probe())
        scaled_recording.set_channel_gains(gain)
        scaled_recording.set_channel_offsets(offset)
        noise_levels = get_noise_levels(scaled_recording, random_slices_kwargs=dict(seed=0))
        sparsity = estimate_sparsity(
            sorting, scaled_recording, method=method, threshold=threshold, noise_levels=noise_levels
        )
        masks.append(sparsity.mask)
    assert 0 < masks[0].sum() < masks[0].size
    assert np.array_equal(masks[0], masks[1])


def test_estimate_sparsity_with_probegroup_overlapping():
    """
    Simple test to check that estimate_sparsity does not fail when channel
    locations are not unique across probegroup
    """
    recording, sorting = get_dataset()
    num_half_channels = recording.get_num_channels() // 2
    probegroup = pi.ProbeGroup()
    probegroup.add_probe(pi.generate_linear_probe(num_half_channels, 20.0))
    probegroup.add_probe(pi.generate_linear_probe(num_half_channels, 20.0))
    probegroup.set_global_device_channel_indices(np.arange(recording.get_num_channels()))

    recording.set_probegroup(probegroup, check_overlap=False)

    locations = recording.get_channel_locations()
    assert len(locations) != len(set(map(tuple, locations)))
    # This tests that the estimate sparsity is not failing even if channel locations are not unique
    sparsity = estimate_sparsity(
        sorting,
        recording,
    )
    assert isinstance(sparsity, ChannelSparsity)


if __name__ == "__main__":
    # test_ChannelSparsity()
    # test_estimate_sparsity()
    test_compute_sparsity()
