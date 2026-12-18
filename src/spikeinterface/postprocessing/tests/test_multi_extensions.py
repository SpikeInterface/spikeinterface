import pytest

import numpy as np

from spikeinterface import (
    create_sorting_analyzer,
    load_sorting_analyzer,
    generate_ground_truth_recording,
    set_global_job_kwargs,
    get_template_amplitude_on_main_channel,
)
from spikeinterface.core.generate import inject_some_split_units
from spikeinterface.core.core_tools import slice_rows

# even if this is in postprocessing, we make an extension for quality metrics
extension_dict = {
    "noise_levels": dict(force_recompute=True),
    "random_spikes": dict(),
    "waveforms": dict(),
    "templates": dict(),
    "principal_components": dict(),
    "spike_amplitudes": dict(),
    "template_similarity": dict(),
    "correlograms": dict(),
    "acgs_3d": dict(),
    "isi_histograms": dict(),
    "amplitude_scalings": dict(handle_collisions=False),  # otherwise hard mode could fail due to dropped spikes
    "spike_locations": dict(method="center_of_mass"),  # trick to avoid UserWarning
    "unit_locations": dict(),
    "template_metrics": dict(),
    "quality_metrics": dict(metric_names=["firing_rate", "isi_violation", "snr"]),
    # NOTE: valid_unit_periods are note tested because of the complexity of its data structure
}
extension_data_type = {
    "noise_levels": None,
    "templates": "unit",
    "isi_histograms": "unit",
    "unit_locations": "unit",
    "spike_amplitudes": "spike",
    "amplitude_scalings": "spike",
    "spike_locations": "spike",
    "quality_metrics": "pandas",
    "template_metrics": "pandas",
    "correlograms": "matrix",
    "acgs_3d": "unit",
    "template_similarity": "matrix",
    "principal_components": "random",
    "waveforms": "random",
    "random_spikes": "random_spikes",
}
data_with_miltiple_returns = ["isi_histograms", "correlograms", "acgs_3d"]
# due to incremental PCA, hard computation could result in different results for PCA
# the model is differents always
random_computation = ["principal_components"]
# for some extensions (templates, amplitude_scalings), since the templates slightly change for merges/splits
# we allow a relative tolerance
# (amplitud_scalings are the moste sensitive!)
extensions_with_rel_tolerance_merge = {
    "amplitude_scalings": 1e-1,
    "templates": 1e-3,
    "template_similarity": 1e-3,
    "unit_locations": 1e-1,
    "template_metrics": 0.2,  # some metrics are very sensitive to template changes, so we put a large tolerance
    "quality_metrics": 1e-2,
}
extensions_with_rel_tolerance_splits = {
    "amplitude_scalings": 1e-1,
}


def get_dataset_to_merge(cache_folder):
    # generate a dataset with some split units to minimize merge errors
    recording, sorting = generate_ground_truth_recording(
        durations=[30.0],
        sampling_frequency=16000.0,
        num_channels=10,
        num_units=10,
        generate_sorting_kwargs=dict(firing_rates=10.0, refractory_period_ms=4.0),
        noise_kwargs=dict(noise_levels=5.0, strategy="tile_pregenerated"),
        generate_unit_locations_kwargs=dict(margin_um=10.0, minimum_z=2.0, maximum_z=15.0, minimum_distance=20),
        seed=2205,
    )
    recording = recording.save(folder=cache_folder / "recording_merge")

    # since templates are going to be averaged and this might be a problem for amplitude scaling
    # we select the 3 units with the largest templates to split
    analyzer_raw = create_sorting_analyzer(sorting, recording, format="memory", sparse=False)
    analyzer_raw.compute(["random_spikes", "templates"])
    # select 3 largest templates to split
    sort_by_amp = np.argsort(get_template_amplitude_on_main_channel(analyzer_raw, with_dict=False))[::-1]
    split_ids = sorting.unit_ids[sort_by_amp][:3]

    sorting_with_splits, split_unit_ids = inject_some_split_units(
        sorting, num_split=3, split_ids=split_ids, output_ids=True, seed=0
    )
    return recording, sorting_with_splits, split_unit_ids


def get_dataset_to_split(cache_folder):
    # generate a dataset and return large unit to split to minimize split errors
    recording, sorting = generate_ground_truth_recording(
        durations=[30.0],
        sampling_frequency=16000.0,
        num_channels=10,
        num_units=10,
        generate_sorting_kwargs=dict(firing_rates=10.0, refractory_period_ms=4.0),
        noise_kwargs=dict(noise_levels=5.0, strategy="tile_pregenerated"),
        seed=2205,
    )
    recording = recording.save(folder=cache_folder / "recording_split")

    # since templates are going to be averaged and this might be a problem for amplitude scaling
    # we select the 3 units with the largest templates to split
    analyzer_raw = create_sorting_analyzer(sorting, recording, format="memory", sparse=False)
    analyzer_raw.compute(["random_spikes", "templates"])
    # select 3 largest templates to split
    sort_by_amp = np.argsort(get_template_amplitude_on_main_channel(analyzer_raw, with_dict=False))[::-1]
    large_units = sorting.unit_ids[sort_by_amp][:2]

    return recording, sorting, large_units


@pytest.fixture(scope="module")
def dataset_to_merge(create_cache_folder):
    return get_dataset_to_merge(create_cache_folder)


@pytest.fixture(scope="module")
def dataset_to_split(create_cache_folder):
    return get_dataset_to_split(create_cache_folder)


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("format", ["memory", "binary_folder", "zarr"])
def test_SortingAnalyzer_merge_all_extensions(dataset_to_merge, lazy, sparse, format, tmp_path):
    if format == "memory" and lazy:
        pytest.skip("lazy has no effect for format='memory' (nothing on disk to load lazily)")

    set_global_job_kwargs(n_jobs=1)

    _ = np.random.default_rng(seed=2308)

    recording, sorting, other_ids = dataset_to_merge

    sorting_analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=sparse)
    extension_dict_merge = extension_dict.copy()

    # we apply the merges according to the artificial splits
    # shuffle merges to test fancy indexing
    merges = [list(np.random.permutation(v)) for v in other_ids.values()]
    split_unit_ids = np.ravel(merges)
    unmerged_unit_ids = sorting_analyzer.unit_ids[~np.isin(sorting_analyzer.unit_ids, split_unit_ids)]

    sorting_analyzer.compute(extension_dict_merge, n_jobs=1)

    if format != "memory":
        analyzer_folder_name = f"sorting_analyzer_{sparse}_{lazy}"
        if format == "zarr":
            analyzer_folder_name += ".zarr"
        sorting_analyzer.save_as(folder=tmp_path / analyzer_folder_name, format=format)
        sorting_analyzer = load_sorting_analyzer(tmp_path / analyzer_folder_name, format=format, lazy=lazy)

    analyzer_merged_hard = sorting_analyzer.merge_units(
        merge_unit_groups=merges, censor_ms=2, merging_mode="hard", n_jobs=1
    )

    analyzer_merged_soft = sorting_analyzer.merge_units(
        merge_unit_groups=merges, censor_ms=2, merging_mode="soft", sparsity_overlap=0.0, n_jobs=1
    )

    np.testing.assert_array_equal(analyzer_merged_hard.unit_ids, analyzer_merged_soft.unit_ids)
    new_unit_ids = list(
        np.arange(max(split_unit_ids.astype(int)) + 1, max(split_unit_ids.astype(int)) + 1 + len(merges))
    )
    new_unit_ids = [str(unit_id) for unit_id in new_unit_ids]

    assert set(analyzer_merged_hard.unit_ids) == set(list(unmerged_unit_ids) + new_unit_ids)

    for ext in extension_dict:
        # 1. check that data are exactly the same for unchanged units between hard/soft/original
        data_original = sorting_analyzer.get_extension(ext).get_data()
        data_hard = analyzer_merged_hard.get_extension(ext).get_data()
        data_soft = analyzer_merged_soft.get_extension(ext).get_data()

        if ext in data_with_miltiple_returns:
            data_original = data_original[0]
            data_hard = data_hard[0]
            data_soft = data_soft[0]
        data_original_unmerged = get_extension_data_for_units(
            sorting_analyzer, data_original, unmerged_unit_ids, extension_data_type[ext]
        )
        data_hard_unmerged = get_extension_data_for_units(
            analyzer_merged_hard, data_hard, unmerged_unit_ids, extension_data_type[ext]
        )
        data_soft_unmerged = get_extension_data_for_units(
            analyzer_merged_soft, data_soft, unmerged_unit_ids, extension_data_type[ext]
        )

        np.testing.assert_array_equal(data_original_unmerged, data_soft_unmerged)

        if ext not in random_computation:
            # unmerged units should be unchanged by a hard recompute; allow a tiny tolerance for
            # floating point summation-order noise (e.g. different chunking/parallelization),
            # not to be confused with a real discrepancy
            if extension_data_type[ext] == "pandas":
                original_for_hard_check = data_original_unmerged.dropna().to_numpy().astype("float")
                hard_for_hard_check = data_hard_unmerged.dropna().to_numpy().astype("float")
            else:
                original_for_hard_check = data_original_unmerged
                hard_for_hard_check = data_hard_unmerged
            if original_for_hard_check.dtype.kind in ["U", "S", "O"]:
                assert np.array_equal(original_for_hard_check, hard_for_hard_check)
            elif original_for_hard_check.dtype.fields is None:
                np.testing.assert_allclose(original_for_hard_check, hard_for_hard_check, rtol=1e-8, atol=1e-8)
            else:
                for f in original_for_hard_check.dtype.fields:
                    np.testing.assert_allclose(original_for_hard_check[f], hard_for_hard_check[f], rtol=1e-8, atol=1e-8)
        else:
            print(f"Skipping hard test for {ext} due to randomness in computation")

        # 2. check that soft/hard data are similar for merged units
        data_hard_merged = get_extension_data_for_units(
            analyzer_merged_hard, data_hard, new_unit_ids, extension_data_type[ext]
        )
        data_soft_merged = get_extension_data_for_units(
            analyzer_merged_soft, data_soft, new_unit_ids, extension_data_type[ext]
        )

        if ext not in random_computation:
            if ext in extensions_with_rel_tolerance_merge:
                rtol = extensions_with_rel_tolerance_merge[ext]
            else:
                rtol = 0
            if extension_data_type[ext] == "pandas":
                data_hard = data_hard_merged.dropna().to_numpy().astype("float")
                data_soft = data_soft_merged.dropna().to_numpy().astype("float")
            elif extension_data_type[ext] == "list[dict]":
                # just test first segment
                data_soft = data_soft_merged[0]
                data_hard = data_hard_merged[0]
            else:
                data_hard = data_hard_merged
                data_soft = data_soft_merged
            if data_soft.dtype.kind in ["U", "S"]:
                assert np.all(data_hard == data_soft)
            elif data_hard.dtype.fields is None:
                if not np.allclose(data_hard, data_soft, rtol=rtol):
                    max_error = np.max(np.abs(data_hard - data_soft))
                    raise Exception(f"Failed for {ext} - max error {max_error}")
            else:
                for f in data_hard.dtype.fields:
                    if not np.allclose(data_hard[f], data_soft[f], rtol=rtol):
                        max_error = np.max(np.abs(data_hard[f] - data_soft[f]))
                        raise Exception(f"Failed for {ext} - field {f} - max error {max_error}")


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("format", ["memory", "binary_folder", "zarr"])
def test_SortingAnalyzer_split_all_extensions(dataset_to_split, lazy, sparse, format, tmp_path):
    if format == "memory" and lazy:
        pytest.skip("lazy has no effect for format='memory' (nothing on disk to load lazily)")
    set_global_job_kwargs(n_jobs=1)

    recording, sorting, units_to_split = dataset_to_split

    sorting_analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=sparse, lazy=lazy)
    extension_dict_split = extension_dict.copy()
    sorting_analyzer.compute(extension_dict, n_jobs=1)

    if format != "memory":
        analyzer_folder_name = f"sorting_analyzer_{sparse}_{lazy}"
        if format == "zarr":
            analyzer_folder_name += ".zarr"
        sorting_analyzer.save_as(folder=tmp_path / analyzer_folder_name, format=format)
        sorting_analyzer = load_sorting_analyzer(tmp_path / analyzer_folder_name, format=format, lazy=lazy)

    # we randomly apply splits (at half of spiketrain)
    num_spikes = sorting.count_num_spikes_per_unit()

    unsplit_unit_ids = sorting_analyzer.unit_ids[~np.isin(sorting_analyzer.unit_ids, units_to_split)]
    splits = {}
    for unit in units_to_split:
        splits[unit] = [np.arange(num_spikes[unit] // 2), np.arange(num_spikes[unit] // 2, num_spikes[unit])]

    analyzer_split, split_unit_ids = sorting_analyzer.split_units(split_units=splits, return_new_unit_ids=True)
    split_unit_ids = list(np.concatenate(split_unit_ids))

    # also do a full recopute
    analyzer_hard = create_sorting_analyzer(analyzer_split.sorting, recording, format="memory", sparse=sparse)
    # we propagate random spikes to avoid random spikes to be recomputed
    extension_dict_ = extension_dict_split.copy()
    extension_dict_.pop("random_spikes")
    analyzer_hard.extensions["random_spikes"] = analyzer_split.extensions["random_spikes"]
    # noise_levels' random slice sampling is seeded: reuse the exact same seed so a fresh
    # recompute matches the original instead of sampling a different (but similarly valid) subset
    extension_dict_["noise_levels"] = dict(sorting_analyzer.get_extension("noise_levels").params)
    analyzer_hard.compute(extension_dict_, n_jobs=1)

    for ext in extension_dict:
        # 1. check that data are exactly the same for unchanged units between original/split
        data_original = sorting_analyzer.get_extension(ext).get_data()
        data_split = analyzer_split.get_extension(ext).get_data()
        data_recompute = analyzer_hard.get_extension(ext).get_data()

        if ext in data_with_miltiple_returns:
            data_original = data_original[0]
            data_split = data_split[0]
            data_recompute = data_recompute[0]
        data_original_unsplit = get_extension_data_for_units(
            sorting_analyzer, data_original, unsplit_unit_ids, extension_data_type[ext]
        )
        data_split_unsplit = get_extension_data_for_units(
            analyzer_split, data_split, unsplit_unit_ids, extension_data_type[ext]
        )

        np.testing.assert_array_equal(data_original_unsplit, data_split_unsplit)

        # 2. check that split data are the same for extension split and recompute
        data_split_soft = get_extension_data_for_units(
            analyzer_split, data_split, split_unit_ids, extension_data_type[ext]
        )
        data_split_hard = get_extension_data_for_units(
            analyzer_hard, data_recompute, split_unit_ids, extension_data_type[ext]
        )
        if ext not in random_computation:
            if ext in extensions_with_rel_tolerance_splits:
                rtol = extensions_with_rel_tolerance_splits[ext]
            else:
                rtol = 0
            if extension_data_type[ext] == "pandas":
                data_soft = data_split_soft.dropna().to_numpy().astype("float")
                data_hard = data_split_hard.dropna().to_numpy().astype("float")
            else:
                data_soft = data_split_soft
                data_hard = data_split_hard
            if data_soft.dtype.kind in ["U", "S"]:
                assert np.all(data_hard == data_soft)
            elif data_soft.dtype.fields is None:
                if not np.allclose(data_hard, data_soft, rtol=rtol):
                    max_error = np.max(np.abs(data_hard - data_soft))
                    raise Exception(f"Failed for {ext} - max error {max_error}")
            else:
                for f in data_hard.dtype.fields:
                    if not np.allclose(data_hard[f], data_soft[f], rtol=rtol):
                        max_error = np.max(np.abs(data_hard[f] - data_soft[f]))
                        raise Exception(f"Failed for {ext} - field {f} - max error {max_error}")


def get_extension_data_for_units(sorting_analyzer, data, unit_ids, ext_data_type):
    unit_indices = sorting_analyzer.sorting.ids_to_indices(unit_ids)
    spike_vector = sorting_analyzer.sorting.to_spike_vector()
    if ext_data_type is None:
        return data
    elif ext_data_type == "random_spikes":
        random_spikes = spike_vector[data]
        unit_mask = np.isin(random_spikes["unit_index"], unit_indices)
        # since merging could scramble unit ids and drop spikes, we need to get the original unit ids
        return sorting_analyzer.unit_ids[random_spikes[unit_mask]["unit_index"]]
    elif ext_data_type == "random":
        random_indices = sorting_analyzer.get_extension("random_spikes").get_data()
        unit_mask = np.isin(spike_vector[random_indices]["unit_index"], unit_indices)
        return slice_rows(data, unit_mask)
    elif ext_data_type == "matrix":
        return slice_rows(data, unit_indices)[:, unit_indices]
    elif ext_data_type == "unit":
        return slice_rows(data, unit_indices)
    elif ext_data_type == "spike":
        unit_mask = np.isin(spike_vector["unit_index"], unit_indices)
        return slice_rows(data, unit_mask)
    elif ext_data_type == "pandas":
        return data.loc[unit_ids].dropna()


@pytest.mark.parametrize("format", ["memory", "binary_folder", "zarr"])
def test_spike_vector_extensions_with_no_unit(format, tmp_path):
    recording, sorting = generate_ground_truth_recording(durations=[5.0, 3.0], num_units=3, num_channels=8)
    folder = None if format == "memory" else tmp_path / "analyzer"
    analyzer = create_sorting_analyzer(sorting.select_units([]), recording, format=format, folder=folder)
    analyzer.compute(["random_spikes", "noise_levels", "templates"])

    # these used to fail when there were no spikes
    extensions = ["spike_amplitudes", "spike_locations", "amplitude_scalings"]
    analyzer.compute(extensions)
    if folder is not None:
        analyzer = load_sorting_analyzer(analyzer.folder)
    for extension in extensions:
        assert analyzer.get_extension(extension).get_data().shape == (0,)


if __name__ == "__main__":
    dataset = get_dataset_to_merge()
    test_SortingAnalyzer_merge_all_extensions(dataset, False)
