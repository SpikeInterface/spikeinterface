import pytest
from pathlib import Path
import warnings
import numpy as np

import shutil

from spikeinterface.core import (
    generate_ground_truth_recording,
    generate_recording,
    NumpySorting,
    create_sorting_analyzer,
    load_sorting_analyzer,
    get_available_analyzer_extensions,
    get_default_analyzer_extension_params,
    get_default_zarr_compressor,
)
from spikeinterface.core.sortinganalyzer import (
    register_result_extension,
    AnalyzerExtension,
    _sort_extensions_by_dependency,
)
from spikeinterface.core.zarr_tools import check_compressors_match
from spikeinterface.core.analyzer_extension_core import BaseSpikeVectorExtension
from spikeinterface.core.base import minimum_spike_dtype

# to test basespikevectorextension with node pipeline
from spikeinterface.core.node_pipeline import SpikeRetriever
from spikeinterface.core.tests.test_node_pipeline import AmplitudeExtractionNode

# Ignore Zarr consolidated metadata warning
warnings.filterwarnings(
    "ignore",
    message="Consolidated metadata is currently not part",
    category=UserWarning,
)


analyzer_formats = ("memory", "binary_folder", "zarr")


def get_dataset():
    recording, sorting = generate_ground_truth_recording(
        durations=[30.0],
        sampling_frequency=16000.0,
        num_channels=10,
        num_units=5,
        generate_sorting_kwargs=dict(firing_rates=10.0, refractory_period_ms=4.0),
        noise_kwargs=dict(noise_levels=5.0, strategy="tile_pregenerated"),
        seed=2205,
    )

    return recording, sorting


@pytest.fixture(scope="module")
def dataset():
    return get_dataset()


def test_SortingAnalyzer_memory(tmp_path, dataset):
    recording, sorting = dataset

    # The sorting contain already main_channel_ids
    sorting_analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=False, sparsity=None)
    _check_sorting_analyzers(sorting_analyzer, sorting, cache_folder=tmp_path)

    main_channel_ids = sorting.get_property("main_channel_id")
    main_channel_indices = recording.ids_to_indices(main_channel_ids)

    assert np.array_equal(sorting_analyzer.get_main_channels(), main_channel_indices)

    sorting_analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=False, sparsity=None)
    _check_sorting_analyzers(sorting_analyzer, sorting, cache_folder=tmp_path)

    sorting_analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=True, sparsity=None)
    _check_sorting_analyzers(sorting_analyzer, sorting, cache_folder=tmp_path)

    sorting_analyzer = create_sorting_analyzer(
        sorting, recording, format="memory", sparse=False, return_in_uV=True, sparsity=None
    )
    assert sorting_analyzer.return_in_uV
    _check_sorting_analyzers(sorting_analyzer, sorting, cache_folder=tmp_path)

    sorting_analyzer = create_sorting_analyzer(
        sorting, recording, format="memory", sparse=False, return_in_uV=False, sparsity=None
    )
    assert not sorting_analyzer.return_in_uV

    # test set_sorting_property
    sorting_analyzer.set_sorting_property(key="quality", values=["good"] * len(sorting_analyzer.unit_ids))
    sorting_analyzer.set_sorting_property(key="number", values=np.arange(len(sorting_analyzer.unit_ids)))
    assert "quality" in sorting_analyzer.sorting.get_property_keys()
    assert "number" in sorting_analyzer.sorting.get_property_keys()

    sorting_analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=False, sparsity=None)
    _check_sorting_analyzers(sorting_analyzer, sorting, cache_folder=tmp_path)

    # Create when main_channel_indices is not given : this is estimated
    sorting2 = sorting.clone()
    sorting2._properties.pop("main_channel_id")
    sorting_analyzer = create_sorting_analyzer(sorting2, recording, format="memory", sparse=False, sparsity=None)
    _check_sorting_analyzers(sorting_analyzer, sorting2, cache_folder=tmp_path)


@pytest.mark.parametrize("format", ["binary_folder", "zarr"])
def test_provenance_saved(tmp_path, dataset, format):
    recording, sorting = dataset
    recording = recording.save(folder=tmp_path / "recording_binary")
    sorting = sorting.save(folder=tmp_path / "sorting_npz")
    folder = tmp_path / f"analyzer_{format}" if format == "binary_folder" else tmp_path / "analyzer.zarr"
    create_sorting_analyzer(sorting, recording, format=format, folder=folder, sparse=False)

    loaded = load_sorting_analyzer(folder)
    assert loaded.has_recording()
    assert np.array_equal(loaded.recording.channel_ids, recording.channel_ids)
    assert np.array_equal(loaded.recording.get_traces(end_frame=100), recording.get_traces(end_frame=100))

    sorting_provenance = loaded.get_sorting_provenance()
    assert sorting_provenance is not None
    assert np.array_equal(sorting_provenance.unit_ids, sorting.unit_ids)
    for unit_id in sorting.unit_ids:
        assert np.array_equal(sorting_provenance.get_unit_spike_train(unit_id), sorting.get_unit_spike_train(unit_id))


def test_SortingAnalyzer_binary_folder(tmp_path, dataset):
    recording, sorting = dataset
    recording = recording.save(folder=tmp_path / "recording_binary")

    folder = tmp_path / "test_SortingAnalyzer_binary_folder"
    if folder.exists():
        shutil.rmtree(folder)

    sorting_analyzer = create_sorting_analyzer(
        sorting, recording, format="binary_folder", folder=folder, sparse=False, sparsity=None
    )

    sorting_analyzer.compute(["random_spikes", "templates"])
    sorting_analyzer = load_sorting_analyzer(folder, format="auto")
    _check_sorting_analyzers(sorting_analyzer, sorting, cache_folder=tmp_path)

    # test select_units see https://github.com/SpikeInterface/spikeinterface/issues/3041
    # this bug requires that we have an info.json file so we calculate templates above
    select_units_sorting_analyer = sorting_analyzer.select_units(unit_ids=["1"])
    assert len(select_units_sorting_analyer.unit_ids) == 1

    folder = tmp_path / "test_SortingAnalyzer_binary_folder"
    if folder.exists():
        shutil.rmtree(folder)

    sorting_analyzer = create_sorting_analyzer(
        sorting,
        recording,
        format="binary_folder",
        folder=folder,
        sparse=False,
        sparsity=None,
        return_in_uV=False,
    )
    assert not sorting_analyzer.return_in_uV
    _check_sorting_analyzers(sorting_analyzer, sorting, cache_folder=tmp_path)

    # test set_sorting_property
    sorting_analyzer.set_sorting_property(key="quality", values=["good"] * len(sorting_analyzer.unit_ids))
    sorting_analyzer.set_sorting_property(key="number", values=np.arange(len(sorting_analyzer.unit_ids)))
    assert "quality" in sorting_analyzer.sorting.get_property_keys()
    assert "number" in sorting_analyzer.sorting.get_property_keys()
    sorting_analyzer_reloded = load_sorting_analyzer(folder, format="auto")
    assert "quality" in sorting_analyzer_reloded.sorting.get_property_keys()
    assert "number" in sorting_analyzer_reloded.sorting.get_property_keys()


def test_SortingAnalyzer_zarr(tmp_path, dataset):
    recording, sorting = dataset
    recording = recording.save(folder=tmp_path / "recording_zarr")

    # make recording JSON serializable
    recording = recording.save(folder=tmp_path / "recording_for_zarr", overwrite=True)

    folder = tmp_path / "test_SortingAnalyzer_zarr.zarr"

    default_compressor = get_default_zarr_compressor()
    sorting_analyzer = create_sorting_analyzer(
        sorting, recording, format="zarr", folder=folder, sparse=False, sparsity=None, overwrite=True
    )
    sorting_analyzer.compute(["random_spikes", "templates"])
    sorting_analyzer = load_sorting_analyzer(folder, format="auto")
    _check_sorting_analyzers(sorting_analyzer, sorting, cache_folder=tmp_path)

    # check that compression is applied
    check_compressors_match(
        default_compressor,
        sorting_analyzer._get_zarr_root()["extensions"]["random_spikes"]["random_spikes_indices"].compressors[0],
    )
    check_compressors_match(
        default_compressor, sorting_analyzer._get_zarr_root()["extensions"]["templates"]["average"].compressors[0]
    )

    # test select_units see https://github.com/SpikeInterface/spikeinterface/issues/3041
    # this bug requires that we have an info.json file so we calculate templates above
    select_units_sorting_analyer = sorting_analyzer.select_units(unit_ids=["1"])
    assert len(select_units_sorting_analyer.unit_ids) == 1
    remove_units_sorting_analyer = sorting_analyzer.remove_units(remove_unit_ids=["1"])
    assert len(remove_units_sorting_analyer.unit_ids) == len(sorting_analyzer.unit_ids) - 1
    assert 1 not in remove_units_sorting_analyer.unit_ids

    # test no compression
    sorting_analyzer_no_compression = create_sorting_analyzer(
        sorting,
        recording,
        format="zarr",
        folder=folder,
        sparse=False,
        sparsity=None,
        return_in_uV=False,
        overwrite=True,
        backend_options={"saving_options": {"compressors": None}},
    )
    sorting_analyzer_no_compression.compute(["random_spikes", "templates"])
    assert (
        len(
            sorting_analyzer_no_compression._get_zarr_root()["extensions"]["random_spikes"][
                "random_spikes_indices"
            ].compressors
        )
        == 0
    )
    assert len(sorting_analyzer_no_compression._get_zarr_root()["extensions"]["templates"]["average"].compressors) == 0

    # test a different compressor
    from zarr.codecs import LZMA

    lzma_compressor = LZMA()
    folder = tmp_path / "test_SortingAnalyzer_zarr_lzma.zarr"
    sorting_analyzer_lzma = sorting_analyzer_no_compression.save_as(
        format="zarr", folder=folder, backend_options={"saving_options": {"compressors": lzma_compressor}}
    )
    check_compressors_match(
        lzma_compressor,
        sorting_analyzer_lzma._get_zarr_root()["extensions"]["random_spikes"]["random_spikes_indices"].compressors[0],
    )
    check_compressors_match(
        lzma_compressor, sorting_analyzer_lzma._get_zarr_root()["extensions"]["templates"]["average"].compressors[0]
    )

    # test set_sorting_property
    sorting_analyzer.set_sorting_property(key="quality", values=["good"] * len(sorting_analyzer.unit_ids))
    sorting_analyzer.set_sorting_property(key="number", values=np.arange(len(sorting_analyzer.unit_ids)))
    assert "quality" in sorting_analyzer.sorting.get_property_keys()
    assert "number" in sorting_analyzer.sorting.get_property_keys()
    sorting_analyzer_reloded = load_sorting_analyzer(sorting_analyzer.folder, format="auto")
    assert "quality" in sorting_analyzer_reloded.sorting.get_property_keys()
    assert "number" in sorting_analyzer_reloded.sorting.get_property_keys()


def test_create_by_dict():
    """
    Generates a recording and sorting which are split into dicts and fed to create_sorting_analyzer.
    Interally, this aggregates the dicts of recordings and sortings. This test checks that the
    unit structure is maintained from the dicts to the analyzer. Then checks that the function
    fails if the dict keys are different for the recordings and the sortings.

    Note, in this tests sparse is False because units are randomlly assign to differents of the
    recording and they can have no channels
    """

    rec, sort = generate_ground_truth_recording(num_channels=6, seed=2205)

    rec.set_property(key="group", values=[1, 2, 1, 1, 2, 2])
    sort.set_property(key="group", values=[2, 2, 2, 1, 2, 2, 2, 1, 2, 1])

    unit_ids = sort.unit_ids
    split_sort = sort.split_by("group")
    split_rec = rec.split_by("group")
    analyzer = create_sorting_analyzer(split_sort, split_rec, sparse=False)
    analyzer_unit_ids = analyzer.unit_ids

    assert set(analyzer.unit_ids) == set(sort.unit_ids)
    assert np.all(analyzer_unit_ids[analyzer.get_sorting_property("group") == 1] == split_sort[1].unit_ids)
    assert np.all(analyzer_unit_ids[analyzer.get_sorting_property("group") == 2] == split_sort[2].unit_ids)

    assert np.all(sort.get_unit_spike_train(unit_id="5") == analyzer.sorting.get_unit_spike_train(unit_id="5"))

    # make a dict of sortings with keys which don't match the recordings keys
    split_sort_bad_keys = {
        bad_key: sort.select_units(unit_ids=unit_ids[sort.get_property("group") == key])
        for bad_key, key in zip([3, 4], [1, 2])
    }

    with pytest.raises(ValueError):
        analyzer = create_sorting_analyzer(split_sort_bad_keys, rec.split_by("group"), sparse=False)

    # make a dict of sortings, in a different order than the recording. This should
    # still work
    split_sort_different_order = {
        2: sort.select_units(unit_ids=unit_ids[sort.get_property("group") == 2]),
        1: sort.select_units(unit_ids=unit_ids[sort.get_property("group") == 1]),
    }
    combined_analyzer = create_sorting_analyzer(split_sort_different_order, rec.split_by("group"), sparse=False)
    assert np.all(sort.get_unit_spike_train(unit_id="5") == combined_analyzer.sorting.get_unit_spike_train(unit_id="5"))

    # test with sparsity
    analyzer_with_sparsity = create_sorting_analyzer(split_sort, split_rec, sparse=True)
    assert analyzer_with_sparsity.sparsity is not None
    # check that the main channel indices are correct
    main_channel_indices = analyzer_with_sparsity.get_main_channels(outputs="index")
    sparsity_mask = analyzer_with_sparsity.sparsity.mask
    # check that sparsity mask is false on channels from other groups
    unit_groups = analyzer_with_sparsity.get_sorting_property("aggregation_key")
    recording_groups = analyzer_with_sparsity.recording.get_property("aggregation_key")
    for i, main_channel_index in enumerate(main_channel_indices):
        group = unit_groups[i]
        other_group_channel_indices = np.flatnonzero(recording_groups != group)
        assert not np.any(sparsity_mask[i][other_group_channel_indices])
        assert sparsity_mask[i, main_channel_index]

    # test split aggregated
    analyzers_split = analyzer_with_sparsity.split_by()
    for group, analyzer in analyzers_split.items():
        assert np.all(analyzer.get_sorting_property("aggregation_key") == group)
        assert np.all(analyzer.recording.get_property("aggregation_key") == group)


def test_load_without_runtime_info(tmp_path, dataset):
    import zarr

    recording, sorting = dataset

    folder = tmp_path / "test_SortingAnalyzer_run_info"

    extensions = ["random_spikes", "templates"]
    # binary_folder
    sorting_analyzer = create_sorting_analyzer(
        sorting, recording, format="binary_folder", folder=folder, sparse=False, sparsity=None
    )
    sorting_analyzer.compute(extensions)
    # remove run_info.json to mimic a previous version of spikeinterface
    for ext in extensions:
        (folder / "extensions" / ext / "run_info.json").unlink()
    # should raise a warning for missing run_info
    with pytest.warns(UserWarning):
        sorting_analyzer = load_sorting_analyzer(folder, format="auto")

    # zarr
    folder = tmp_path / "test_SortingAnalyzer_run_info.zarr"
    sorting_analyzer = create_sorting_analyzer(
        sorting, recording, format="zarr", folder=folder, sparse=False, sparsity=None
    )
    sorting_analyzer.compute(extensions)
    # remove run_info from attrs to mimic a previous version of spikeinterface
    root = sorting_analyzer._get_zarr_root(mode="r+")
    for ext in extensions:
        del root["extensions"][ext].attrs["run_info"]
        zarr.consolidate_metadata(root.store)
    # should raise a warning for missing run_info
    with pytest.warns(UserWarning):
        sorting_analyzer = load_sorting_analyzer(folder, format="auto")


def test_SortingAnalyzer_tmp_recording(dataset):
    recording, sorting = dataset
    recording_cached = recording.save(format="memory")

    sorting_analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=False, sparsity=None)
    sorting_analyzer.set_temporary_recording(recording_cached)
    assert sorting_analyzer.has_temporary_recording()
    # check that saving as uses the original recording
    sorting_analyzer_saved = sorting_analyzer.save_as(format="memory")
    assert sorting_analyzer_saved.has_recording()
    assert not sorting_analyzer_saved.has_temporary_recording()
    assert isinstance(sorting_analyzer_saved.recording, type(recording))

    recording_sliced = recording.select_channels(recording.channel_ids[:-1])

    # wrong channels
    with pytest.raises(ValueError):
        sorting_analyzer.set_temporary_recording(recording_sliced)


def test_SortingAnalyzer_interleaved_probegroup(dataset):
    from probeinterface import generate_linear_probe, ProbeGroup

    recording, sorting = dataset
    num_channels = recording.get_num_channels()
    probe1 = generate_linear_probe(num_elec=num_channels // 2, ypitch=20.0)
    probe2 = probe1.copy()
    probe2.move([100.0, 100.0])

    probegroup = ProbeGroup()
    probegroup.add_probe(probe1)
    probegroup.add_probe(probe2)
    probegroup.set_global_device_channel_indices(np.random.permutation(num_channels))

    recording.set_probegroup(probegroup)

    sorting_analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=False)
    # check that locations are correct
    assert np.array_equal(recording.get_channel_locations(), sorting_analyzer.get_channel_locations())


@pytest.mark.parametrize("format", ["binary_folder", "zarr"])
def test_load_in_lazy_mode(tmp_path, dataset, format):
    recording, sorting = dataset

    folder = tmp_path / "test_SortingAnalyzer_folder"
    if format == "zarr":
        import zarr
        from spikeinterface.core.zarrextractors import ZarrSpikeVector

        folder = folder.with_suffix(".zarr")
        array_class = zarr.Array
        spike_vector_class = ZarrSpikeVector
    else:
        array_class = np.memmap
        spike_vector_class = np.memmap
    if folder.exists():
        shutil.rmtree(folder)

    sorting_analyzer = create_sorting_analyzer(
        sorting, recording, format=format, folder=folder, sparse=False, sparsity=None
    )

    sorting_analyzer.compute(["random_spikes", "templates", "spike_amplitudes"])
    # load in lazy mode and check that spike vector and extension data are memmap
    sorting_analyzer_lazy = load_sorting_analyzer(folder, format="auto", lazy=True)

    assert isinstance(sorting_analyzer_lazy.sorting.to_spike_vector(), spike_vector_class)

    template_ext = sorting_analyzer_lazy.get_extension("templates")
    template_data = template_ext.data
    for key, value in template_data.items():
        if isinstance(value, np.ndarray):
            assert isinstance(value, array_class)
    spike_amplitudes_ext = sorting_analyzer_lazy.get_extension("spike_amplitudes")
    spike_amplitudes_data = spike_amplitudes_ext.data
    for key, value in spike_amplitudes_data.items():
        if isinstance(value, np.ndarray):
            assert isinstance(value, array_class)

    # a lazy (but not read-only) analyzer is allowed to overwrite existing extensions
    sorting_analyzer_lazy.compute("random_spikes", max_spikes_per_unit=10)
    sorting_analyzer_reloaded = load_sorting_analyzer(folder, format="auto", lazy=True)
    random_spikes_ext = sorting_analyzer_reloaded.get_extension("random_spikes")
    assert random_spikes_ext.params["max_spikes_per_unit"] == 10

    # check that a lazy+read-only analyzer does not overwrite existing extensions
    sorting_analyzer_lazy_ro = load_sorting_analyzer(folder, format="auto", lazy=True, read_only=True)
    sorting_analyzer_lazy_ro.compute("random_spikes", max_spikes_per_unit=20)
    sorting_analyzer_reloaded = load_sorting_analyzer(folder, format="auto", lazy=True)
    random_spikes_ext = sorting_analyzer_reloaded.get_extension("random_spikes")
    assert random_spikes_ext.params["max_spikes_per_unit"] != 20

    # Drop lazy SAs so their memmaps are released before tmp_path cleanup.
    del sorting_analyzer_lazy, sorting_analyzer_reloaded, sorting_analyzer_lazy_ro


def _check_sorting_analyzers(sorting_analyzer, original_sorting, cache_folder):

    register_result_extension(DummyAnalyzerExtension)

    assert "channel_ids" in sorting_analyzer.rec_attributes
    assert "sampling_frequency" in sorting_analyzer.rec_attributes
    assert "num_samples" in sorting_analyzer.rec_attributes

    # compute
    sorting_analyzer.compute("dummy", param1=5.5)
    # equivalent
    compute_dummy(sorting_analyzer=sorting_analyzer, param1=5.5)
    ext = sorting_analyzer.get_extension("dummy")
    assert ext is not None
    assert ext.params["param1"] == 5.5
    print(sorting_analyzer)
    # recompute
    sorting_analyzer.compute("dummy", param1=5.5)
    # and delete
    sorting_analyzer.delete_extension("dummy")
    ext = sorting_analyzer.get_extension("dummy")
    assert ext is None

    assert sorting_analyzer.has_recording()
    # save to several format
    for format in analyzer_formats:
        if format != "memory":
            if format == "zarr":
                folder = cache_folder / f"test_SortingAnalyzer_save_as_{format}.zarr"
            else:
                folder = cache_folder / f"test_SortingAnalyzer_save_as_{format}"
            if folder.exists():
                shutil.rmtree(folder)
        else:
            folder = None

        # compute one extension to check the save
        sorting_analyzer.compute("dummy")

        sorting_analyzer2 = sorting_analyzer.save_as(format=format, folder=folder)
        ext = sorting_analyzer2.get_extension("dummy")
        assert ext is not None

        data = sorting_analyzer2.get_extension("dummy").data
        assert "result_one" in data
        assert isinstance(data["result_one"], str)
        assert isinstance(data["result_two"], np.ndarray)
        assert data["result_two"].size == original_sorting.to_spike_vector().size
        assert np.array_equal(data["result_two"], sorting_analyzer.get_extension("dummy").data["result_two"])

        assert sorting_analyzer2.return_in_uV == sorting_analyzer.return_in_uV

        assert sorting_analyzer2.sparsity == sorting_analyzer.sparsity

    # select unit_ids to several format
    for format in analyzer_formats:
        if format != "memory":
            if format == "zarr":
                folder = cache_folder / f"test_SortingAnalyzer_select_units_with_{format}.zarr"
            else:
                folder = cache_folder / f"test_SortingAnalyzer_select_units_with_{format}"
            if folder.exists():
                shutil.rmtree(folder)
        else:
            folder = None
        # compute one extension to check the slice
        sorting_analyzer.compute("dummy")
        keep_unit_ids = original_sorting.unit_ids[::2]
        sorting_analyzer2 = sorting_analyzer.select_units(unit_ids=keep_unit_ids, format=format, folder=folder)

        # check propagation of result data and correct aligin
        assert np.array_equal(keep_unit_ids, sorting_analyzer2.unit_ids)
        data = sorting_analyzer2.get_extension("dummy").data
        assert data["result_one"] == sorting_analyzer.get_extension("dummy").data["result_one"]
        # unit 1, 3, ... should be removed
        assert np.all(~np.isin(data["result_two"], [1, 3]))

        # remove unit_ids to several format
        if format != "memory":
            if format == "zarr":
                folder = cache_folder / f"test_SortingAnalyzer_remove_units_with_{format}.zarr"
            else:
                folder = cache_folder / f"test_SortingAnalyzer_remove_units_with_{format}"
            if folder.exists():
                shutil.rmtree(folder)
        else:
            folder = None
        # compute one extension to check the slice
        sorting_analyzer.compute("dummy")
        remove_unit_ids = original_sorting.unit_ids[::2]
        sorting_analyzer3 = sorting_analyzer.remove_units(remove_unit_ids=remove_unit_ids, format=format, folder=folder)

        # check propagation of result data and correct aligin
        assert np.array_equal(original_sorting.unit_ids[1::2], sorting_analyzer3.unit_ids)
        data = sorting_analyzer3.get_extension("dummy").data
        assert data["result_one"] == sorting_analyzer.get_extension("dummy").data["result_one"]
        # unit 0, 2, ... should be removed
        assert np.all(~np.isin(data["result_two"], [0, 2]))

        # test merges
        if format != "memory":
            if format == "zarr":
                folder = cache_folder / f"test_SortingAnalyzer_merge_soft_with_{format}.zarr"
            else:
                folder = cache_folder / f"test_SortingAnalyzer_merge_with_{format}"
            if folder.exists():
                shutil.rmtree(folder)
        else:
            folder = None
        sorting_analyzer4, new_unit_ids = sorting_analyzer.merge_units(
            merge_unit_groups=[["0", "1"]], format=format, folder=folder, return_new_unit_ids=True
        )
        assert "0" not in sorting_analyzer4.unit_ids
        assert "1" not in sorting_analyzer4.unit_ids
        assert len(sorting_analyzer4.unit_ids) == len(sorting_analyzer.unit_ids) - 1
        is_merged_values = sorting_analyzer4.sorting.get_property("is_merged")
        assert is_merged_values[sorting_analyzer4.sorting.ids_to_indices(new_unit_ids)][0]

        if format != "memory":
            if format == "zarr":
                folder = cache_folder / f"test_SortingAnalyzer_merge_hard_with_{format}.zarr"
            else:
                folder = cache_folder / f"test_SortingAnalyzer_merge_hard_with_{format}"
            if folder.exists():
                shutil.rmtree(folder)
        else:
            folder = None
        sorting_analyzer5, new_unit_ids = sorting_analyzer.merge_units(
            merge_unit_groups=[["0", "1"]],
            new_unit_ids=["50"],
            format=format,
            folder=folder,
            merging_mode="hard",
            return_new_unit_ids=True,
        )
        assert "0" not in sorting_analyzer5.unit_ids
        assert "1" not in sorting_analyzer5.unit_ids
        assert len(sorting_analyzer5.unit_ids) == len(sorting_analyzer.unit_ids) - 1
        assert "50" in sorting_analyzer5.unit_ids
        is_merged_values = sorting_analyzer5.sorting.get_property("is_merged")
        assert is_merged_values[sorting_analyzer5.sorting.id_to_index("50")]

        # test splitting
        if format != "memory":
            if format == "zarr":
                folder = cache_folder / f"test_SortingAnalyzer_split_with_{format}.zarr"
            else:
                folder = cache_folder / f"test_SortingAnalyzer_split_with_{format}"
            if folder.exists():
                shutil.rmtree(folder)
        else:
            folder = None
        split_units = {}
        num_spikes = sorting_analyzer.sorting.count_num_spikes_per_unit()
        units_to_split = sorting_analyzer.unit_ids[:2]
        for unit in units_to_split:
            for unit in units_to_split:
                split_units[unit] = [
                    np.arange(num_spikes[unit] // 2),
                    np.arange(num_spikes[unit] // 2, num_spikes[unit]),
                ]

        sorting_analyzer6, split_new_unit_ids = sorting_analyzer.split_units(
            split_units=split_units, format=format, folder=folder, return_new_unit_ids=True
        )
        for unit_to_split in units_to_split:
            assert unit_to_split not in sorting_analyzer6.unit_ids
        assert len(sorting_analyzer6.unit_ids) == len(sorting_analyzer.unit_ids) + 2
        is_split_values = sorting_analyzer6.sorting.get_property("is_split")
        for new_unit_ids in split_new_unit_ids:
            assert all(is_split_values[sorting_analyzer6.sorting.ids_to_indices(new_unit_ids)])

    # test compute with extension-specific params
    sorting_analyzer.compute(["dummy"], extension_params={"dummy": {"param1": 5.5}})
    dummy_ext = sorting_analyzer.get_extension("dummy")
    assert dummy_ext.params["param1"] == 5.5


def test_extension_params():
    from spikeinterface.core.sortinganalyzer import _builtin_extensions

    computable_extension = get_available_analyzer_extensions()

    for ext, mod in _builtin_extensions.items():
        assert ext in computable_extension
        if mod == "spikeinterface.core":
            default_params = get_default_analyzer_extension_params(ext)
            assert default_params is not None
            # print(ext, default_params)
        else:
            try:
                default_params = get_default_analyzer_extension_params(ext)
                assert default_params is not None
                # print(ext, default_params)
            except Exception:
                print(f"Failed to import {ext}")


class DummyAnalyzerExtension(AnalyzerExtension):
    extension_name = "dummy"
    depend_on = []
    need_recording = False
    use_nodepipeline = False

    def _set_params(self, param0="yep", param1=1.2, param2=[1, 2, 3.0]):
        params = dict(param0=param0, param1=param1, param2=param2)
        return params

    def _run(self, **kwargs):
        # print("dummy run")
        self.data["result_one"] = "abcd"
        # the result two has the same size of the spike vector!!
        # and represent nothing (the trick is to use unit_index for testing slice)
        spikes = self.sorting_analyzer.sorting.to_spike_vector()
        self.data["result_two"] = spikes["unit_index"].copy()
        self.data["result_three"] = np.zeros((len(self.sorting_analyzer.unit_ids), 2))

    def _select_units_extension_data(self, unit_ids):
        keep_unit_indices = np.flatnonzero(np.isin(self.sorting_analyzer.unit_ids, unit_ids))

        spikes = self.sorting_analyzer.sorting.to_spike_vector()
        keep_spike_mask = np.isin(spikes["unit_index"], keep_unit_indices)
        # here the first key do not depend on unit_id
        # but the second need to be sliced!!
        new_data = dict()
        new_data["result_one"] = self.data["result_one"]
        new_data["result_two"] = self.data["result_two"][keep_spike_mask]

        keep_spike_mask = np.isin(self.sorting_analyzer.unit_ids, unit_ids)
        new_data["result_three"] = self.data["result_three"][keep_spike_mask]

        return new_data

    def _merge_extension_data(
        self, merge_unit_groups, new_unit_ids, new_sorting_analyzer, keep_mask=None, verbose=False, **job_kwargs
    ):

        all_new_unit_ids = new_sorting_analyzer.unit_ids
        new_data = dict()
        new_data["result_one"] = self.data["result_one"]
        new_data["result_two"] = self.data["result_two"]

        arr = self.data["result_three"]
        num_dims = arr.shape[1]
        new_data["result_three"] = np.zeros((len(all_new_unit_ids), num_dims), dtype=arr.dtype)
        for unit_ind, unit_id in enumerate(all_new_unit_ids):
            if unit_id not in new_unit_ids:
                keep_unit_index = self.sorting_analyzer.sorting.id_to_index(unit_id)
                new_data["result_three"][unit_ind] = arr[keep_unit_index]
            else:
                id = list(new_unit_ids).index(unit_id)
                keep_unit_indices = self.sorting_analyzer.sorting.ids_to_indices(merge_unit_groups[id])
                new_data["result_three"][unit_ind] = arr[keep_unit_indices].mean(axis=0)

        return new_data

    def _split_extension_data(self, split_units, new_unit_ids, new_sorting_analyzer, verbose=False, **job_kwargs):
        new_data = dict()
        new_data["result_one"] = self.data["result_one"]
        spikes = new_sorting_analyzer.sorting.to_spike_vector()
        new_data["result_two"] = spikes["unit_index"].copy()
        new_data["result_three"] = np.zeros((len(new_sorting_analyzer.unit_ids), 2))
        return new_data

    def _get_data(self):
        return self.data["result_one"]


compute_dummy = DummyAnalyzerExtension.function_factory()


class DummyPipelineAnalyzerExtension(BaseSpikeVectorExtension):
    extension_name = "dummy_pipeline"
    depend_on = ["templates"]
    need_recording = True
    use_nodepipeline = True
    nodepipeline_variables = ["amp"]

    @classmethod
    def get_required_dependencies(cls, **params):
        param0 = params.get("param0", 5.5)
        if param0 > 10:
            return ["dummy"]
        else:
            return []

    def _set_params(self, param0=5.5):
        params = dict(param0=param0)
        return params

    def _get_pipeline_nodes(self):

        recording = self.sorting_analyzer.recording
        sorting = self.sorting_analyzer.sorting

        spike_retriever_node = SpikeRetriever(sorting, recording, channel_from_template=True)
        spike_amplitudes_node = AmplitudeExtractionNode(
            recording,
            parents=[spike_retriever_node],
            return_output=True,
            param0=self.params["param0"],
        )
        nodes = [spike_retriever_node, spike_amplitudes_node]
        return nodes


class DummyAnalyzerExtension2(AnalyzerExtension):
    extension_name = "dummy"


def test_extension():
    register_result_extension(DummyAnalyzerExtension)
    # can be register twice without error
    register_result_extension(DummyAnalyzerExtension)

    # other extension with same name should trigger an error
    with pytest.raises(AssertionError):
        register_result_extension(DummyAnalyzerExtension2)


def test_select_units_reordered_keeps_extension_alignment():
    """Extensions slice per-spike data with a mask on the old spike vector, which keeps the old
    order. The selected sorting's spike vector must keep that same order, even for cotemporal
    spikes and even when the selection reorders the units."""
    register_result_extension(DummyAnalyzerExtension)

    rng = np.random.default_rng(0)
    num_spikes, num_units = 2000, 5
    spikes = np.empty(num_spikes, dtype=minimum_spike_dtype)
    spikes["sample_index"] = np.sort(rng.integers(0, 200, size=num_spikes))
    spikes["unit_index"] = rng.integers(0, num_units, size=num_spikes)
    spikes["segment_index"] = 0
    unit_ids = np.array(["u0", "u1", "u2", "u3", "u4"])
    sorting = NumpySorting(spikes, 30_000.0, unit_ids)
    recording = generate_recording(num_channels=4, durations=[1.0], sampling_frequency=30_000.0, seed=0)

    analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=False)
    analyzer.compute("dummy")

    selected = analyzer.select_units(unit_ids[::-1])
    # "result_two" is a copy of unit_index array
    old_unit_id_per_spike = unit_ids[selected.get_extension("dummy").data["result_two"]]
    new_unit_id_per_spike = selected.unit_ids[selected.sorting.to_spike_vector()["unit_index"]]
    assert np.array_equal(old_unit_id_per_spike, new_unit_id_per_spike)


def test_excess_spikes(dataset):
    """
    If there are spikes that occur after the recording end time,
    `create_sorting_analyzer` should cut them off and warn the user.
    """
    recording, sorting = dataset
    with pytest.warns(UserWarning):
        create_sorting_analyzer(sorting=sorting, recording=recording.time_slice(0, 1))


@pytest.mark.parametrize("sparse", [False, True])
def test_analyzer_with_no_unit(dataset, sparse):
    """
    A sorting with no unit is a valid sorting, so the core extensions should run on it and
    return empty results rather than raising.
    """
    recording, sorting = dataset
    empty_sorting = sorting.select_units([])
    assert len(empty_sorting.unit_ids) == 0

    sorting_analyzer = create_sorting_analyzer(empty_sorting, recording, format="memory", sparse=sparse)
    sorting_analyzer.compute(["random_spikes", "noise_levels", "waveforms", "templates"])

    random_spikes = sorting_analyzer.get_extension("random_spikes").get_data()
    assert random_spikes.shape == (0,)

    waveforms = sorting_analyzer.get_extension("waveforms").get_data()
    assert waveforms.shape[0] == 0

    templates = sorting_analyzer.get_extension("templates").get_data()
    assert templates.shape[0] == 0


def test_analyzer_with_only_empty_units(dataset):
    """
    Units that exist but have no spike at all should give all-zero templates instead of raising.
    """
    from spikeinterface.core import NumpySorting

    recording, _ = dataset
    no_spikes = np.zeros(0, dtype="int64")
    sorting = NumpySorting.from_samples_and_labels(
        [no_spikes], [no_spikes], sampling_frequency=recording.sampling_frequency, unit_ids=np.array([0, 1])
    )

    sorting_analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=False)
    sorting_analyzer.compute(["random_spikes", "noise_levels", "templates"])

    templates = sorting_analyzer.get_extension("templates").get_data()
    assert templates.shape[0] == 2
    assert np.all(templates == 0)


def test_extensions_sorting():

    # nothing happens if all parents are on the left of the children
    extensions_in_order = {"random_spikes": {"rs": 1}, "waveforms": {"wv": 2}}
    sorted_extensions_1 = _sort_extensions_by_dependency(extensions_in_order)
    assert list(sorted_extensions_1.keys()) == list(extensions_in_order.keys())

    extensions_out_of_order = {"waveforms": {"wv": 2}, "random_spikes": {"rs": 1}}
    sorted_extensions_2 = _sort_extensions_by_dependency(extensions_out_of_order)
    assert list(sorted_extensions_2.keys()) == list(extensions_in_order.keys())

    # doing two movements
    extensions_qm_left = {"template_metrics": {}, "waveforms": {}, "templates": {}}
    extensions_qm_correct = {"waveforms": {}, "templates": {}, "template_metrics": {}}
    sorted_extensions_3 = _sort_extensions_by_dependency(extensions_qm_left)
    assert list(sorted_extensions_3.keys()) == list(extensions_qm_correct.keys())

    # should move parent (waveforms) left of child (template_metrics), and move grandparent (random_spikes) left of parent
    extensions_qm_left = {"template_metrics": {}, "waveforms": {}, "templates": {}, "random_spikes": {}}
    extensions_qm_correct = {"random_spikes": {}, "waveforms": {}, "templates": {}, "template_metrics": {}}
    sorted_extensions_4 = _sort_extensions_by_dependency(extensions_qm_left)
    assert list(sorted_extensions_4.keys()) == list(extensions_qm_correct.keys())


def test_runtime_dependencies(dataset):
    recording, sorting = dataset
    sorting_analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=False, sparsity=None)

    # param0 <=10 : no dependency
    deps = DummyPipelineAnalyzerExtension.get_required_dependencies(param0=5)
    assert deps == []

    # param0 >10 : depend on dummy
    deps = DummyPipelineAnalyzerExtension.get_required_dependencies(param0=15)
    assert deps == ["dummy"]

    register_result_extension(DummyPipelineAnalyzerExtension)
    register_result_extension(DummyAnalyzerExtension)

    sorting_analyzer.compute(["random_spikes", "templates"])
    # no dependency
    sorting_analyzer.compute("dummy_pipeline", param0=5)

    # raise if dependency not computed
    with pytest.raises(AssertionError):
        sorting_analyzer.compute("dummy_pipeline", param0=15)

    # run fine if dependency computed
    sorting_analyzer.compute(["dummy", "dummy_pipeline"], extension_params=dict(dummy_pipeline=dict(param0=11)))

    # check deletion dependency: since now dummy_pipeline depends on dummy,
    # recomputing dummy also deletes dummy_pipeline
    sorting_analyzer.compute("dummy")
    assert not sorting_analyzer.has_extension("dummy_pipeline")


def _compute_reference_pipeline_data(dataset):
    """Compute the dummy_pipeline extension in memory to use as a reference."""
    recording, sorting = dataset
    analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=False, sparsity=None)
    analyzer.compute(["random_spikes", "templates"])
    analyzer.compute({"dummy_pipeline": {"param0": 5.5}})
    return analyzer.get_extension("dummy_pipeline").get_data()


@pytest.mark.parametrize("format", ["memory", "binary_folder", "zarr"])
@pytest.mark.parametrize("lazy", [True, False])
def test_compute_pipeline_extension_gather_to_disk_lazy(tmp_path, dataset, format, lazy):
    """
    When computing node-pipeline extensions on a disk-backed analyzer in lazy mode, the results are gathered
    directly to their final location (npy files for binary_folder, zarr datasets for zarr) instead
    of being accumulated in memory and copied afterwards.
    This test checks that:
      * the auto gather_mode selection matches the analyzer format
      * the data is written in place and kept as a memmap / zarr.Array (no extra copy)
      * the values match a plain in-memory computation and survive a reload
      * recomputing (overwriting) works
    """
    import zarr

    register_result_extension(DummyPipelineAnalyzerExtension)
    recording, sorting = dataset

    amp_ref = _compute_reference_pipeline_data(dataset)

    if format == "memory":
        folder = None
    elif format == "binary_folder":
        folder = tmp_path / "analyzer"
    else:
        folder = tmp_path / "analyzer.zarr"

    analyzer = create_sorting_analyzer(
        sorting, recording, format=format, folder=folder, sparse=False, sparsity=None, lazy=lazy
    )
    analyzer.compute(["random_spikes", "templates"])
    analyzer.compute({"dummy_pipeline": {"param0": 5.5}})

    # NB: do not keep a local reference to the extension (or to `ext.data["amp"]`) across the
    # recompute below: on Windows an open memmap on amp.npy would prevent deleting the folder.
    assert np.array_equal(analyzer.get_extension("dummy_pipeline").get_data(), amp_ref)

    if format == "binary_folder":
        # written directly to the final npy file and kept as a memmap (not re-copied by _save_data)
        amp_file = folder / "extensions" / "dummy_pipeline" / "amp.npy"
        assert amp_file.is_file()
        if not lazy:
            assert isinstance(analyzer.get_extension("dummy_pipeline").data["amp"], np.ndarray)
            assert not isinstance(analyzer.get_extension("dummy_pipeline").data["amp"], np.memmap)
        else:
            assert isinstance(analyzer.get_extension("dummy_pipeline").data["amp"], np.memmap)
    elif format == "zarr":
        # written directly as a zarr dataset in the extension group
        root = analyzer._get_zarr_root(mode="r")
        assert "amp" in root["extensions"]["dummy_pipeline"]
        if not lazy:
            assert isinstance(analyzer.get_extension("dummy_pipeline").data["amp"], np.ndarray)
            assert not isinstance(analyzer.get_extension("dummy_pipeline").data["amp"], zarr.Array)
        else:
            assert isinstance(analyzer.get_extension("dummy_pipeline").data["amp"], zarr.Array)

    if format != "memory":
        # data must survive a reload from disk
        assert np.array_equal(load_sorting_analyzer(folder).get_extension("dummy_pipeline").get_data(), amp_ref)

        # recompute (overwrite) must not corrupt or leave stale data behind
        analyzer.compute({"dummy_pipeline": {"param0": 5.5}})
        assert np.array_equal(load_sorting_analyzer(folder).get_extension("dummy_pipeline").get_data(), amp_ref)


@pytest.mark.parametrize("format", ["binary_folder", "zarr"])
def test_compute_pipeline_extension_save_false(tmp_path, dataset, format):
    """
    With save=False on a disk-backed analyzer, node-pipeline extensions are computed in memory
    and nothing is written to disk.
    """
    register_result_extension(DummyPipelineAnalyzerExtension)
    recording, sorting = dataset

    folder = tmp_path / ("analyzer" if format == "binary_folder" else "analyzer.zarr")
    analyzer = create_sorting_analyzer(sorting, recording, format=format, folder=folder, sparse=False, sparsity=None)
    analyzer.compute(["random_spikes", "templates"])
    analyzer.compute({"dummy_pipeline": {"param0": 5.5}}, save=False)

    # in memory the extension is available
    assert analyzer.has_extension("dummy_pipeline")

    # but nothing was written to disk
    analyzer_reloaded = load_sorting_analyzer(folder)
    assert not analyzer_reloaded.has_extension("dummy_pipeline")


@pytest.mark.parametrize("format", ["memory", "binary_folder", "zarr"])
@pytest.mark.parametrize("lazy", [True, False])
def test_compute_one_pipeline_extension_gather_to_disk(tmp_path, dataset, format, lazy):
    """
    Same as test_compute_pipeline_extension_gather_to_disk but through compute_one_extension
    (i.e. computing a single node-pipeline extension via a string input), which uses
    BaseSpikeVectorExtension._run() to gather directly to disk.
    """
    import zarr

    register_result_extension(DummyPipelineAnalyzerExtension)
    recording, sorting = dataset

    amp_ref = _compute_reference_pipeline_data(dataset)

    if format == "memory":
        folder = None
    elif format == "binary_folder":
        folder = tmp_path / "analyzer"
    else:
        folder = tmp_path / "analyzer.zarr"

    analyzer = create_sorting_analyzer(
        sorting, recording, format=format, folder=folder, sparse=False, sparsity=None, lazy=lazy
    )
    analyzer.compute(["random_spikes", "templates"])
    # single string -> compute_one_extension -> BaseSpikeVectorExtension._run
    analyzer.compute("dummy_pipeline", param0=5.5)

    # NB: do not keep a local reference to the extension (or to `ext.data["amp"]`) across the
    # recompute below: on Windows an open memmap on amp.npy would prevent deleting the folder.
    assert np.array_equal(analyzer.get_extension("dummy_pipeline").get_data(), amp_ref)

    if format == "binary_folder":
        assert (folder / "extensions" / "dummy_pipeline" / "amp.npy").is_file()
        if lazy:
            assert isinstance(analyzer.get_extension("dummy_pipeline").data["amp"], np.memmap)
        else:
            assert isinstance(analyzer.get_extension("dummy_pipeline").data["amp"], np.ndarray)
            assert not isinstance(analyzer.get_extension("dummy_pipeline").data["amp"], np.memmap)
    elif format == "zarr":
        root = analyzer._get_zarr_root(mode="r")
        assert "amp" in root["extensions"]["dummy_pipeline"]
        if lazy:
            assert isinstance(analyzer.get_extension("dummy_pipeline").data["amp"], zarr.Array)
        else:
            assert isinstance(analyzer.get_extension("dummy_pipeline").data["amp"], np.ndarray)
            assert not isinstance(analyzer.get_extension("dummy_pipeline").data["amp"], zarr.Array)

    if format != "memory":
        # data must survive a reload and recompute (overwrite) must work
        assert np.array_equal(load_sorting_analyzer(folder).get_extension("dummy_pipeline").get_data(), amp_ref)

        analyzer.compute("dummy_pipeline", param0=5.5)
        assert np.array_equal(load_sorting_analyzer(folder).get_extension("dummy_pipeline").get_data(), amp_ref)

        # save=False on a disk analyzer: computed in memory, nothing written to disk
        folder2 = tmp_path / ("analyzer_nosave" + (".zarr" if format == "zarr" else ""))
        analyzer2 = create_sorting_analyzer(
            sorting, recording, format=format, folder=folder2, sparse=False, sparsity=None, lazy=lazy
        )
        analyzer2.compute(["random_spikes", "templates"])
        analyzer2.compute("dummy_pipeline", param0=5.5, save=False)
        assert analyzer2.has_extension("dummy_pipeline")
        assert not load_sorting_analyzer(folder2).has_extension("dummy_pipeline")


def test_select_channels(dataset):
    recording, sorting = dataset
    sorting_analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=False, sparsity=None)
    sorting_analyzer.compute(["random_spikes", "templates", "noise_levels"])
    # select channels
    keep_channel_ids = recording.channel_ids[::2]
    sorting_analyzer2 = sorting_analyzer._select_channels(channel_ids=keep_channel_ids)

    assert np.array_equal(sorting_analyzer2.channel_ids, keep_channel_ids)
    assert np.array_equal(sorting_analyzer2.get_channel_locations(), recording.get_channel_locations(keep_channel_ids))
    assert sorting_analyzer2.get_extension("templates").data["average"].shape[2] == len(keep_channel_ids)
    assert len(sorting_analyzer2.get_extension("noise_levels").data["noise_levels"]) == len(keep_channel_ids)
    for p in sorting_analyzer2.rec_attributes["properties"].values():
        assert len(p) == len(keep_channel_ids)

    # Now test in recordingless mode
    sorting_analyzer2._recording = None
    assert np.array_equal(sorting_analyzer2.channel_ids, keep_channel_ids)
    assert np.array_equal(sorting_analyzer2.get_channel_locations(), recording.get_channel_locations(keep_channel_ids))
    assert sorting_analyzer2.get_extension("templates").data["average"].shape[2] == len(keep_channel_ids)
    assert len(sorting_analyzer2.get_extension("noise_levels").data["noise_levels"]) == len(keep_channel_ids)
    for p in sorting_analyzer2.rec_attributes["properties"].values():
        assert len(p) == len(keep_channel_ids)


def test_select_channels_sparse_waveforms_templates(dataset):
    """
    Test that `_select_channels` selects the correct waveforms and templates when the analyzer
    is sparse.

    The actual code uses fancy indexing etc, so this test is designed to _not_ do this, and instead
    just loop over all units and channels to check consistency.
    """

    recording, sorting = dataset
    # Make a sparse analyzer
    sorting_analyzer = create_sorting_analyzer(
        sorting, recording, format="memory", sparse=True, sparsity_kwargs={"method": "radius", "radius_um": 30}
    )
    sorting_analyzer.compute(["random_spikes", "waveforms", "templates"])

    # Select channels, in a non-monotonic way
    select_channel_ids = np.array(["3", "8", "7"])
    analyzer_selected = sorting_analyzer._select_channels(channel_ids=select_channel_ids)

    # Prepare the data
    original_id_index_map = dict(
        zip(sorting_analyzer.channel_ids, sorting_analyzer.channel_ids_to_indices(sorting_analyzer.channel_ids))
    )
    selected_id_index_map = dict(
        zip(analyzer_selected.channel_ids, analyzer_selected.channel_ids_to_indices(analyzer_selected.channel_ids))
    )

    original_templates = sorting_analyzer.get_extension("templates").get_data()
    selected_templates = analyzer_selected.get_extension("templates").get_data()

    original_waveforms = sorting_analyzer.get_extension("waveforms")
    selected_waveforms = analyzer_selected.get_extension("waveforms")

    for unit_index, unit_id in enumerate(sorting_analyzer.unit_ids):
        original_units_to_channels = sorting_analyzer.sparsity.unit_id_to_channel_ids[unit_id]
        selected_units_to_channels = analyzer_selected.sparsity.unit_id_to_channel_ids[unit_id]

        original_waveforms_one_unit = original_waveforms.get_waveforms_one_unit(unit_id)
        selected_waveforms_one_unit = selected_waveforms.get_waveforms_one_unit(unit_id)

        for channel_id in select_channel_ids:
            if channel_id in original_units_to_channels:
                # Check templates, which are dense
                original_channel_index = original_id_index_map[channel_id]
                selected_channel_index = selected_id_index_map[channel_id]

                original_channel = original_templates[unit_index, :, original_channel_index]
                selected_channel = selected_templates[unit_index, :, selected_channel_index]

                assert np.all(original_channel == selected_channel)

                # Now check waveforms and PCs, which are sparse
                channel_index_in_original = np.where(original_units_to_channels == channel_id)[0][0]
                original_unit_waveform = original_waveforms_one_unit[:, :, channel_index_in_original]

                channel_index_in_selected = np.where(selected_units_to_channels == channel_id)[0][0]
                selected_unit_waveform = selected_waveforms_one_unit[:, :, channel_index_in_selected]

                assert np.all(original_unit_waveform == selected_unit_waveform)


def test_select_channels_independent(dataset):
    """
    Test that `_select_channels` is independent of channel id order.
    """
    recording, sorting = dataset
    # Make a sparse analyzer
    sorting_analyzer = create_sorting_analyzer(
        sorting, recording, format="memory", sparse=True, sparsity_kwargs={"method": "radius", "radius_um": 30}
    )

    select_channel_ids = np.array(["3", "7", "8"])
    sa_one = sorting_analyzer._select_channels(channel_ids=select_channel_ids)

    # Make another analyzer with select_channel_ids ['7', '3', '8']
    shuffle_order = np.array([1, 0, 2])
    second_channel = select_channel_ids[shuffle_order]
    sa_two = sorting_analyzer._select_channels(channel_ids=second_channel)

    assert np.all(sa_one.sparsity.mask == sa_two.sparsity.mask[:, shuffle_order])
    assert np.all(sa_one.get_channel_locations() == sa_two.get_channel_locations()[shuffle_order])


def test_main_channel_from_templates_dense_no_sorting_main_channel_ids(tmp_path):
    """When a dense analyzer has a `templates` extension but the sorting has no main channel
    ids, `get_main_channels, recovers each unit's main channel from the templates (its peak
    channel) and reports it consistently both as a positional index and as a channel id.
    """
    recording, sorting = generate_ground_truth_recording(
        num_channels=8,
        num_units=2,
        durations=[10.0],
        sampling_frequency=30000.0,
        seed=0,
    )
    # `generate_ground_truth_recording` names channels "0".."7" (numeric strings that equal their own
    # index). Rename them to letters so a channel id is unmistakably distinct from its positional index:
    # the recovery converts the stored `main_channel_id` (an id) into a `main_channel_index`, and letters
    # make that conversion observable instead of silently coinciding.
    channel_ids = ["a", "b", "c", "d", "e", "f", "g", "h"]
    recording = recording.rename_channels(channel_ids)
    # the pre-set `main_channel_id` still references the old ids; drop it so it is re-estimated on the renamed recording
    sorting = sorting.clone()
    sorting._properties.pop("main_channel_id")

    # place each unit's template peak on a known (index, id) pair
    unit0_main_channel_index, unit0_main_channel_id = 0, "a"
    unit1_main_channel_index, unit1_main_channel_id = 7, "h"
    expected_main_channel_indices = [unit0_main_channel_index, unit1_main_channel_index]
    expected_main_channel_ids = [unit0_main_channel_id, unit1_main_channel_id]

    folder = tmp_path / "analyzer_recordingless"
    analyzer = create_sorting_analyzer(sorting, recording, format="memory", folder=folder, sparse=False)
    analyzer.compute(["random_spikes", "templates"])

    analyzer._recording = None
    analyzer.sorting._properties.pop("main_channel_id")

    analyzer.save_as(format="binary_folder", folder=folder)

    reloaded_analyzer = load_sorting_analyzer(folder)
    assert "main_channel_id" not in reloaded_analyzer.get_sorting_property_keys()

    # craft a clear negative peak on each unit's main channel
    templates = reloaded_analyzer.get_extension("templates")
    average = templates.data["average"]
    average[:] = 0.0
    average[0, templates.nbefore, unit0_main_channel_index] = -100.0
    average[1, templates.nbefore, unit1_main_channel_index] = -100.0
    templates.data["average"] = average

    # recovery must not raise, and must map correctly between positional indices and channel ids
    recovered_main_channel_indices = np.asarray(reloaded_analyzer.get_main_channels(outputs="index"))
    recovered_main_channel_ids = np.asarray(reloaded_analyzer.get_main_channels(outputs="id"))
    assert np.array_equal(recovered_main_channel_indices, expected_main_channel_indices)
    assert np.array_equal(recovered_main_channel_ids, expected_main_channel_ids)


def test_main_channel_from_templates_sparse_no_sorting_main_channel_ids():
    """When a sparse analyzer has a `templates` extension but sorting has no main channel ids, `get_main_channels`
    reports each unit's main channel as its template peak channel, not the geometric centroid of the
    unit's sparse channel set.
    """
    from spikeinterface.core.sparsity import ChannelSparsity

    # 8 channels on a single linear column with uniform spacing, 2 units. The single column is the
    # essential geometry: it makes the centroid of a contiguous channel set its middle channel, so the
    # template peaks placed on the endpoints below differ from the centroids and the test can tell the
    # two apart. ypitch sets that uniform spacing explicitly; nothing else about the probe matters here.
    recording, sorting = generate_ground_truth_recording(
        num_channels=8,
        num_units=2,
        durations=[10.0],
        sampling_frequency=30000.0,
        seed=0,
        generate_probe_kwargs=dict(num_columns=1, ypitch=20),
    )
    # Rename channels "0".."7" to letters so a channel id is unmistakably distinct from its positional
    # index, keeping the id-vs-index conversion in the recovery observable.
    channel_ids = ["a", "b", "c", "d", "e", "f", "g", "h"]
    recording = recording.rename_channels(channel_ids)

    # Each unit's true main channel is the template peak we place below, put on an endpoint of the unit's
    # sparse set so it is off the set's geometric centroid, which is what makes the correct (peak) answer
    # and the wrong (centroid) fallback distinguishable.
    unit0_main_channel_index, unit0_main_channel_id = 0, "a"  # unit 0's sparse set {a..e}; centroid is "c" (index 2)
    unit1_main_channel_index, unit1_main_channel_id = 7, "h"  # unit 1's sparse set {d..h}; centroid is "f" (index 5)
    expected_main_channel_indices = [unit0_main_channel_index, unit1_main_channel_index]
    expected_main_channel_ids = [unit0_main_channel_id, unit1_main_channel_id]

    # explicit sparsity matching the sets referenced above
    mask = np.zeros((2, 8), dtype=bool)
    mask[0, 0:5] = True
    mask[1, 3:8] = True
    sparsity = ChannelSparsity(mask=mask, unit_ids=sorting.unit_ids, channel_ids=recording.channel_ids)

    # point `main_channel_id` at the (in-mask) centroid channels so create's sparsity-consistency check
    # passes; the recovery ignores this value because there is no recording, so it does not bias the test.
    sorting = sorting.clone()
    sorting.set_property("main_channel_id", ["c", "f"])

    analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=True, sparsity=sparsity)
    analyzer.compute(["random_spikes", "templates"])

    # craft a clear negative peak on each unit's main channel
    templates = analyzer.get_extension("templates")
    average = templates.data["average"]
    average[:] = 0.0
    average[0, templates.nbefore, unit0_main_channel_index] = -100.0
    average[1, templates.nbefore, unit1_main_channel_index] = -100.0
    templates.data["average"] = average

    # recordingless, and force the backwards-compatibility recompute
    analyzer._main_channel_indices = None
    analyzer.sorting._properties.pop("main_channel_id")

    # must be the template peak channels, not the geometric centroids ("c", "f" / indices [2, 5])
    recovered_main_channel_indices = np.asarray(analyzer.get_main_channels(outputs="index"))
    recovered_main_channel_ids = np.asarray(analyzer.get_main_channels(outputs="id"))
    assert np.array_equal(recovered_main_channel_indices, expected_main_channel_indices)
    assert np.array_equal(recovered_main_channel_ids, expected_main_channel_ids)


def test_merge_units_main_channel_id_disagreement():
    """`SortingAnalyzer.merge_units()` must keep the donor unit's `main_channel_id` on disagreement,
    matching `apply_merges_to_sorting` (see test_sorting_tools.py), even when `merge_unit_groups`
    lists the units in the same relative order as `sorting.unit_ids` (not just the reversed order):
    a defect that only manifests for out-of-order groups would still pass this case.
    """
    recording = generate_recording(num_channels=3, durations=[2.0], set_probe=True, seed=0)
    recording = recording.rename_channels(new_channel_ids=["chA", "chB", "chC"])

    # unit "b" has more spikes (5) than unit "a" (2); "a" is listed first in both `sorting.unit_ids`
    # and `merge_unit_groups` below, so a positional (rather than spike-count) donor choice would
    # silently pick "a" and still pass an order-reversed-only regression test.
    times = np.array([0, 1, 100, 110, 120, 130, 140])
    labels = np.array(["a", "a", "b", "b", "b", "b", "b"])
    sorting = NumpySorting.from_samples_and_labels(
        [times], [labels], recording.sampling_frequency, unit_ids=["a", "b", "c"]
    )
    sorting.set_property("main_channel_id", np.array(["chA", "chB", "chC"]))
    sorting.register_recording(recording)

    analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=False)
    merged_analyzer, new_unit_ids = analyzer.merge_units(
        merge_unit_groups=[["a", "b"]], new_id_strategy="append", return_new_unit_ids=True
    )
    merged_main_channel_id = merged_analyzer.sorting.get_property("main_channel_id")[
        merged_analyzer.sorting.id_to_index(new_unit_ids[0])
    ]
    assert merged_main_channel_id == "chB"


def test_no_mergeable_units_with_external_unit_ids(dataset):
    """
    Test that merge_units is robust against no mergeable units left
    """
    recording, sorting = dataset
    sorting_analyzer = create_sorting_analyzer(
        sorting, recording, format="memory", sparse=True, sparsity_kwargs=dict(method="best_channels", num_channels=3)
    )
    merge_unit_groups = [["0", "1"], ["2", "3"]]
    new_unit_ids = ["8", "9"]
    with pytest.warns(UserWarning, match="No mergeable unit groups found."):
        _, new_unit_ids = sorting_analyzer.merge_units(
            merge_unit_groups=merge_unit_groups,
            new_unit_ids=new_unit_ids,
            sparsity_overlap=1,
            raise_error_if_overlap_fails=False,
            return_new_unit_ids=True,
        )
    # Assert that no merges were made
    assert len(new_unit_ids) == 0


@pytest.mark.parametrize("unit_indices", [[4, 3, 2, 1, 0], [3, 1]])
def test_select_units_reordered_sparsity(dataset, unit_indices):
    recording, sorting = dataset
    sorting_analyzer = create_sorting_analyzer(
        sorting, recording, format="memory", sparse=True, sparsity_kwargs=dict(method="best_channels", num_channels=3)
    )
    mask = sorting_analyzer.sparsity.mask
    assert len({tuple(row) for row in mask}) == sorting.unit_ids.size

    sub = sorting_analyzer.select_units(sorting_analyzer.unit_ids[unit_indices])

    assert np.array_equal(sub.sparsity.unit_ids, sub.unit_ids)
    for k, unit_id in enumerate(sub.unit_ids):
        assert np.array_equal(sub.sparsity.mask[k], mask[sorting.id_to_index(unit_id)])


def test_hard_merge_and_split_recompute_all_incremental_template_metrics(dataset):
    recording, sorting = dataset
    sorting_analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=False)
    sorting_analyzer.compute(["random_spikes", "waveforms", "templates"])
    sorting_analyzer.compute("template_metrics", metric_names=["recovery_slope"])
    sorting_analyzer.compute("template_metrics", metric_names=["half_width"])

    orig_ext = sorting_analyzer.get_extension("template_metrics")
    expected_cols = set(orig_ext.get_data().columns)
    assert "recovery_slope" in expected_cols
    assert orig_ext.params["metrics_to_compute"] == ["half_width"]

    merged = sorting_analyzer.merge_units(
        [list(sorting_analyzer.unit_ids[:2])],
        merging_mode="hard",
    )
    merged_ext = merged.get_extension("template_metrics")
    assert set(merged_ext.params["metric_names"]) == {"half_width", "recovery_slope"}
    assert set(merged_ext.params["metrics_to_compute"]) == {"half_width", "recovery_slope"}
    assert set(merged_ext.get_data().columns) == expected_cols

    unit_to_split = sorting_analyzer.unit_ids[0]
    n_spikes = sorting_analyzer.sorting.count_num_spikes_per_unit()[unit_to_split]
    split_indices = [np.arange(n_spikes // 2), np.arange(n_spikes // 2, n_spikes)]
    split = sorting_analyzer.split_units(
        {unit_to_split: split_indices},
        splitting_mode="hard",
    )
    split_ext = split.get_extension("template_metrics")
    assert set(split_ext.params["metric_names"]) == {"half_width", "recovery_slope"}
    assert set(split_ext.params["metrics_to_compute"]) == {"half_width", "recovery_slope"}
    assert set(split_ext.get_data().columns) == expected_cols


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    tmp_path = Path(tempfile.mkdtemp()) / "test_SortingAnalyzer"

    dataset = get_dataset()
    # test_SortingAnalyzer_memory(tmp_path, dataset)
    # test_SortingAnalyzer_binary_folder(tmp_path, dataset)
    # test_SortingAnalyzer_zarr(tmp_path, dataset)
    test_SortingAnalyzer_tmp_recording(dataset)
    # test_extension()
    # test_extension_params()
    # test_runtime_dependencies(dataset)
    test_extension()
    test_extension_params()
    test_runtime_dependencies(dataset)
