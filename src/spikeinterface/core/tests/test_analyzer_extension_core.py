import pytest

import shutil

from pathlib import Path

from spikeinterface.core import generate_ground_truth_recording
from spikeinterface.core import create_sorting_analyzer
from spikeinterface.core import aggregate_channels
from spikeinterface.core import Templates

from spikeinterface.core.sortinganalyzer import _get_children_dependencies

import numpy as np
from probeinterface import ProbeGroup, generate_linear_probe

analyzer_formats = ("memory", "binary_folder", "zarr")


def get_sorting_analyzer(cache_folder, format="memory", sparse=True):
    recording, sorting = generate_ground_truth_recording(
        durations=[30.0],
        sampling_frequency=16000.0,
        num_channels=20,
        num_units=5,
        generate_sorting_kwargs=dict(firing_rates=10.0, refractory_period_ms=4.0),
        generate_unit_locations_kwargs=dict(
            margin_um=5.0,
            minimum_z=5.0,
            maximum_z=20.0,
        ),
        generate_templates_kwargs=dict(
            unit_params=dict(
                alpha=(200.0, 500.0),
            )
        ),
        noise_kwargs=dict(noise_levels=5.0, strategy="tile_pregenerated"),
        seed=2406,
    )
    if format == "memory":
        folder = None
    elif format == "binary_folder":
        folder = cache_folder / f"test_ComputeWaveforms_{format}"
    elif format == "zarr":
        folder = cache_folder / "test_ComputeWaveforms.zarr"
    if folder and folder.exists():
        shutil.rmtree(folder)

    sorting_analyzer = create_sorting_analyzer(
        sorting, recording, format=format, folder=folder, sparse=sparse, sparsity=None
    )

    return sorting_analyzer


def _check_result_extension(sorting_analyzer, extension_name, cache_folder):
    # select unit_ids to several format
    for format in analyzer_formats:
        # for format in ("memory", ):
        if format != "memory":
            if format == "zarr":
                folder = cache_folder / f"test_SortingAnalyzer_{extension_name}_select_units_with_{format}.zarr"
            else:
                folder = cache_folder / f"test_SortingAnalyzer_{extension_name}_select_units_with_{format}"
            if folder.exists():
                shutil.rmtree(folder)
        else:
            folder = None

        # check unit slice
        original_data = sorting_analyzer.get_extension(extension_name).data
        keep_unit_ids = sorting_analyzer.sorting.unit_ids[::2]
        sorting_analyzer2 = sorting_analyzer.select_units(unit_ids=keep_unit_ids, format=format, folder=folder)

        data = sorting_analyzer2.get_extension(extension_name).data
        for k in original_data:
            assert k in data


@pytest.mark.parametrize("format", ["memory", "binary_folder", "zarr"])
@pytest.mark.parametrize(
    "sparse",
    [
        False,
    ],
)
def test_ComputeRandomSpikes(format, sparse, create_cache_folder):
    cache_folder = create_cache_folder
    print("Creating analyzer")
    sorting_analyzer = get_sorting_analyzer(cache_folder, format=format, sparse=sparse)

    print("Computing random spikes")
    ext = sorting_analyzer.compute("random_spikes", max_spikes_per_unit=10, seed=2205)
    indices = ext.data["random_spikes_indices"]
    assert indices.size == 10 * sorting_analyzer.sorting.unit_ids.size

    print("Checking results")
    _check_result_extension(sorting_analyzer, "random_spikes", cache_folder)
    print("Deleting extension")
    sorting_analyzer.delete_extension("random_spikes")

    print("Re-computing random spikes")
    ext = sorting_analyzer.compute("random_spikes", method="all")
    indices = ext.data["random_spikes_indices"]
    assert indices.size == len(sorting_analyzer.sorting.to_spike_vector())

    _check_result_extension(sorting_analyzer, "random_spikes", cache_folder)

    ext = sorting_analyzer.compute(
        "random_spikes", method="percentage", percentage=0.1, max_spikes_per_unit=10_000, seed=2205
    )
    num_spikes = sorting_analyzer.sorting.count_num_spikes_per_unit(outputs="array")
    assert ext.data["random_spikes_indices"].size == np.sum((num_spikes * 0.1).astype(int))


@pytest.mark.parametrize("format", ["memory", "binary_folder", "zarr"])
@pytest.mark.parametrize("sparse", [True, False])
def test_ComputeWaveforms(format, sparse, create_cache_folder):
    cache_folder = create_cache_folder
    sorting_analyzer = get_sorting_analyzer(cache_folder, format=format, sparse=sparse)

    job_kwargs = dict(n_jobs=2, chunk_duration="1s", progress_bar=True)
    sorting_analyzer.compute("random_spikes", max_spikes_per_unit=50, seed=2205)
    _ = sorting_analyzer.compute("waveforms", **job_kwargs)
    _check_result_extension(sorting_analyzer, "waveforms", cache_folder)


@pytest.mark.parametrize("sparse", [False, True])
def test_ComputeWaveforms_consistent_across_formats(create_cache_folder, sparse):
    # Computing waveforms (and templates) on memory / binary_folder / zarr analyzers with the same
    # data and fixed seeds must produce identical results, and the saved on-disk files (the npy for
    # binary_folder and the zarr dataset) must match the in-memory computation.
    import zarr

    cache_folder = create_cache_folder
    recording, sorting = generate_ground_truth_recording(
        durations=[15.0],
        sampling_frequency=16000.0,
        num_channels=8,
        num_units=5,
        seed=2406,
    )
    job_kwargs = dict(n_jobs=2, chunk_duration="1s", progress_bar=False)

    analyzers = {}
    for fmt in ["memory", "binary_folder", "zarr"]:
        if fmt == "memory":
            folder = None
        elif fmt == "binary_folder":
            folder = cache_folder / f"consistency_across_formats_{sparse}_binary"
        else:
            folder = cache_folder / f"consistency_across_formats_{sparse}.zarr"
        if folder is not None and folder.exists():
            shutil.rmtree(folder)

        sorting_analyzer = create_sorting_analyzer(
            sorting, recording, format=fmt, folder=folder, sparse=sparse, sparsity=None
        )
        sorting_analyzer.compute("random_spikes", max_spikes_per_unit=50, seed=2205)
        sorting_analyzer.compute("waveforms", **job_kwargs)
        sorting_analyzer.compute("templates", operators=["average", "std"])
        analyzers[fmt] = sorting_analyzer

    # waveforms and templates must be identical across formats
    wfs_mem = np.asarray(analyzers["memory"].get_extension("waveforms").get_data())
    for fmt in ["binary_folder", "zarr"]:
        wfs = np.asarray(analyzers[fmt].get_extension("waveforms").get_data())
        assert np.array_equal(wfs, wfs_mem), f"waveforms differ for format {fmt}"
        for operator in ["average", "std"]:
            template_mem = analyzers["memory"].get_extension("templates").get_templates(operator=operator)
            template_fmt = analyzers[fmt].get_extension("templates").get_templates(operator=operator)
            assert np.allclose(template_fmt, template_mem), f"templates '{operator}' differ for format {fmt}"

    # the files saved on disk must match the in-memory waveforms
    binary_waveforms = np.load(analyzers["binary_folder"].folder / "extensions" / "waveforms" / "waveforms.npy")
    assert np.array_equal(binary_waveforms, wfs_mem)

    zarr_root = zarr.open(str(analyzers["zarr"].folder), mode="r")
    zarr_waveforms = zarr_root["extensions"]["waveforms"]["waveforms"][:]
    assert np.array_equal(zarr_waveforms, wfs_mem)


@pytest.mark.parametrize("format", ["memory", "binary_folder", "zarr"])
@pytest.mark.parametrize("sparse", [True, False])
def test_ComputeTemplates(format, sparse, create_cache_folder):
    cache_folder = create_cache_folder
    sorting_analyzer = get_sorting_analyzer(cache_folder, format=format, sparse=sparse)

    sorting_analyzer.compute("random_spikes", max_spikes_per_unit=50, seed=2205)

    job_kwargs = dict(n_jobs=2, chunk_duration="1s", progress_bar=True)

    with pytest.raises(ValueError):
        # This require "waveforms first and should trig an error
        sorting_analyzer.compute("templates", operators=["median"])

    with pytest.raises(ValueError):
        # This require "waveforms first and should trig an error
        sorting_analyzer.compute("templates", operators=[("percentile", 95.0)])

    ## without waveforms
    temp_ext = sorting_analyzer.compute("templates", operators=["average", "std"], **job_kwargs)

    fast_avg = temp_ext.get_templates(operator="average")
    fast_std = temp_ext.get_templates(operator="std")

    # with waveforms

    sorting_analyzer.compute("waveforms", **job_kwargs)

    # compute some operators
    sorting_analyzer.compute(
        "templates",
        operators=[
            "average",
            "std",
            ("percentile", 95.0),
        ],
    )

    # ask for more operator later
    temp_ext = sorting_analyzer.get_extension("templates")
    template_median = temp_ext.get_templates(operator="median")
    assert template_median is not None
    templated_per_5 = temp_ext.get_templates(operator="percentile", percentile=5.0)
    assert templated_per_5 is not None

    # they all should be in data
    data = sorting_analyzer.get_extension("templates").data
    for k in ["average", "std", "median", "percentile_5.0", "percentile_95.0"]:
        assert k in data.keys()
        assert data[k].shape[0] == sorting_analyzer.unit_ids.size
        assert data[k].shape[2] == sorting_analyzer.channel_ids.size
        assert np.any(data[k] > 0)

    if sorting_analyzer.sparsity is not None:
        sparsity_mask = sorting_analyzer.sparsity.mask
    else:
        sparsity_mask = np.ones((sorting_analyzer.unit_ids.size, sorting_analyzer.channel_ids.size), dtype=bool)
    for unit_index, unit_id in enumerate(sorting_analyzer.unit_ids):
        unit_mask = sparsity_mask[unit_index, :]
        assert np.allclose(
            fast_avg[unit_index][:, unit_mask], temp_ext.data["average"][unit_index][:, unit_mask], atol=0.01
        )
        assert np.allclose(fast_std[unit_index][:, unit_mask], temp_ext.data["std"][unit_index][:, unit_mask], atol=0.5)

    templates = temp_ext.get_templates(outputs="Templates")
    assert isinstance(templates, Templates)

    for unit_ids in (sorting_analyzer.unit_ids[::-1], sorting_analyzer.unit_ids[[3, 1]]):
        sub = sorting_analyzer.select_units(unit_ids)
        sub_ext = sub.get_extension("templates")
        for unit_id in unit_ids:
            for operator in ("average", "std"):
                np.testing.assert_array_equal(
                    sub_ext.get_unit_template(unit_id, operator=operator),
                    temp_ext.get_unit_template(unit_id, operator=operator),
                )

    # import matplotlib.pyplot as plt
    # for unit_index, unit_id in enumerate(sorting_analyzer.unit_ids):
    #     fig, ax = plt.subplots()
    #     for k in data.keys():
    #         wf0 = data[k][unit_index, :, :]
    #         ax.plot(wf0.T.flatten(), label=k)
    #     ax.plot(fast_avg[unit_index].T.flatten(), label='fast_av', ls='--', color='k')
    #     ax.plot(fast_std[unit_index].T.flatten(), label='fast_std', ls='--', color='k')
    #     ax.legend()
    # plt.show()

    _check_result_extension(sorting_analyzer, "templates", cache_folder)


def test_ComputeTemplates_with_probegroup():
    """Test `get_data` for the templates extension with `Templates` output,
    when analyzer has a probegroup rather than a probe."""
    recording, sorting = generate_ground_truth_recording(durations=[10.0], num_channels=8, num_units=4, seed=0)

    # interleaved wiring, so that the order of contacts is not the order of channels
    probegroup = ProbeGroup()
    for i in range(2):
        probe = generate_linear_probe(num_elec=4, contact_shapes="square", contact_shape_params={"width": 5})
        probe.move([i * 200, 0])
        probe.set_device_channel_indices(np.arange(4) * 2 + i)
        probegroup.add_probe(probe)
    recording.set_probegroup(probegroup)

    sorting_analyzer = create_sorting_analyzer(sorting, recording, sparse=False)
    sorting_analyzer.compute(["random_spikes", "templates"])
    ext = sorting_analyzer.get_extension("templates")
    for templates in (ext.get_data(outputs="Templates"), ext.get_templates(outputs="Templates")):
        np.testing.assert_array_equal(templates.get_channel_locations(), sorting_analyzer.get_channel_locations())
        assert np.all(templates.probe.contact_shapes == "square")

    # aggregated recordings can have probes with the same contact positions
    recordings = []
    for channel_ids in (recording.channel_ids[:4], recording.channel_ids[4:]):
        sub_recording = recording.select_channels(channel_ids)
        probe = generate_linear_probe(num_elec=4)
        probe.set_device_channel_indices(np.arange(4))
        sub_recording.set_probe(probe)
        recordings.append(sub_recording)
    sorting_analyzer = create_sorting_analyzer(sorting, aggregate_channels(recordings), sparse=False)
    sorting_analyzer.compute(["random_spikes", "templates"])
    with pytest.raises(ValueError, match="Contact positions must be unique"):
        sorting_analyzer.get_extension("templates").get_data(outputs="Templates")


@pytest.mark.parametrize("format", ["memory", "binary_folder", "zarr"])
@pytest.mark.parametrize("sparse", [True, False])
def test_ComputeNoiseLevels(format, sparse, create_cache_folder):
    cache_folder = create_cache_folder
    sorting_analyzer = get_sorting_analyzer(cache_folder, format=format, sparse=sparse)

    sorting_analyzer.compute("noise_levels")
    print(sorting_analyzer)

    noise_levels = sorting_analyzer.get_extension("noise_levels").data["noise_levels"]
    assert noise_levels.shape[0] == sorting_analyzer.channel_ids.size


def test_get_children_dependencies():
    extensions = {"random_spikes": {}, "waveforms": {}, "templates": {}}
    rs_children = _get_children_dependencies("random_spikes", extensions)
    assert "waveforms" in rs_children
    assert "templates" in rs_children
    assert rs_children.index("waveforms") < rs_children.index("templates")

    # "templates" depends on "random_spikes|waveforms": both alternatives are parents
    assert _get_children_dependencies("waveforms", extensions) == ["templates"]
    # children not computed are not returned
    assert _get_children_dependencies("random_spikes", {"random_spikes": {}}) == []


def test_get_children_dependencies_unknown_extension():
    # for example a saved custom extension that is not imported
    extensions = {"random_spikes": {}, "unknown_extension": {}, "waveforms": {}}
    with pytest.warns(UserWarning, match="unknown_extension"):
        assert _get_children_dependencies("random_spikes", extensions) == ["waveforms"]


def test_get_children_dependencies_optional():
    import spikeinterface.metrics  # noqa: F401 registers quality_metrics

    # quality_metrics only optionally depends on spike_amplitudes, through its metrics
    extensions = {"spike_amplitudes": {}, "quality_metrics": {"metric_names": ["amplitude_cutoff"]}}
    assert _get_children_dependencies("spike_amplitudes", extensions) == ["quality_metrics"]
    extensions["quality_metrics"] = {"metric_names": ["firing_rate"]}
    assert _get_children_dependencies("spike_amplitudes", extensions) == []


def test_delete_on_recompute(create_cache_folder):
    cache_folder = create_cache_folder
    sorting_analyzer = get_sorting_analyzer(cache_folder, format="memory", sparse=False)
    sorting_analyzer.compute("random_spikes")
    sorting_analyzer.compute("waveforms")
    sorting_analyzer.compute("templates")

    # re compute random_spikes should delete waveforms and templates
    with pytest.warns(UserWarning, match="Deleted extensions"):
        sorting_analyzer.compute("random_spikes")
    assert sorting_analyzer.get_extension("templates") is None
    assert sorting_analyzer.get_extension("waveforms") is None

    # metric extensions only lose the metrics depending on the recomputed extension
    import spikeinterface.metrics  # noqa: F401 registers quality_metrics
    from spikeinterface.core import load_sorting_analyzer

    sorting_analyzer = get_sorting_analyzer(cache_folder, format="binary_folder", sparse=False)
    sorting_analyzer.compute(
        {
            "random_spikes": {},
            "templates": {},
            "noise_levels": {},
            "quality_metrics": {"metric_names": ["snr", "firing_rate"]},
        }
    )
    with pytest.warns(UserWarning, match="Removed metrics"):
        sorting_analyzer.compute("noise_levels")
    for analyzer in (sorting_analyzer, load_sorting_analyzer(sorting_analyzer.folder)):
        qm = analyzer.get_extension("quality_metrics")
        assert qm.params["metric_names"] == ["firing_rate"]
        assert list(qm.get_data().columns) == ["firing_rate"]

    # if all metrics depend on it, the extension is deleted
    sorting_analyzer.compute("quality_metrics", metric_names=["snr"], delete_existing_metrics=True)
    sorting_analyzer.compute("noise_levels")
    assert sorting_analyzer.get_extension("quality_metrics") is None


def test_compute_several(create_cache_folder):
    cache_folder = create_cache_folder
    sorting_analyzer = get_sorting_analyzer(cache_folder, format="memory", sparse=False)

    # should raise an error since waveforms depends on random_spikes, which isn't calculated
    with pytest.raises(AssertionError):
        sorting_analyzer.compute(["waveforms"])

    # check that waveforms are calculated
    sorting_analyzer.compute(["random_spikes", "waveforms"])
    waveform_data = sorting_analyzer.get_extension("waveforms").get_data()
    assert waveform_data is not None

    sorting_analyzer.delete_extension("waveforms")
    sorting_analyzer.delete_extension("random_spikes")

    # check that waveforms are calculated as before, even when parent is after child
    sorting_analyzer.compute(["waveforms", "random_spikes"])
    assert np.all(waveform_data == sorting_analyzer.get_extension("waveforms").get_data())


if __name__ == "__main__":
    cache_folder = Path(__file__).resolve().parents[4] / "cache_folder" / "core"
    # test_ComputeWaveforms(format="memory", sparse=True, create_cache_folder=cache_folder)
    # test_ComputeWaveforms(format="memory", sparse=False, create_cache_folder=cache_folder)
    # test_ComputeWaveforms(format="binary_folder", sparse=True, create_cache_folder=cache_folder)
    # test_ComputeWaveforms(format="binary_folder", sparse=False, create_cache_folder=cache_folder)
    # test_ComputeWaveforms(format="zarr", sparse=True, create_cache_folder=cache_folder)
    # test_ComputeWaveforms(format="zarr", sparse=False, create_cache_folder=cache_folder)
    # test_ComputeRandomSpikes(format="memory", sparse=True, create_cache_folder=cache_folder)
    test_ComputeRandomSpikes(format="binary_folder", sparse=False, create_cache_folder=cache_folder)
    test_ComputeTemplates(format="memory", sparse=True, create_cache_folder=cache_folder)
    test_ComputeNoiseLevels(format="memory", sparse=False, create_cache_folder=cache_folder)

    # test_get_children_dependencies()
    # test_delete_on_recompute(cache_folder)
