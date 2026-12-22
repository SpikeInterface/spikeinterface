import pickle

import numpy as np

from spikeinterface.core import create_sorting_analyzer, generate_ground_truth_recording
from spikeinterface.core.testing import check_sortings_equal
from spikeinterface.exporters import export_to_phy
from spikeinterface.extractors import read_kilosort, read_phy


def test_phy_kilosort_kwargs_round_trip(tmp_path):
    # unit 2 is listed in the tsv files but has no spikes
    np.save(tmp_path / "spike_times.npy", np.array([1, 2, 3, 4], dtype="int64"))
    np.save(tmp_path / "spike_clusters.npy", np.array([0, 0, 1, 1]))
    np.save(tmp_path / "channel_map.npy", np.array([0, 1]))
    templates = np.zeros((3, 5, 2))
    templates[:, 2, 1] = 1.0
    np.save(tmp_path / "templates.npy", templates)
    (tmp_path / "params.py").write_text("sample_rate = 30000.0\nn_channels_dat = 2\ndat_path = 'x'\ndtype = 'int16'\n")
    (tmp_path / "cluster_group.tsv").write_text("cluster_id\tgroup\n0\tgood\n1\tmua\n2\tunsorted\n")
    (tmp_path / "cluster_snr.tsv").write_text("cluster_id\tsnr\n0\t1.0\n1\t2.0\n2\t3.0\n")

    sortings = [
        read_kilosort(tmp_path, remove_empty_units=False, channel_ids=["a", "b"]),
        read_phy(tmp_path, load_all_cluster_properties=False),
    ]
    for sorting in sortings:
        # pickle rebuilds the object from its kwargs only, without copying the properties
        for copy in (sorting.clone(), pickle.loads(pickle.dumps(sorting))):
            assert np.array_equal(copy.unit_ids, sorting.unit_ids)
            check_sortings_equal(sorting, copy, check_properties=True)


def test_read_phy_string_si_unit_ids_round_trip(tmp_path):
    recording, sorting = generate_ground_truth_recording(durations=[5.0], num_channels=4, num_units=2, seed=0)
    sorting = sorting.rename_units(["unitA", "unitB"])
    analyzer = create_sorting_analyzer(sorting, recording, sparse=False)
    analyzer.compute(["random_spikes", "templates"])

    phy_folder = tmp_path / "phy"
    export_to_phy(analyzer, phy_folder, compute_pc_features=False, compute_amplitudes=False, verbose=False)

    loaded = read_phy(phy_folder)
    assert list(loaded.unit_ids) == ["unitA", "unitB"]
    assert np.issubdtype(loaded.unit_ids.dtype, np.character)
    check_sortings_equal(sorting, loaded, check_properties=False)
    spike_vector = loaded.to_spike_vector()
    assert spike_vector.size == sorting.count_total_num_spikes()
    assert np.array_equal(spike_vector, sorting.to_spike_vector())


def test_read_phy_string_si_unit_ids_missing_and_duplicate(tmp_path):
    np.save(tmp_path / "spike_times.npy", np.array([10, 20, 30, 40], dtype="int64"))
    np.save(tmp_path / "spike_clusters.npy", np.array([0, 1, 2, 3]))
    np.save(tmp_path / "channel_map.npy", np.array([0, 1]))
    np.save(tmp_path / "templates.npy", np.zeros((4, 5, 2)))
    (tmp_path / "params.py").write_text("sample_rate = 30000.0\nn_channels_dat = 2\ndat_path = 'x'\ndtype = 'int16'\n")
    (tmp_path / "cluster_group.tsv").write_text("cluster_id\tgroup\n0\tgood\n1\tmua\n2\tgood\n3\tunsorted\n")
    (tmp_path / "cluster_si_unit_ids.tsv").write_text("cluster_id\tsi_unit_id\n0\tphy0\n1\tdup\n2\tdup\n3\t\n")

    loaded = read_phy(tmp_path)
    assert list(loaded.unit_ids) == ["phy0", "phy1", "phy2", "phy3"]
    assert np.array_equal(loaded.get_unit_spike_train("phy0"), [10])
    assert np.array_equal(loaded.get_unit_spike_train("phy1"), [20])
    assert np.array_equal(loaded.get_unit_spike_train("phy2"), [30])
    assert np.array_equal(loaded.get_unit_spike_train("phy3"), [40])
    spike_vector = loaded.to_spike_vector()
    assert list(spike_vector["unit_index"]) == [0, 1, 2, 3]


def test_read_phy_numeric_si_unit_ids_missing_and_duplicate(tmp_path):
    np.save(tmp_path / "spike_times.npy", np.array([10, 20, 30, 40], dtype="int64"))
    np.save(tmp_path / "spike_clusters.npy", np.array([0, 1, 2, 3]))
    np.save(tmp_path / "channel_map.npy", np.array([0, 1]))
    np.save(tmp_path / "templates.npy", np.zeros((4, 5, 2)))
    (tmp_path / "params.py").write_text("sample_rate = 30000.0\nn_channels_dat = 2\ndat_path = 'x'\ndtype = 'int16'\n")
    (tmp_path / "cluster_group.tsv").write_text("cluster_id\tgroup\n0\tgood\n1\tmua\n2\tgood\n3\tunsorted\n")
    (tmp_path / "cluster_si_unit_ids.tsv").write_text("cluster_id\tsi_unit_id\n0\t5\n1\t6\n2\t6\n3\t\n")

    loaded = read_phy(tmp_path)
    assert np.issubdtype(loaded.unit_ids.dtype, np.integer)
    assert list(loaded.unit_ids) == [5, 7, 8, 9]
    assert np.array_equal(loaded.get_unit_spike_train(5), [10])
    assert np.array_equal(loaded.get_unit_spike_train(7), [20])
    assert np.array_equal(loaded.get_unit_spike_train(8), [30])
    assert np.array_equal(loaded.get_unit_spike_train(9), [40])
