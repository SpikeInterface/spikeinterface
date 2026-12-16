import pickle

import numpy as np

from spikeinterface.core.testing import check_sortings_equal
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
