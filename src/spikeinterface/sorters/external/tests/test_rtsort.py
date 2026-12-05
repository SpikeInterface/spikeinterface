import unittest
import numpy as np
import pytest

from spikeinterface.core import generate_sorting
from spikeinterface.sorters import RTSortSorter
from spikeinterface.sorters.tests.common_tests import SorterCommonTestSuite


@pytest.mark.skipif(not RTSortSorter.is_installed(), reason="rt-sort not installed")
class RTSortSorterCommonTestSuite(SorterCommonTestSuite, unittest.TestCase):
    SorterClass = RTSortSorter


def test_rtsort_get_result_from_folder(tmp_path):
    # reading the result does not need rt-sort: the wrapper saves a NumpySorting in "rt_sorting"
    sorting = generate_sorting(num_units=3, durations=[1.0], seed=0)
    sorting.save(folder=tmp_path / "rt_sorting")
    result = RTSortSorter._get_result_from_folder(tmp_path)
    assert np.array_equal(result.unit_ids, sorting.unit_ids)
    assert np.array_equal(result.to_spike_vector(), sorting.to_spike_vector())


if __name__ == "__main__":
    test = RTSortSorterCommonTestSuite()
    test.setUp()
    test.test_with_run()
