import os

import numpy as np
import pytest

from spikeinterface.core import generate_recording
from spikeinterface.preprocessing import drop_page_cache


@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="os.posix_fadvise is only available on Linux")
def test_drop_page_cache(tmp_path):
    recording = generate_recording(num_channels=4, durations=[2.0, 1.0])
    binary_recording = recording.save(folder=tmp_path / "binary")

    dropped_recording = drop_page_cache(binary_recording)
    for segment_index in range(binary_recording.get_num_segments()):
        np.testing.assert_array_equal(
            dropped_recording.get_traces(segment_index=segment_index),
            binary_recording.get_traces(segment_index=segment_index),
        )

    # test it's binary
    assert dropped_recording.is_binary_compatible()
    assert dropped_recording.get_binary_description() == binary_recording.get_binary_description()

    with pytest.raises(AssertionError):
        drop_page_cache(recording)
