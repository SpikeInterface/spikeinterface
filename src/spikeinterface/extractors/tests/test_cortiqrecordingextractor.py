import numpy as np
import probeinterface
import pytest

from spikeinterface.core import load
from spikeinterface.extractors import read_cortiq

METADATA_ROWS = {
    "sampling_frequency [Hz]": "20000",
    "probe_type": "M0001",
    "electrodes_number": "4",
    "user_aux_number": "2",
    "bin_data_type [µV]": "int16",
    "cux_data_type [digital levels]": "uint16",
    "shanks_number": "1",
    "electrodes_position [µm]": "(1:0.0)(2:27.0)(3:0.30)(4:27.30)",
}


def write_cortiq_folder(folder_path, data, aux):
    folder_path.mkdir()
    rows = "".join(
        f'<tr><td class="col-key"><b>{key}</b></td><td class="col-value">{value}</td></tr>'
        for key, value in METADATA_ROWS.items()
    )
    html = f'<html><body><table class="region-table"><tr><td colspan="2">info</td></tr>{rows}</table></body></html>'
    (folder_path / "rec_metadata.html").write_text(html, encoding="utf-8-sig")
    data.tofile(folder_path / "rec_data.bin")
    aux.tofile(folder_path / "rec_user_aux.cux")


def test_cortiq_streams(tmp_path, monkeypatch):
    data = np.arange(100 * 4, dtype="int16").reshape(100, 4)
    aux = np.full((100, 2), 2048, dtype="uint16")
    folder_path = tmp_path / "rec.crtq"
    write_cortiq_folder(folder_path, data, aux)

    # avoid downloading the probe from the probeinterface library
    probe = probeinterface.generate_linear_probe(num_elec=4)
    monkeypatch.setattr(probeinterface, "get_probe", lambda manufacturer, probe_name: probe)

    recording = read_cortiq(folder_path)
    assert recording.get_sampling_frequency() == 20000.0
    assert np.array_equal(recording.get_traces(), data)
    assert recording.get_binary_description()["file_paths"][0].endswith("rec_data.bin")
    # _kwargs is overridden by the extractor: check that the recording can be rebuilt from its dict
    assert np.array_equal(load(recording.to_dict()).get_traces(), data)

    recording_aux = read_cortiq(folder_path, stream_name="aux")
    assert recording_aux.get_num_channels() == 2
    assert np.array_equal(recording_aux.get_traces(), aux)
    assert not recording_aux.has_scaleable_traces()


def test_cortiq_probe_from_metadata(tmp_path, monkeypatch):
    folder_path = tmp_path / "rec.crtq"
    write_cortiq_folder(folder_path, np.zeros((10, 4), dtype="int16"), np.zeros((10, 2), dtype="uint16"))

    def probe_not_in_library(manufacturer, probe_name):
        raise FileNotFoundError(probe_name)

    monkeypatch.setattr(probeinterface, "get_probe", probe_not_in_library)

    with pytest.warns(UserWarning, match="metadata"):
        recording = read_cortiq(folder_path)
    assert np.array_equal(recording.get_channel_locations(), [[0, 0], [27, 0], [0, 30], [27, 30]])
