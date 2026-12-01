import re
import warnings
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

from spikeinterface.core import BinaryRecordingExtractor
from spikeinterface.core.core_tools import define_function_from_class


class CortiQRecordingExtractor(BinaryRecordingExtractor):
    """
    Recording extractor for the Corticale CortiQ system.

    A CortiQ recording is a `.crtq` folder holding one binary file per stream and a
    `<name>_metadata.html` file with the acquisition parameters.

    Parameters
    ----------
    folder_path : str | Path
        Path to the `.crtq` folder.
    stream_name : "data" | "aux", default: "data"
        The stream to load. "data" loads the electrode signals (`<name>_data.bin`, in uV),
        "aux" loads the user auxiliary inputs (`<name>_user_aux.cux`, in ADC levels).
        The probe is attached to the "data" stream only.
    """

    STREAMS = {
        "data": dict(suffix="_data.bin", num_channels_key="electrodes_number", dtype_key="bin_data_type"),
        "aux": dict(suffix="_user_aux.cux", num_channels_key="user_aux_number", dtype_key="cux_data_type"),
    }

    def __init__(self, folder_path: str | Path, stream_name: str = "data"):
        if stream_name not in self.STREAMS:
            raise ValueError(f"'stream_name' should be one of {list(self.STREAMS)}, but got '{stream_name}'")
        stream = self.STREAMS[stream_name]

        folder_path = Path(folder_path)
        metadata_file = _find_metadata_file(folder_path)
        metadata = parse_cortiq_metadata(metadata_file)

        base_name = metadata_file.name[: -len("_metadata.html")]
        file_path = folder_path / f"{base_name}{stream['suffix']}"
        if not file_path.is_file():
            raise FileNotFoundError(f"Stream '{stream_name}' not found: {file_path}")

        num_channels = int(_get_required(metadata, stream["num_channels_key"]))
        dtype = _get_required(metadata, stream["dtype_key"])
        sampling_frequency = float(_get_required(metadata, "sampling_frequency"))

        # data are already stored in uV
        if stream_name == "data":
            gain_to_uV = 1.0

        # aux are ADC levels on the 1.8 V auxiliary reference
        if stream_name == "aux":
            gain_to_uV = _get_aux_gain_to_uV(metadata)

        time_axis = 0
        file_offset = 0
        BinaryRecordingExtractor.__init__(
            self,
            file_paths=[file_path],
            sampling_frequency=sampling_frequency,
            num_channels=num_channels,
            dtype=dtype,
            time_axis=time_axis,
            file_offset=file_offset,
            gain_to_uV=gain_to_uV,
            offset_to_uV=0.0,
        )
        # kept apart because _kwargs is replaced below
        self._binary_description = dict(
            file_paths=[str(file_path.absolute())],
            dtype=np.dtype(dtype),
            num_channels=num_channels,
            time_axis=time_axis,
            file_offset=file_offset,
        )

        if stream_name == "data":
            probe = get_cortiq_probe(metadata.get("probe_type", ""))
            if probe is not None:
                self.set_probe(probe)

        self._kwargs = {"folder_path": str(folder_path.absolute()), "stream_name": stream_name}

    def get_binary_description(self):
        return dict(self._binary_description)


read_cortiq = define_function_from_class(source_class=CortiQRecordingExtractor, name="read_cortiq")


##############################################
# HELPER FUNCTIONS
##############################################


def get_cortiq_probe(probe_type: str):
    """
    Get the probe of a CortiQ recording from the probeinterface library.

    Parameters
    ----------
    probe_type : str
        The "probe_type" metadata field, e.g. "M0004".

    Returns
    -------
    probe : Probe | None
        The probe, or None if it could not be found in the library.
    """
    from probeinterface import get_probe

    match = re.match(r"\s*(M\d{4})", str(probe_type).upper())
    probe_name = match.group(1) if match else str(probe_type).strip()
    try:
        probe = get_probe(manufacturer="corticale", probe_name=probe_name)
    except Exception:
        warnings.warn(
            f"Could not load probe '{probe_name}' from the probeinterface library. "
            "Probe needs to be linked manually with recording.set_probe()"
        )
        return None
    probe.set_device_channel_indices(np.arange(probe.get_contact_count()))
    return probe


def parse_cortiq_metadata(file_path: str | Path) -> dict:
    """
    Read the key/value pairs of a CortiQ `<name>_metadata.html` file.

    Keys are lower-cased and their unit suffix is dropped, e.g. "sampling_frequency [Hz]"
    becomes "sampling_frequency". When a key appears more than once, the first value is kept.

    Parameters
    ----------
    file_path : str | Path
        Path to the metadata file.

    Returns
    -------
    metadata : dict
        The metadata values, as strings.
    """
    parser = _MetadataTableParser()
    # the metadata file is written as UTF-8 with BOM
    parser.feed(Path(file_path).read_text(encoding="utf-8-sig"))
    metadata = {}
    for key, value in parser.rows:
        key = re.sub(r"\s*\[.*?\]\s*$", "", key).strip().lower()
        metadata.setdefault(key, value.strip())
    return metadata


def _find_metadata_file(folder_path: Path) -> Path:
    metadata_files = sorted(folder_path.glob("*_metadata.html"))
    if len(metadata_files) != 1:
        raise ValueError(f"Expected one '*_metadata.html' file in {folder_path}, found {len(metadata_files)}")
    return metadata_files[0]


def _get_aux_gain_to_uV(metadata: dict) -> float:
    """Return the aux gain in uV per ADC level."""
    # 1.0.0 metadata store the reference and the number of levels
    if "dac_voltage_ref" in metadata:
        adc_levels = float(_get_required(metadata, "adc_levels_number"))
        return float(metadata["dac_voltage_ref"]) * 1e6 / adc_levels
    # 1.0 metadata only store the factor, in mV per level
    return float(_get_required(metadata, "conversion_factor_aux")) * 1e3


def _get_required(metadata: dict, key: str) -> str:
    if key not in metadata:
        raise ValueError(f"Missing '{key}' in CortiQ metadata. Available keys: {list(metadata.keys())}")
    return metadata[key]


class _MetadataTableParser(HTMLParser):
    """Collects the text of every two-cell table row: (key, value)."""

    def __init__(self):
        super().__init__()
        self.rows = []
        self._cells = None
        self._in_cell = False

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._cells = []
        elif tag == "td" and self._cells is not None:
            self._cells.append("")
            self._in_cell = True

    def handle_endtag(self, tag):
        if tag == "td":
            self._in_cell = False
        elif tag == "tr" and self._cells is not None:
            if len(self._cells) == 2:
                self.rows.append(tuple(self._cells))
            self._cells = None

    def handle_data(self, data):
        if self._in_cell:
            self._cells[-1] += data
