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

        # aux are kept in ADC levels, with no conversion
        gain_to_uV = offset_to_uV = None
        # data are already stored in uV
        if stream_name == "data":
            gain_to_uV, offset_to_uV = 1.0, 0.0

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
            offset_to_uV=offset_to_uV,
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
            probe = get_cortiq_probe(metadata)
            if probe is not None:
                self.set_probe(probe)

        self._kwargs = {"folder_path": str(folder_path.absolute()), "stream_name": stream_name}

    def get_binary_description(self):
        return dict(self._binary_description)


read_cortiq = define_function_from_class(source_class=CortiQRecordingExtractor, name="read_cortiq")


##############################################
# HELPER FUNCTIONS
##############################################


def get_cortiq_probe(metadata: dict):
    """
    Get the probe of a CortiQ recording.

    The probe is loaded from the probeinterface library. If the model is not in the library,
    it is built from the electrode positions in the metadata.

    Parameters
    ----------
    metadata : dict
        The recording metadata, as returned by `parse_cortiq_metadata()`.

    Returns
    -------
    probe : Probe | None
        The probe, or None if it is neither in the library nor in the metadata.
    """
    from probeinterface import get_probe

    probe_type = metadata.get("probe_type", "")
    match = re.match(r"\s*(M\d{4})", probe_type.upper())
    probe_name = match.group(1) if match else probe_type.strip()
    try:
        probe = get_probe(manufacturer="corticale", probe_name=probe_name)
    except Exception:
        probe = _probe_from_metadata(metadata, probe_name)
        if probe is None:
            warnings.warn(
                f"Could not load probe '{probe_name}' from the probeinterface library or from the metadata. "
                "Probe needs to be linked manually with recording.set_probe()"
            )
            return None
        warnings.warn(
            f"Probe '{probe_name}' not found in the probeinterface library: "
            "it is built from the electrode positions in the metadata."
        )
    probe.set_device_channel_indices(np.arange(probe.get_contact_count()))
    return probe


def _probe_from_metadata(metadata: dict, probe_name: str):
    from probeinterface import Probe

    # e.g. "(1:0.0)(2:27.0)(3:0.30)": (electrode number:x.y), in um
    electrodes = re.findall(r"\((\d+):(-?\d+)\.(-?\d+)\)", metadata.get("electrodes_position", ""))
    num_electrodes = int(metadata.get("electrodes_number", 0))
    if num_electrodes == 0 or len(electrodes) != num_electrodes:
        return None
    electrodes = sorted((int(number), float(x), float(y)) for number, x, y in electrodes)
    positions = [[x, y] for _, x, y in electrodes]

    # electrodes are numbered shank by shank
    num_shanks = int(metadata.get("shanks_number", 1))
    shank_ids = None
    if num_shanks > 1:
        shank_ids = [str(i * num_shanks // num_electrodes) for i in range(num_electrodes)]

    probe = Probe(ndim=2, si_units="um", model_name=probe_name, manufacturer="corticale")
    # SiNAPS electrodes are 15 um squares
    probe.set_contacts(positions=positions, shapes="square", shape_params={"width": 15}, shank_ids=shank_ids)
    probe.set_contact_ids([str(i) for i in range(num_electrodes)])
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
