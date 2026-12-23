from pathlib import Path
from typing import List, Optional, Literal, Dict, BinaryIO
import sys
import warnings
import importlib.util

import numpy as np
from probeinterface import Probe, ProbeGroup

from spikeinterface import get_global_tmp_folder
from spikeinterface.core import (
    BaseRecording,
    BaseRecordingSegment,
    BaseSorting,
    BaseSortingSegment,
    ChannelSparsity,
    ComputeRandomSpikes,
    ComputeTemplates,
    SortingAnalyzer,
    generate_ground_truth_recording,
    get_default_analyzer_extension_params,
)
from spikeinterface.core.base import minimum_spike_dtype
from spikeinterface.core.core_tools import define_function_from_class

if importlib.util.find_spec("pynwb") is not None:
    HAVE_PYNWB = True
else:
    HAVE_PYNWB = False


def read_file_from_backend(
    *,
    file_path: str | Path | None,
    file: BinaryIO | None = None,
    stream_mode: Literal["ffspec", "remfile"] | None = None,
    cache: bool = False,
    stream_cache_path: str | Path | None = None,
    storage_options: dict | None = None,
):
    """
    Reads a file from a hdf5 or zarr backend.
    """
    if stream_mode == "fsspec":
        import h5py
        import fsspec
        from fsspec.implementations.cached import CachingFileSystem

        assert file_path is not None, "file_path must be specified when using stream_mode='fsspec'"

        fsspec_file_system = fsspec.filesystem("http")

        if cache:
            stream_cache_path = stream_cache_path if stream_cache_path is not None else str(get_global_tmp_folder())
            caching_file_system = CachingFileSystem(
                fs=fsspec_file_system,
                cache_storage=str(stream_cache_path),
            )
            ffspec_file = caching_file_system.open(path=file_path, mode="rb")
        else:
            ffspec_file = fsspec_file_system.open(file_path, "rb")

        if _is_hdf5_file(ffspec_file):
            open_file = h5py.File(ffspec_file, "r")
        else:
            raise RuntimeError(f"{file_path} is not a valid HDF5 file!")

    elif stream_mode == "remfile":
        import remfile
        import h5py

        assert file_path is not None, "file_path must be specified when using stream_mode='remfile'"
        rfile = remfile.File(file_path)
        if _is_hdf5_file(rfile):
            open_file = h5py.File(rfile, "r")
        else:
            raise RuntimeError(f"{file_path} is not a valid HDF5 file!")

    elif stream_mode == "zarr":
        import zarr

        open_file = zarr.open(file_path, mode="r", storage_options=storage_options)

    elif file_path is not None:  # local
        file_path = str(Path(file_path).resolve())
        backend = _get_backend_from_local_file(file_path)
        if backend == "zarr":
            import zarr

            open_file = zarr.open(file_path, mode="r")
        else:
            import h5py

            open_file = h5py.File(name=file_path, mode="r")
    else:
        import h5py

        assert file is not None, "Both file_path and file are None"
        open_file = h5py.File(file, "r")

    return open_file


def read_nwbfile(
    *,
    backend: Literal["hdf5", "zarr"],
    file_path: str | Path | None,
    file: BinaryIO | None = None,
    stream_mode: Literal["ffspec", "remfile", "zarr"] | None = None,
    cache: bool = False,
    stream_cache_path: str | Path | None = None,
    storage_options: dict | None = None,
) -> "NWBFile":
    """
    Read an NWB file and return the NWBFile object.

    Parameters
    ----------
    file_path : Path, str or None
        The path to the NWB file. Either provide this or file.
    file : file-like object or None
        The file-like object to read from. Either provide this or file_path.
    stream_mode : "fsspec" | "remfile" | None, default: None
        The streaming mode to use. If None it assumes the file is on the local disk.
    cache : bool, default: False
        If True, the file is cached in the file passed to stream_cache_path
        if False, the file is not cached.
    stream_cache_path : str or None, default: None
        The path to the cache storage, when default to None it uses the a temporary
        folder.
    Returns
    -------
    nwbfile : NWBFile
        The NWBFile object.

    Notes
    -----
    This function can stream data from the "fsspec", and "rem" protocols.


    Examples
    --------
    >>> nwbfile = read_nwbfile(file_path="data.nwb", backend="hdf5", stream_mode="fsspec")
    """

    if file_path is not None and file is not None:
        raise ValueError("Provide either file_path or file, not both")
    if file_path is None and file is None:
        raise ValueError("Provide either file_path or file")

    if backend == "zarr" and file is None and _get_zarr_format(file_path, stream_mode, storage_options) == 2:
        from hdmf_zarr import NWBZarrV2IO

        # hdmf-zarr>=0.14 reads zarr v2 files with a separate read-only IO. Files written by hdmf-zarr<0.14
        # pickle their object references (e.g. the "group" column of the electrodes table), so pickle is allowed
        io = NWBZarrV2IO(
            path=str(file_path),
            mode="r",
            load_namespaces=True,
            allow_pickle=True,
            storage_options=storage_options,
        )
        return io.read()

    open_file = read_file_from_backend(
        file_path=file_path,
        file=file,
        stream_mode=stream_mode,
        cache=cache,
        stream_cache_path=stream_cache_path,
        storage_options=storage_options,
    )
    if backend == "hdf5":
        from pynwb import NWBHDF5IO

        io = NWBHDF5IO(file=open_file, mode="r", load_namespaces=True)
    else:
        from hdmf_zarr import NWBZarrIO

        io = NWBZarrIO(path=open_file.store, mode="r", load_namespaces=True)

    nwbfile = io.read()
    return nwbfile


def _retrieve_electrical_series_pynwb(
    nwbfile: "NWBFile", electrical_series_path: Optional[str] = None
) -> "ElectricalSeries":
    """
    Get an ElectricalSeries object from an NWBFile.

    Parameters
    ----------
    nwbfile : NWBFile
        The NWBFile object from which to extract the ElectricalSeries.
    electrical_series_path : str, default: None
        The name of the ElectricalSeries to extract. If not specified, it will return the first found ElectricalSeries
        if there's only one; otherwise, it raises an error.

    Returns
    -------
    ElectricalSeries
        The requested ElectricalSeries object.

    Raises
    ------
    ValueError
        If no acquisitions are found in the NWBFile or if multiple acquisitions are found but no electrical_series_path
        is provided.
    AssertionError
        If the specified electrical_series_path is not present in the NWBFile.
    """
    from pynwb.ecephys import ElectricalSeries

    electrical_series_dict: Dict[str, ElectricalSeries] = {}

    for item in nwbfile.all_children():
        if isinstance(item, ElectricalSeries):
            # remove data and skip first "/"
            electrical_series_key = item.data.name.replace("/data", "")[1:]
            electrical_series_dict[electrical_series_key] = item

    if electrical_series_path is not None:
        if electrical_series_path not in electrical_series_dict:
            raise ValueError(f"{electrical_series_path} not found in the NWBFile. ")
        electrical_series = electrical_series_dict[electrical_series_path]
    else:
        electrical_series_list = list(electrical_series_dict.keys())
        if len(electrical_series_list) > 1:
            raise ValueError(
                f"More than one acquisition found! You must specify 'electrical_series_path'. \n"
                f"Options in current file are: {[e for e in electrical_series_list]}"
            )
        if len(electrical_series_list) == 0:
            raise ValueError("No acquisitions found in the .nwb file.")
        electrical_series = electrical_series_dict[electrical_series_list[0]]

    return electrical_series


def _retrieve_unit_table_pynwb(nwbfile: "NWBFile", unit_table_path: Optional[str] = None) -> "Units":
    """
    Get an Units object from an NWBFile.
    Units tables can be either the main unit table (nwbfile.units) or in the processing module.

    Parameters
    ----------
    nwbfile : NWBFile
        The NWBFile object from which to extract the Units.
    unit_table_path : str, default: None
        The path of the Units to extract. If not specified, it will return the first found Units
        if there's only one; otherwise, it raises an error.

    Returns
    -------
    Units
        The requested Units object.

    Raises
    ------
    ValueError
        If no unit tables are found in the NWBFile or if multiple unit tables are found but no unit_table_path
        is provided.
    AssertionError
        If the specified unit_table_path is not present in the NWBFile.
    """
    from pynwb.misc import Units

    unit_table_dict: Dict[str:Units] = {}

    for item in nwbfile.all_children():
        if isinstance(item, Units):
            # retrieve name of "id" column and skip first "/"
            unit_table_key = item.id.data.name.replace("/id", "")[1:]
            unit_table_dict[unit_table_key] = item

    if unit_table_path is not None:
        if unit_table_path not in unit_table_dict:
            raise ValueError(f"{unit_table_path} not found in the NWBFile. ")
        unit_table = unit_table_dict[unit_table_path]
    else:
        unit_table_list: List[Units] = list(unit_table_dict.keys())

        if len(unit_table_list) > 1:
            raise ValueError(
                f"More than one unit table found! You must specify 'unit_table_list_name'. \n"
                f"Options in current file are: {[e for e in unit_table_list]}"
            )
        if len(unit_table_list) == 0:
            raise ValueError("No unit table found in the .nwb file.")
        unit_table = unit_table_dict[unit_table_list[0]]

    return unit_table


def _is_hdf5_file(filename_or_file):
    if isinstance(filename_or_file, (str, Path)):
        import h5py

        filename = str(filename_or_file)
        is_hdf5 = h5py.h5f.is_hdf5(filename.encode("utf-8"))
    else:
        file_signature = filename_or_file.read(8)
        # Source of the magic number https://docs.hdfgroup.org/hdf5/develop/_f_m_t3.html
        is_hdf5 = file_signature == b"\x89HDF\r\n\x1a\n"

    return is_hdf5


def _get_backend_from_local_file(file_path: str | Path) -> str:
    """
    Returns the file backend from a file path ("hdf5", "zarr")

    Parameters
    ----------
    file_path : str or Path
        The path to the file.

    Returns
    -------
    backend : str
        The file backend ("hdf5", "zarr")
    """
    file_path = Path(file_path)
    if file_path.is_file():
        if _is_hdf5_file(file_path):
            backend = "hdf5"
        else:
            raise RuntimeError(f"{file_path} is not a valid HDF5 file!")
    elif file_path.is_dir():
        # The root metadata file is checked instead of opening the folder, because zarr>=3 cannot open
        # the consolidated metadata of the zarr v2 files written by hdmf-zarr<0.14
        if _get_zarr_format(file_path) is None:
            raise RuntimeError(f"{file_path} is not a valid Zarr folder!")
        backend = "zarr"
    else:
        raise RuntimeError(f"File {file_path} is not an existing file or folder!")
    return backend


def _zarr_group_child_names(group):
    """
    Return the names of the immediate children of a zarr group without parsing their metadata.

    zarr-python 3.x eagerly reads and validates every child's metadata when iterating
    ``group.keys()``. Some arrays written by hdmf-zarr (e.g. variable-length string columns
    with an integer ``fill_value``) cannot be parsed by zarr-python 3.x and make the whole
    iteration fail. Listing the store directly avoids touching the children's metadata.
    """
    if hasattr(group, "store_path"):  # zarr v3
        from zarr.core.sync import sync

        async def _collect():
            return [key async for key in group.store.list_dir(group.path)]

        # Filter out this group's own metadata files (".zgroup", ".zattrs", "zarr.json", ...).
        # list_dir does not guarantee an order, so sort for deterministic traversal (matches h5py).
        names = [name for name in sync(_collect()) if not name.startswith(".") and name != "zarr.json"]
        return sorted(names)
    else:  # zarr v2
        return list(group.keys())


def _get_zarr_format(file_path: str | Path, stream_mode=None, storage_options: dict | None = None) -> int | None:
    """
    Return the zarr format (2 or 3) of a zarr folder, local or streamed with stream_mode="zarr", from its
    root metadata file, or None if the folder is not a zarr group.
    """
    if stream_mode == "zarr":
        import fsspec

        file_system, root = fsspec.core.url_to_fs(str(file_path), **(storage_options or {}))
        root = root.rstrip("/")
        exists = lambda name: file_system.exists(f"{root}/{name}")
    elif stream_mode is None:
        folder_path = Path(file_path)
        exists = lambda name: (folder_path / name).is_file()
    else:
        return None
    if exists("zarr.json"):
        return 3
    if exists(".zgroup"):
        return 2
    return None


def _find_neurodata_type_from_backend(group, path="", result=None, neurodata_type="ElectricalSeries", backend="hdf5"):
    """
    Recursively searches for groups with the specified neurodata_type hdf5 or zarr object,
    and returns a list with their paths.
    """
    if backend == "hdf5":
        import h5py

        group_class = h5py.Group
        child_names = list(group.keys())
    else:
        import zarr

        group_class = zarr.Group
        child_names = _zarr_group_child_names(group)

    if result is None:
        result = []

    for neurodata_name in child_names:
        try:
            value = group[neurodata_name]
        except Exception:
            # Skip children whose metadata cannot be parsed (e.g. hdmf-zarr arrays with a
            # fill_value that zarr-python 3.x rejects). These are never groups, so skipping
            # them is safe when searching for a neurodata_type.
            continue
        # Check if it's a group and if it has the neurodata_type
        if isinstance(value, group_class):
            current_path = f"{path}/{neurodata_name}" if path else neurodata_name
            if value.attrs.get("neurodata_type") == neurodata_type:
                result.append(current_path)
            _find_neurodata_type_from_backend(
                value, current_path, result, neurodata_type, backend
            )  # Recursive call for sub-groups
    return result


def _find_electrical_series_paths(file_handle, backend="hdf5"):
    """Paths of every ElectricalSeries, searching only where they can live instead of the whole file.

    In NWB, ElectricalSeries live under ``/acquisition`` (raw) or ``/processing/ecephys`` (LFP/filtered,
    possibly nested in an LFP or FilteredEphys container). Restricting the recursive search to those two
    subtrees avoids walking hundreds of unrelated objects (trials, behavior, stimulus, ...) over a stream,
    where each object visited is a network round-trip. A file that stores an ElectricalSeries in a
    non-standard location must be read by passing ``electrical_series_path`` explicitly.
    """
    result = []
    for root in ("acquisition", "processing/ecephys"):
        try:
            group = file_handle[root]
        except (KeyError, TypeError):
            continue
        _find_neurodata_type_from_backend(group, root, result, "ElectricalSeries", backend)
    return result


def _retrieve_electrodes_indices_from_electrical_series_backend(open_file, electrical_series, backend="hdf5"):
    """
    Retrieves the indices of the electrodes from the electrical series.
    For the Zarr backend, the electrodes are stored in the electrical_series.attrs["_LINKS"]
    or legacy electrical_series.attrs["zarr_link"].
    See https://github.com/hdmf-dev/hdmf-zarr/pull/336
    """
    if "electrodes" not in electrical_series:
        if backend == "zarr":
            # links must be resolved
            zarr_links = electrical_series.attrs.get("_LINKS", electrical_series.attrs.get("zarr_link", []))
            electrodes_path = None
            for zarr_link in zarr_links:
                if zarr_link["name"] == "electrodes":
                    electrodes_path = zarr_link["path"]
            assert electrodes_path is not None, "electrodes must be present in the electrical series"
            electrodes_indices = open_file[electrodes_path][:]
        else:
            raise ValueError("electrodes must be present in the electrical series")
    else:
        electrodes_indices = electrical_series["electrodes"][:]
    return electrodes_indices


class _NWBReader:
    """Read an NWB recording (its ElectricalSeries and electrodes table) for one storage format.

    SpikeInterface can read an NWB file three ways; the choice is stored in ``self.reading_method``
    (``"use_pynwb"`` / ``"use_hdf5"`` / ``"use_zarr"``), and every method switches on that one
    variable, so the extractor talks to one object and never branches on format itself.

    ``load`` opens the file handle, locates the ElectricalSeries, and binds ``self.series``,
    ``self.electrodes_table`` and ``self.electrodes_indices``; ``close`` releases the handle.
    """

    def __init__(self, *, reading_method, electrical_series_path=None, unit_table_path=None, timeseries_path=None):
        assert reading_method in ("use_pynwb", "use_hdf5", "use_zarr"), f"Unknown reading_method {reading_method}"
        self.reading_method = reading_method
        self.electrical_series_path = electrical_series_path
        self.unit_table_path = unit_table_path
        self.timeseries_path = timeseries_path
        self.file = None
        self.nwbfile = None
        self.series = None
        self.electrodes_table = None
        self.electrodes_indices = None
        self.units_table = None

    @staticmethod
    def _storage_backend(file_path=None, file=None, stream_mode=None):
        # Whether the bytes are hdf5 or zarr; needed to pick pynwb's IO and to scan neurodata types.
        if stream_mode is None and file is None:
            return _get_backend_from_local_file(file_path)
        return "zarr" if stream_mode == "zarr" else "hdf5"

    @staticmethod
    def _reading_method(use_pynwb, file_path=None, file=None, stream_mode=None, storage_options=None):
        # With zarr-python 3, the in-house zarr reader only reads zarr v3 files. Zarr v2 files (written by
        # hdmf-zarr<0.14) are read with pynwb, where hdmf-zarr keeps the backward compatibility code for them.
        if use_pynwb:
            return "use_pynwb"
        backend = _NWBReader._storage_backend(file_path, file, stream_mode)
        if backend == "zarr" and _get_zarr_format(file_path, stream_mode, storage_options) == 2:
            if not HAVE_PYNWB or importlib.util.find_spec("hdmf_zarr") is None:
                raise ImportError(
                    "To read zarr v2 NWB files with zarr-python 3, install pynwb and hdmf-zarr>=0.14, which requires "
                    'Python 3.12 or newer: \n\n pip install pynwb "hdmf-zarr>=0.14"\n\n'
                )
            warnings.warn(
                f"{file_path} is a zarr v2 NWB file, which is read with pynwb. This can be slower than "
                "the default reader, which only reads zarr v3 files."
            )
            return "use_pynwb"
        return f"use_{backend}"

    def _open_handle(self, *, file_path, file, stream_mode, cache, stream_cache_path, storage_options=None):
        # Open the file handle: a pynwb NWBFile, or a raw h5py.File / zarr group.
        if self.reading_method == "use_pynwb":
            self.nwbfile = read_nwbfile(
                backend=self._storage_backend(file_path, file, stream_mode),
                file_path=file_path,
                file=file,
                stream_mode=stream_mode,
                cache=cache,
                stream_cache_path=stream_cache_path,
                storage_options=storage_options,
            )
        else:
            self.file = read_file_from_backend(
                file_path=file_path,
                file=file,
                stream_mode=stream_mode,
                cache=cache,
                stream_cache_path=stream_cache_path,
                storage_options=storage_options,
            )

    def _read_column(self, table, name, indices=None):
        # Materialize a table column to numpy (h5py only fancy-indexes increasing, GH-4619), optionally
        # reorder to `indices`, and decode HDF5 byte-strings once on behalf of every caller.
        column = table[name]
        # A DynamicTableRegion column (e.g. IBL's `max_electrode`) holds a per-row index into another
        # table. On the pynwb path `column[:]` resolves the region into a DataFrame of the referenced
        # rows, so read the raw per-row indices (`column.data`) instead. The raw hdf5/zarr dataset is
        # already those indices, so nothing is unwrapped there. This keeps every backend returning the
        # same plain array. The pynwb-only import is safe here: this branch runs only when
        # reading_method is "use_pynwb", where pynwb (and hdmf) are present.
        if self.reading_method == "use_pynwb":
            from hdmf.common import DynamicTableRegion

            if isinstance(column, DynamicTableRegion):
                column = column.data
        values = np.asarray(column[:])
        if indices is not None:
            values = values[indices]
        if values.dtype.kind in ("S", "O"):
            values = np.array([v.decode("utf-8") if isinstance(v, bytes) else v for v in values])
        return values

    def _read_table_property(self, table, name, columns, indices=None):
        # Load one DynamicTable column as a per-row property, or return None if it cannot be one.
        # Scalar columns are read directly (and optionally reordered to `indices`). Ragged columns
        # (those with a `<name>_index`) are decided from their index alone.
        #
        # Performance, read the (tiny) index before the (potentially huge) data. Whether a ragged
        # column can be a per-row property is fully determined by its index: unequal per-row lengths
        # cannot stack into a per-row array, and a ragged column cannot be reordered to a channel
        # subset. So we inspect the index first and, when the column is unusable, return None WITHOUT
        # ever reading its data. This matters because ragged columns are frequently per-spike, e.g. a
        # Units table's spike amplitudes or spike depths, which are as long as the whole spike vector
        # (tens of millions of values, hundreds of MB), while the index is only `num_rows` values. The
        # old code read the full data and then discarded it after finding the shapes unequal. On local
        # disk that waste is nearly invisible; over a network file (remfile / streaming from DANDI) it
        # is severe, because each of those columns becomes many range requests for bytes we throw away.
        # For a typical IBL session this avoided reading ~330 MB (two ~20M-long per-spike columns) that
        # were only ever skipped. Do not reorder this to read `data` before checking the index.
        index_name = f"{name}_index"
        if index_name not in columns:
            return self._read_column(table, name, indices)

        index = table[index_name]
        index = index.data[:] if hasattr(index, "data") else index[:]
        if indices is not None or np.unique(np.diff(index, prepend=0)).size != 1:
            return None
        data = table[name]
        if hasattr(data, "data"):  # pynwb resolves the ragged structure when sliced
            return data[:]
        data = np.asarray(data[:])
        starts = np.concatenate([[0], index[:-1]])
        return [data[start:end] for start, end in zip(starts, index)]

    def close(self):
        # Release the open handle (raw hdf5 / zarr store, or the pynwb read IO).
        if self.file is not None:
            if hasattr(self.file, "store"):  # zarr
                self.file.store.close()
            else:  # hdf5: close every object still open on the file id
                import h5py

                for object_id in h5py.h5f.get_obj_ids(self.file.id, types=h5py.h5f.OBJ_ALL):
                    try:
                        object_id.close()
                    except Exception:
                        warnings.warn(f"Error closing object {h5py.h5i.get_name(object_id).decode('utf-8')}")
        elif self.nwbfile is not None:
            io = self.nwbfile.get_read_io()
            if io is not None:
                io.close()

    def __del__(self):
        # Release the file handle on garbage collection.
        if getattr(sys, "meta_path", None) is None:  # avoid import errors during interpreter shutdown
            return
        self.close()

    @staticmethod
    def available_electrical_series(file_path, stream_mode=None, storage_options=None):
        """Paths of every ElectricalSeries in the file, read directly (without pynwb)."""
        backend = _NWBReader._storage_backend(file_path, stream_mode=stream_mode)
        file_handle = read_file_from_backend(
            file_path=file_path, stream_mode=stream_mode, storage_options=storage_options
        )
        return _find_neurodata_type_from_backend(file_handle, neurodata_type="ElectricalSeries", backend=backend)

    def load_recording(
        self, *, file_path=None, file=None, stream_mode=None, cache=False, stream_cache_path=None, storage_options=None
    ):
        # Open the handle and bind the ElectricalSeries + electrodes table.
        self._open_handle(
            file_path=file_path,
            file=file,
            stream_mode=stream_mode,
            cache=cache,
            stream_cache_path=stream_cache_path,
            storage_options=storage_options,
        )
        if self.reading_method == "use_pynwb":
            self.series = _retrieve_electrical_series_pynwb(self.nwbfile, self.electrical_series_path)
            self.electrodes_indices = self.series.electrodes.data[:]
            self.electrodes_table = self.nwbfile.electrodes
        else:
            backend = "zarr" if self.reading_method == "use_zarr" else "hdf5"
            self.series = self._locate_electrical_series(backend)
            self.electrodes_indices = _retrieve_electrodes_indices_from_electrical_series_backend(
                self.file, self.series, backend
            )
            self.electrodes_table = self.file["/general/extracellular_ephys/electrodes"]

    def load_units(
        self, *, file_path=None, file=None, stream_mode=None, cache=False, stream_cache_path=None, storage_options=None
    ):
        # Open the handle and bind the Units table.
        self._open_handle(
            file_path=file_path,
            file=file,
            stream_mode=stream_mode,
            cache=cache,
            stream_cache_path=stream_cache_path,
            storage_options=storage_options,
        )
        if self.reading_method == "use_pynwb":
            if self.unit_table_path == "units":
                self.units_table = self.nwbfile.units
            else:
                self.units_table = _retrieve_unit_table_pynwb(self.nwbfile, unit_table_path=self.unit_table_path)
        else:
            backend = "zarr" if self.reading_method == "use_zarr" else "hdf5"
            self.units_table = self._locate_units_table(backend)

    def _locate_units_table(self, backend):
        # Resolve unit_table_path (auto-discovering it when the file has exactly one Units table)
        # and return the table handle, raising a helpful error that lists the options on failure.
        if self.unit_table_path is None:
            # Fast path: the primary NWB Units table lives at the canonical top-level "units". Check it
            # directly instead of walking the whole HDF5/zarr tree, which over a stream costs one network
            # round-trip per object (hundreds on a rich file, dominating the extractor init). Only fall
            # back to a full search when "units" is absent (a file that stores units in a non-standard
            # location). When "units" is present it is used as-is, so a file with several Units tables is no
            # longer flagged here; pass `unit_table_path` explicitly to select a non-canonical one.
            if "units" in self.file and self.file["units"].attrs.get("neurodata_type") == "Units":
                self.unit_table_path = "units"
            else:
                available = _find_neurodata_type_from_backend(self.file, neurodata_type="Units", backend=backend)
                if len(available) != 1:
                    raise ValueError(
                        "Multiple Units tables found in the file. "
                        "Please specify the 'unit_table_path' argument:"
                        f"Available options are: {available}."
                    )
                self.unit_table_path = available[0]
        try:
            return self.file[self.unit_table_path]
        except KeyError:
            available = _find_neurodata_type_from_backend(self.file, neurodata_type="Units", backend=backend)
            raise ValueError(f"{self.unit_table_path} not found in the NWB file!Available options are: {available}.")

    @staticmethod
    def available_units_tables(file_path, stream_mode=None, storage_options=None):
        """Paths of every Units table in the file, read directly (without pynwb)."""
        backend = _NWBReader._storage_backend(file_path, stream_mode=stream_mode)
        file_handle = read_file_from_backend(
            file_path=file_path, stream_mode=stream_mode, storage_options=storage_options
        )
        return _find_neurodata_type_from_backend(file_handle, neurodata_type="Units", backend=backend)

    @property
    def units_column_names(self):
        if self.reading_method == "use_pynwb":
            return [column.name for column in self.units_table.columns]
        return list(self.units_table.keys())

    def unit_ids(self):
        if "unit_name" in self.units_column_names:
            return list(self._read_column(self.units_table, "unit_name"))
        if self.reading_method == "use_pynwb":
            return list(np.asarray(self.units_table.id[:]))
        return list(np.asarray(self.units_table["id"][:]))

    def spike_times(self):
        if self.reading_method == "use_pynwb":
            return {column.name: column for column in self.units_table.columns}["spike_times"].data
        return self.units_table["spike_times"]

    def spike_times_index(self):
        if self.reading_method == "use_pynwb":
            return {column.name: column for column in self.units_table.columns}["spike_times_index"].data
        return self.units_table["spike_times_index"]

    def _sampling_frequency_from_units_metadata(self):
        # The Units.resolution attribute documents the precision of the spike times, typically
        # 1 / sampling_rate (in seconds). When present it lets a units-only file (one with no
        # ElectricalSeries) report a sampling frequency. It is spike-native, so it is preferred over
        # the ElectricalSeries rate, which may belong to a series the sorting was not computed from.
        # pynwb exposes it as Units.resolution; the raw hdf5 / zarr layout stores it as an attribute
        # of the spike_times dataset.
        if self.reading_method == "use_pynwb":
            resolution = getattr(self.units_table, "resolution", None)
        else:
            resolution = self.units_table["spike_times"].attrs.get("resolution", None)
        if resolution is None:
            return None
        resolution = float(resolution)
        if not np.isfinite(resolution) or resolution <= 0:
            return None
        return 1.0 / resolution

    def _has_electrical_series(self):
        # Whether the file contains any ElectricalSeries at all. Used to decide, for a sorting, whether
        # there is a recording to align to: if there is none, t_start has no origin and defaults to 0.
        if self.reading_method == "use_pynwb":
            from pynwb.ecephys import ElectricalSeries

            electrical_series = [item for item in self.nwbfile.all_children() if isinstance(item, ElectricalSeries)]
        else:
            backend = "zarr" if self.reading_method == "use_zarr" else "hdf5"
            electrical_series = _find_electrical_series_paths(self.file, backend=backend)
        return len(electrical_series) > 0

    def _fetch_unit_properties(self):
        # Return the unit-table columns as a name -> per-unit values mapping in a backend-independent
        # format. Skips id / spike-time columns, index columns, nested ragged arrays, and ragged
        # columns whose per-unit shapes are unequal. The last are detected from the (small) index
        # alone, so their (potentially large, e.g. per-spike) data is never read.
        columns = self.units_column_names

        properties_to_skip = ["spike_times", "spike_times_index", "unit_name", "id"]
        index_columns = [name for name in columns if name.endswith("_index")]
        nested_ragged_array_properties = [name for name in columns if f"{name}_index_index" in columns]
        skip_properties = properties_to_skip + index_columns + nested_ragged_array_properties
        properties_to_add = [name for name in columns if name not in skip_properties]

        properties = dict()
        for property_name in properties_to_add:
            values = self._read_table_property(self.units_table, property_name, columns)
            # A None result is a ragged column with a variable length per unit (typically per-spike
            # data such as spike amplitudes): not a per-unit property, so it is skipped and its data is
            # never read. No warning is emitted, this is expected for normal files and there is nothing
            # for the user to act on.
            if values is not None:
                properties[property_name] = values

        return properties

    def fetch_time_info_from_electrical_series(self, samples_for_rate_estimation):
        # Locate the ElectricalSeries the sorting came from and read its rate, t_start, and timestamps
        # (timestamps is None for a rate-based series, else the per-sample time vector).
        if self.reading_method == "use_pynwb":
            self.series = _retrieve_electrical_series_pynwb(self.nwbfile, self.electrical_series_path)
        else:
            backend = "zarr" if self.reading_method == "use_zarr" else "hdf5"
            self.series = self._locate_electrical_series(backend)
        sampling_frequency, t_start, timestamps = self.time_info(samples_for_rate_estimation)
        return sampling_frequency, t_start, timestamps

    # --- generic TimeSeries (time-series recording) --------------------------------------------
    def load_timeseries(
        self, *, file_path=None, file=None, stream_mode=None, cache=False, stream_cache_path=None, storage_options=None
    ):
        # Open the handle and bind a generic TimeSeries as self.series (no electrodes table).
        self._open_handle(
            file_path=file_path,
            file=file,
            stream_mode=stream_mode,
            cache=cache,
            stream_cache_path=stream_cache_path,
            storage_options=storage_options,
        )
        if self.reading_method == "use_pynwb":
            self.series = self._retrieve_timeseries_pynwb()
        else:
            backend = "zarr" if self.reading_method == "use_zarr" else "hdf5"
            self.series = self._locate_timeseries(backend)

    def _retrieve_timeseries_pynwb(self):
        from pynwb.base import TimeSeries

        time_series_dict = {}
        for item in self.nwbfile.all_children():
            if isinstance(item, TimeSeries):
                time_series_dict[item.data.name.replace("/data", "")[1:]] = item
        if self.timeseries_path is not None:
            if self.timeseries_path not in time_series_dict:
                raise ValueError(f"TimeSeries {self.timeseries_path} not found in file")
        elif len(time_series_dict) == 1:
            self.timeseries_path = list(time_series_dict.keys())[0]
        else:
            raise ValueError(
                f"Multiple TimeSeries found! Specify 'timeseries_path'. Options: {list(time_series_dict.keys())}"
            )
        return time_series_dict[self.timeseries_path]

    def _locate_timeseries(self, backend):
        if self.timeseries_path is None:
            available = _find_timeseries_from_backend(self.file, backend=backend)
            if len(available) != 1:
                raise ValueError(f"Multiple TimeSeries found! Specify 'timeseries_path'. Options: {available}")
            self.timeseries_path = available[0]
        try:
            return self.file[self.timeseries_path]
        except KeyError:
            available = _find_timeseries_from_backend(self.file, backend=backend)
            raise ValueError(f"{self.timeseries_path} not found! Available options: {available}")

    @staticmethod
    def available_timeseries(file_path, stream_mode=None, storage_options=None):
        """Paths of every TimeSeries in the file, read directly (without pynwb)."""
        backend = _NWBReader._storage_backend(file_path, stream_mode=stream_mode)
        file_handle = read_file_from_backend(
            file_path=file_path, stream_mode=stream_mode, storage_options=storage_options
        )
        return _find_timeseries_from_backend(file_handle, backend=backend)

    def _locate_electrical_series(self, backend):
        # Resolve electrical_series_path (auto-discovering it when the file has exactly one series)
        # and return the series handle, raising a helpful error that lists the options on failure.
        if self.electrical_series_path is None:
            available = _find_electrical_series_paths(self.file, backend=backend)
            if len(available) != 1:
                raise ValueError(
                    "Multiple ElectricalSeries found in the file. "
                    "Please specify the 'electrical_series_path' argument:"
                    f"Available options are: {available}."
                )
            self.electrical_series_path = available[0]
        try:
            return self.file[self.electrical_series_path]
        except KeyError:
            available = _find_neurodata_type_from_backend(self.file, neurodata_type="ElectricalSeries", backend=backend)
            raise ValueError(
                f"{self.electrical_series_path} not found in the NWB file!Available options are: {available}."
            )

    # --- electrodes table ----------------------------------------------------------------------
    @property
    def column_names(self):
        if self.reading_method == "use_pynwb":
            return list(self.electrodes_table.colnames)
        elif self.reading_method == "use_hdf5":
            return list(self.electrodes_table.attrs["colnames"])
        elif self.reading_method == "use_zarr":
            return list(self.electrodes_table.attrs["colnames"])

    def read_electrode_property(self, name):
        # An electrode property is one electrodes-table column, reordered to this series' channels.
        # Ragged electrode columns cannot be per-channel scalars, so they are skipped (None returned)
        # without their data being read.
        return self._read_table_property(self.electrodes_table, name, self.column_names, self.electrodes_indices)

    def _read_ids(self):
        if self.reading_method == "use_pynwb":
            ids = self.electrodes_table.id
        elif self.reading_method == "use_hdf5":
            ids = self.electrodes_table["id"]
        elif self.reading_method == "use_zarr":
            ids = self.electrodes_table["id"]
        return np.asarray(ids[:])[self.electrodes_indices]

    def channel_ids(self):
        if "channel_name" in self.column_names:
            return list(self.read_electrode_property("channel_name"))
        return list(self._read_ids())

    # --- electrical series ---------------------------------------------------------------------
    def data(self):
        if self.reading_method == "use_pynwb":
            return self.series.data
        elif self.reading_method == "use_hdf5":
            return self.series["data"]
        elif self.reading_method == "use_zarr":
            return self.series["data"]

    def dtype(self):
        return self.data().dtype

    def time_info(self, samples_for_rate_estimation):
        # Return the NWB time facts; the extractor decides how to turn them into times_kwargs.
        if self.reading_method == "use_pynwb":
            series = self.series
            sampling_frequency = series.rate if hasattr(series, "rate") else None
            t_start = series.starting_time if hasattr(series, "starting_time") else None
            timestamps = series.timestamps if getattr(series, "timestamps", None) is not None else None
            if timestamps is not None:
                t_start = timestamps[0]
            if sampling_frequency is None:
                sampling_frequency = 1.0 / np.median(np.diff(timestamps[:samples_for_rate_estimation]))
            return sampling_frequency, t_start, timestamps
        elif self.reading_method == "use_hdf5":
            series = self.series
            if "starting_time" in series.keys():
                t_start = series["starting_time"][()]
                sampling_frequency = series["starting_time"].attrs["rate"]
                timestamps = None
            elif "timestamps" in series.keys():
                timestamps = series["timestamps"]
                t_start = timestamps[0]
                sampling_frequency = 1.0 / np.median(np.diff(timestamps[:samples_for_rate_estimation]))
            else:
                raise ValueError("TimeSeries must have either starting_time or timestamps")
            return sampling_frequency, t_start, timestamps
        elif self.reading_method == "use_zarr":
            series = self.series
            if "starting_time" in series.keys():
                t_start = series["starting_time"][()]
                sampling_frequency = series["starting_time"].attrs["rate"]
                timestamps = None
            elif "timestamps" in series.keys():
                timestamps = series["timestamps"]
                t_start = timestamps[0]
                sampling_frequency = 1.0 / np.median(np.diff(timestamps[:samples_for_rate_estimation]))
            else:
                raise ValueError("TimeSeries must have either starting_time or timestamps")
            return sampling_frequency, t_start, timestamps

    def _conversion(self):
        if self.reading_method == "use_pynwb":
            return self.series.conversion
        elif self.reading_method == "use_hdf5":
            return self.series["data"].attrs["conversion"]
        elif self.reading_method == "use_zarr":
            return self.series["data"].attrs["conversion"]

    def _channel_conversion(self):
        if self.reading_method == "use_pynwb":
            channel_conversion = self.series.channel_conversion
            return channel_conversion[:] if channel_conversion is not None else None
        elif self.reading_method == "use_hdf5":
            if self.series.get("channel_conversion", None) is not None:
                return self.series["channel_conversion"][:]
            return None
        elif self.reading_method == "use_zarr":
            if self.series.get("channel_conversion", None) is not None:
                return self.series["channel_conversion"][:]
            return None

    def _series_offset(self):
        if self.reading_method == "use_pynwb":
            return self.series.offset if hasattr(self.series, "offset") else 0
        elif self.reading_method == "use_hdf5":
            data_attributes = self.series["data"].attrs
            return data_attributes["offset"] if "offset" in data_attributes else 0
        elif self.reading_method == "use_zarr":
            data_attributes = self.series["data"].attrs
            return data_attributes["offset"] if "offset" in data_attributes else 0

    # --- recording ingredients (still volts / NWB names; the extractor applies uV + SI naming) ----
    def gain_to_volts(self):
        gain = self._conversion()
        channel_conversion = self._channel_conversion()
        if channel_conversion is not None:
            gain = gain * channel_conversion
        return gain

    def offset_to_volts(self):
        # NWB stores the offset on the series, or (fallback) per channel in the electrodes table.
        offset = self._series_offset()
        if offset == 0 and "offset" in self.column_names:
            offset = self.read_electrode_property("offset")
        return offset

    def locations(self):
        if not ("rel_x" in self.column_names and "rel_y" in self.column_names):
            return None
        ndim = 3 if "rel_z" in self.column_names else 2
        locations = np.zeros((len(self.electrodes_indices), ndim), dtype=float)
        locations[:, 0] = self.read_electrode_property("rel_x")
        locations[:, 1] = self.read_electrode_property("rel_y")
        if "rel_z" in self.column_names:
            locations[:, 2] = self.read_electrode_property("rel_z")
        return locations

    def groups(self):
        if "group_name" not in self.column_names:
            return None
        return self.read_electrode_property("group_name")


class NwbRecordingExtractor(BaseRecording):
    """Load an NWBFile as a RecordingExtractor.

    Parameters
    ----------
    file_path : str, Path, or None
        Path to the NWB file or an s3 URL. Use this parameter to specify the file location
        if not using the `file` parameter.
    electrical_series_path : str or None, default: None
        The name of the ElectricalSeries object within the NWB file. This parameter is crucial
        when the NWB file contains multiple ElectricalSeries objects. It helps in identifying
        which specific series to extract data from. If there is only one ElectricalSeries and
        this parameter is not set, that unique series will be used by default.
        If multiple ElectricalSeries are present and this parameter is not set, an error is raised.
        The `electrical_series_path` corresponds to the path within the NWB file, e.g.,
        'acquisition/MyElectricalSeries`.
    load_time_vector : bool, default: False
        If set to True, the time vector is also loaded into the recording object. Useful for
        cases where precise timing information is required.
    samples_for_rate_estimation : int, default: 1000
        The number of timestamp samples used for estimating the sampling rate. This is relevant
        when the 'rate' attribute is not available in the ElectricalSeries.
    stream_mode : "fsspec" | "remfile" | "zarr" | None, default: None
        Determines the streaming mode for reading the file. Use this for optimized reading from
        different sources, such as local disk or remote servers.
    load_channel_properties : bool, default: True
        If True, all the channel properties are loaded from the NWB file and stored as properties.
        For streaming purposes, it can be useful to set this to False to speed up streaming.
    file : file-like object or None, default: None
        A file-like object representing the NWB file. Use this parameter if you have an in-memory
        representation of the NWB file instead of a file path.
    cache : bool, default: False
        Indicates whether to cache the file locally when using streaming. Caching can improve performance for
        remote files.
    stream_cache_path : str, Path, or None, default: None
        Specifies the local path for caching the file. Relevant only if `cache` is True.
    storage_options : dict | None = None,
        These are the additional kwargs (e.g. AWS credentials) that are passed to the zarr.open convenience function.
        This is only used on the "zarr" stream_mode.
    use_pynwb : bool, default: False
        Uses the pynwb library to read the NWB file. Setting this to False, the default, uses h5py
        to read the file. Using h5py can improve performance by bypassing some of the PyNWB validations.

    Returns
    -------
    recording : NwbRecordingExtractor
        The recording extractor for the NWB file.

    Examples
    --------
    Run on local file:

    >>> from spikeinterface.extractors.nwbextractors import NwbRecordingExtractor
    >>> rec = NwbRecordingExtractor(filepath)

    Run on s3 URL from the DANDI Archive:

    >>> from spikeinterface.extractors.nwbextractors import NwbRecordingExtractor
    >>> from dandi.dandiapi import DandiAPIClient
    >>>
    >>> # get s3 path
    >>> dandiset_id = "001054"
    >>> filepath = "sub-Dory/sub-Dory_ses-2020-09-14-004_ecephys.nwb"
    >>> with DandiAPIClient() as client:
    >>>     asset = client.get_dandiset(dandiset_id).get_asset_by_path(filepath)
    >>>     s3_url = asset.get_content_url(follow_redirects=1, strip_query=True)
    >>>
    >>> rec = NwbRecordingExtractor(s3_url, stream_mode="remfile")
    """

    installation_mesg = "To use the Nwb extractors, install pynwb: \n\n pip install pynwb\n\n"

    def __init__(
        self,
        file_path: str | Path | None = None,  # provide either this or file
        load_time_vector: bool = False,
        samples_for_rate_estimation: int = 1_000,
        stream_mode: Optional[Literal["fsspec", "remfile", "zarr"]] = None,
        stream_cache_path: str | Path | None = None,
        electrical_series_path: str | None = None,
        load_channel_properties: bool = True,
        *,
        file: BinaryIO | None = None,  # file-like - provide either this or file_path
        cache: bool = False,
        storage_options: dict | None = None,
        use_pynwb: bool = False,
    ):

        if file_path is not None and file is not None:
            raise ValueError("Provide either file_path or file, not both")
        if file_path is None and file is None:
            raise ValueError("Provide either file_path or file")

        self.file_path = file_path
        self.stream_mode = stream_mode
        self.stream_cache_path = stream_cache_path
        self.storage_options = storage_options
        self.electrical_series_path = electrical_series_path

        # extract info
        if use_pynwb and not HAVE_PYNWB:
            raise ImportError(self.installation_mesg)

        reading_method = _NWBReader._reading_method(use_pynwb, file_path, file, self.stream_mode, storage_options)

        self._reader = _NWBReader(
            reading_method=reading_method,
            electrical_series_path=self.electrical_series_path,
        )
        self._reader.load_recording(
            file_path=self.file_path,
            file=file,
            stream_mode=self.stream_mode,
            cache=cache,
            stream_cache_path=self.stream_cache_path,
            storage_options=self.storage_options,
        )
        self.electrical_series_path = self._reader.electrical_series_path

        channel_ids = self._reader.channel_ids()
        sampling_frequency, t_start, timestamps = self._reader.time_info(samples_for_rate_estimation)
        if load_time_vector and timestamps is not None:
            times_kwargs = dict(time_vector=timestamps)
        else:
            times_kwargs = dict(sampling_frequency=sampling_frequency, t_start=t_start)
        segment_data = self._reader.data()
        dtype = self._reader.dtype()

        BaseRecording.__init__(self, channel_ids=channel_ids, sampling_frequency=sampling_frequency, dtype=dtype)
        recording_segment = NwbRecordingSegment(
            electrical_series_data=segment_data,
            times_kwargs=times_kwargs,
        )
        self.add_recording_segment(recording_segment)

        # fetch and add main recording properties (gains/offsets are cast to uV here)
        gains_to_uV = np.asarray(self._reader.gain_to_volts(), dtype="float64") * 1e6
        offsets_to_uV = np.asarray(self._reader.offset_to_volts(), dtype="float64") * 1e6
        self.set_channel_gains(gains_to_uV)
        self.set_channel_offsets(offsets_to_uV)
        locations = self._reader.locations()
        groups = self._reader.groups()
        if locations is not None:
            # rel_x, rel_y and rel_z are relative to each electrode group, so each group is its own
            # probe. Two groups can then share positions (e.g. two identical probes in one
            # ElectricalSeries), so the overlap check across probes is skipped.
            probegroup = ProbeGroup()
            for group_name in np.unique(groups):
                channel_indices = np.flatnonzero(groups == group_name)
                probe = Probe(ndim=2)
                probe.set_contacts(locations[channel_indices, :2], shapes="circle", shape_params={"radius": 1})
                probe.set_device_channel_indices(channel_indices)
                if locations.shape[1] == 3:
                    probe = probe.to_3d(axes="xy")
                probegroup.add_probe(probe)
            self.set_probegroup(probegroup, check_overlap=False)
        if groups is not None:
            self.set_channel_groups(groups)

        # Every other electrodes-table column becomes a generic channel property. The columns below
        # are skipped because they were already mapped to core recording fields above (channel ids,
        # locations, groups, offsets); "location" is exposed but renamed to SpikeInterface's brain_area.
        if load_channel_properties:
            columns_mapped_to_core_fields = [
                "id",
                "rel_x",
                "rel_y",
                "rel_z",
                "group",
                "group_name",
                "channel_name",
                "offset",
            ]
            for column in self._reader.column_names:
                if column in columns_mapped_to_core_fields:
                    continue
                values = self._reader.read_electrode_property(column)
                if values is None:  # ragged electrode column, not a per-channel property
                    continue
                property_name = "brain_area" if column == "location" else column
                self.set_property(property_name, values)

        if stream_mode is None and file_path is not None:
            file_path = str(Path(file_path).absolute())

        if stream_mode == "fsspec" and stream_cache_path is not None:
            stream_cache_path = str(Path(self.stream_cache_path).absolute())

        # set serializability bools
        if file is not None:
            # not json serializable if file arg is provided
            self._serializability["json"] = False

        if storage_options is not None and stream_mode == "zarr":
            warnings.warn(
                "The `storage_options` parameter will not be propagated to JSON or pickle files for security reasons, "
                "so the extractor will not be JSON/pickle serializable. Only in-memory mode will be available."
            )
            # not serializable if storage_options is provided
            self._serializability["json"] = False
            self._serializability["pickle"] = False

        self._kwargs = {
            "file_path": file_path,
            "electrical_series_path": self.electrical_series_path,
            "load_time_vector": load_time_vector,
            "samples_for_rate_estimation": samples_for_rate_estimation,
            "stream_mode": stream_mode,
            "load_channel_properties": load_channel_properties,
            "storage_options": storage_options,
            "cache": cache,
            "stream_cache_path": stream_cache_path,
            "file": file,
        }

        # Set extra requirements for the extractor, so they can be installed when using docker
        if self._reader.reading_method == "use_pynwb":
            self.extra_requirements.append("pynwb")
        elif self._reader.reading_method == "use_hdf5":
            self.extra_requirements.append("h5py")
        elif self._reader.reading_method == "use_zarr":
            self.extra_requirements.append("zarr")
        if self.stream_mode == "fsspec":
            self.extra_requirements.append("fsspec")
        if self.stream_mode == "remfile":
            self.extra_requirements.append("remfile")

    @staticmethod
    def fetch_available_electrical_series_paths(
        file_path: str | Path,
        stream_mode: Optional[Literal["fsspec", "remfile", "zarr"]] = None,
        storage_options: dict | None = None,
    ) -> list[str]:
        """
        Retrieves the paths to all ElectricalSeries objects within a neurodata file.

        Parameters
        ----------
        file_path : str | Path
            The path to the neurodata file to be analyzed.
        stream_mode : "fsspec" | "remfile" | "zarr" | None, optional
            Determines the streaming mode for reading the file. Use this for optimized reading from
            different sources, such as local disk or remote servers.
        storage_options : dict | None = None,
            These are the additional kwargs (e.g. AWS credentials) that are passed to the zarr.open convenience function.
            This is only used on the "zarr" stream_mode.
        Returns
        -------
        list of str
            A list of paths to all ElectricalSeries objects found in the file.


        Notes
        -----
        The paths are returned as strings, and can be used to load the desired ElectricalSeries object.
        Examples of paths are:
            - "acquisition/ElectricalSeries1"
            - "acquisition/ElectricalSeries2"
            - "processing/ecephys/LFP/ElectricalSeries1"
            - "processing/my_custom_module/MyContainer/ElectricalSeries2"
        """

        return _NWBReader.available_electrical_series(
            file_path, stream_mode=stream_mode, storage_options=storage_options
        )


class NwbRecordingSegment(BaseRecordingSegment):
    def __init__(self, electrical_series_data, times_kwargs):
        BaseRecordingSegment.__init__(self, **times_kwargs)
        self.electrical_series_data = electrical_series_data
        self._num_samples = self.electrical_series_data.shape[0]

    def get_num_samples(self):
        """Returns the number of samples in this signal block

        Returns:
            SampleIndex : Number of samples in the signal block
        """
        return self._num_samples

    def get_traces(self, start_frame, end_frame, channel_indices):
        electrical_series_data = self.electrical_series_data
        if electrical_series_data.ndim == 1:
            traces = electrical_series_data[start_frame:end_frame][:, np.newaxis]
        elif isinstance(channel_indices, slice):
            traces = electrical_series_data[start_frame:end_frame, channel_indices]
        else:
            # channel_indices is np.ndarray
            if np.array(channel_indices).size > 1 and np.any(np.diff(channel_indices) < 0):
                # get around h5py constraint that it does not allow datasets
                # to be indexed out of order
                sorted_channel_indices = np.sort(channel_indices)
                resorted_indices = np.array([list(sorted_channel_indices).index(ch) for ch in channel_indices])
                recordings = electrical_series_data[start_frame:end_frame, sorted_channel_indices]
                traces = recordings[:, resorted_indices]
            else:
                traces = electrical_series_data[start_frame:end_frame, channel_indices]

        return traces


class NwbSortingExtractor(BaseSorting):
    """Load an NWBFile as a SortingExtractor.

    Parameters
    ----------
    file_path : str or Path
        Path to NWB file.
    electrical_series_path : str or None, default: None
        Path of the ElectricalSeries to read the time base (`sampling_frequency` and `t_start`) from.
        When given, it is the sole source of the time base and cannot be combined with an explicit
        `sampling_frequency` or `t_start` (passing both raises). When omitted, the time base must be
        provided directly (see `t_start` / `sampling_frequency`); no ElectricalSeries is auto-selected.
        See Notes.
    sampling_frequency : float or None, default: None
        The sampling frequency in Hz. If None, it is read from the named ElectricalSeries, or (when no
        ElectricalSeries is named) from the Units table ``resolution`` attribute. See Notes.
    unit_table_path : str or None, default: "units"
        The path of the unit table in the NWB file.
    samples_for_rate_estimation : int, default: 100000
        The number of timestamp samples to use to estimate the rate.
        Used if "rate" is not specified in the ElectricalSeries.
    stream_mode : "fsspec" | "remfile" | "zarr" | None, default: None
        The streaming mode to use. If None it assumes the file is on the local disk.
    stream_cache_path : str or Path or None, default: None
        Local path for caching. If None it uses the system temporary directory.
    load_unit_properties : bool, default: True
        If True, all the unit properties are loaded from the NWB file and stored as properties.
    t_start : float or None, default: None
        Time (in seconds, on the NWB session clock) of the recording's first sample. NWB stores spikes
        as times; frames are computed as ``frames = (times - t_start) * sampling_frequency``. The first
        frame is always the start of the recording, independent of `t_start`. If None: it is read from
        the named ElectricalSeries; else, when the file contains an ElectricalSeries that was not named,
        it must be provided (an error is raised otherwise); else, when the file has no ElectricalSeries,
        it defaults to 0. See Notes.
    cache : bool, default: False
        If True, the file is cached in the file passed to stream_cache_path
        if False, the file is not cached.
    storage_options : dict | None, default: None
        These are the additional kwargs (e.g. AWS credentials) that are passed to the zarr.open convenience function.
        This is only used on the "zarr" stream_mode.
    use_pynwb : bool, default: False
        Uses the pynwb library to read the NWB file. Setting this to False, the default, uses h5py
        to read the file. Using h5py can improve performance by bypassing some of the PyNWB validations.

    Returns
    -------
    sorting : NwbSortingExtractor
        The sorting extractor for the NWB file.

    Notes
    -----
    A `Units` table stores spikes as times in seconds, so the sorting needs a time base
    (`sampling_frequency` and `t_start`) to convert them to samples. There are two mutually exclusive
    ways to supply it: name an ElectricalSeries with `electrical_series_path` (which yields both values
    and cannot be combined with an explicit `sampling_frequency` or `t_start`), or provide the time base
    directly. No ElectricalSeries is consulted unless it is named. The time base is resolved as follows::

        You provide                                   sampling_frequency            t_start
        --------------------------------------------  ----------------------------  --------------------------
        electrical_series_path (only)                 from that ElectricalSeries    from that ElectricalSeries
        electrical_series_path AND sampling_frequency raises (mutually exclusive)   raises (mutually exclusive)
          or t_start
        t_start (no electrical_series_path)           argument or Units.resolution  argument
                                                      (raises if neither)
        no t_start, file HAS an ElectricalSeries      n/a                           raises (name it or pass
          (and no electrical_series_path)                                             t_start)
        no t_start, file has NO ElectricalSeries      argument or Units.resolution  defaults to 0
                                                      (raises if neither)

    Justification:

    - No ElectricalSeries is auto-selected: the one present in a file is not necessarily the one the
      sorting was computed from (for example an LFP series next to a full-band sorting), so it is used
      only when named.
    - `t_start` only anchors the frame grid; the spike times in seconds are preserved regardless. When
      the file has no recording to align to, it defaults to 0. When a recording is present but not
      named, defaulting would silently mis-anchor spikes against a real recording, so it must be given.
    - `sampling_frequency` may be omitted when the Units table has a `resolution` attribute (read as
      1 / resolution, which is spike-native). It has no other safe default (a wrong rate is a scale
      error that corrupts every frame), so it is required otherwise.

    """

    installation_mesg = "To use the Nwb extractors, install pynwb: \n\n pip install pynwb\n\n"

    def __init__(
        self,
        file_path: str | Path,
        electrical_series_path: str | None = None,
        sampling_frequency: float | None = None,
        samples_for_rate_estimation: int = 1_000,
        stream_mode: str | None = None,
        stream_cache_path: str | Path | None = None,
        load_unit_properties: bool = True,
        unit_table_path: str = "units",
        *,
        t_start: float | None = None,
        cache: bool = False,
        storage_options: dict | None = None,
        use_pynwb: bool = False,
    ):

        self.stream_mode = stream_mode
        self.stream_cache_path = stream_cache_path
        self.electrical_series_path = electrical_series_path
        self.file_path = file_path
        self.t_start = t_start
        self.provided_sampling_frequency = sampling_frequency
        self.storage_options = storage_options

        if use_pynwb and not HAVE_PYNWB:
            raise ImportError(self.installation_mesg)

        reading_method = _NWBReader._reading_method(
            use_pynwb, file_path, stream_mode=stream_mode, storage_options=storage_options
        )

        self._reader = _NWBReader(
            reading_method=reading_method,
            electrical_series_path=electrical_series_path,
            unit_table_path=unit_table_path,
        )
        self._reader.load_units(
            file_path=file_path,
            stream_mode=stream_mode,
            cache=cache,
            stream_cache_path=stream_cache_path,
            storage_options=storage_options,
        )
        self.units_table = self._reader.units_table

        # Resolve the time base (sampling_frequency, t_start). See the class docstring for the full
        # contract. There are two ways to supply it: name an ElectricalSeries via electrical_series_path
        # (which yields both values), or provide it directly. No ElectricalSeries is ever consulted
        # unless it is named, because the ElectricalSeries in a file is not necessarily the one the
        # sorting was computed from.

        electrical_series_path_is_provided = electrical_series_path is not None
        sampling_frequency_is_provided = self.provided_sampling_frequency is not None
        t_start_is_provided = self.t_start is not None
        sampling_frequency = self.provided_sampling_frequency
        # Per-sample timestamps of an irregular clock; used to map spikes to samples via searchsorted.
        time_vector = None

        if electrical_series_path_is_provided:
            # The named ElectricalSeries is the sole source of the time base; it is not combined with an
            # explicit sampling_frequency or t_start.
            if sampling_frequency_is_provided or t_start_is_provided:
                raise ValueError(
                    "Provide either 'electrical_series_path' or the time base ('sampling_frequency' and "
                    "'t_start'), not both."
                )
            # A timestamps-based ElectricalSeries has an irregular clock: keep its timestamps (as a lazy
            # handle) so spikes map to samples exactly (searchsorted) rather than via the estimated rate.
            # A rate-based series returns timestamps None and stays on the linear path.
            sampling_frequency, self.t_start, time_vector = self._reader.fetch_time_info_from_electrical_series(
                samples_for_rate_estimation
            )
        else:
            # No ElectricalSeries named. An unnamed recording is ambiguous (it may not be the one the
            # sorting was computed from), so t_start must be given explicitly. With no recording in the
            # file, anchor the frame grid at 0 (the spike times in seconds are preserved regardless).
            # Whether the file has an ElectricalSeries only affects t_start's origin, so when t_start is
            # already provided we skip that search entirely: it walks the whole HDF5 tree (one network
            # round-trip per object) and otherwise dominates the extractor init on a rich streamed file.
            if not t_start_is_provided:
                if self._reader._has_electrical_series():
                    raise ValueError(
                        "The file contains an ElectricalSeries but 't_start' was not provided. Pass "
                        "'electrical_series_path' to read the time base from it, or pass 't_start' explicitly."
                    )
                self.t_start = 0.0

            # sampling_frequency: the argument, or the Units.resolution attribute.
            if sampling_frequency is None:
                sampling_frequency = self._reader._sampling_frequency_from_units_metadata()
            if sampling_frequency is None:
                raise ValueError(
                    "The Units table has no 'resolution' attribute, so the sampling frequency of the spike times "
                    "is unknown. Pass it with 'sampling_frequency' (e.g. sampling_frequency=30000.0), or pass "
                    "'electrical_series_path' to take it from the recording the sorting was run on."
                )

        unit_ids = self._reader.unit_ids()
        spike_times_data = self._reader.spike_times()
        spike_times_index_data = self._reader.spike_times_index()

        BaseSorting.__init__(self, sampling_frequency=sampling_frequency, unit_ids=unit_ids)

        sorting_segment = NwbSortingSegment(
            spike_times_data=spike_times_data,
            spike_times_index_data=spike_times_index_data,
            sampling_frequency=self.sampling_frequency,
            t_start=self.t_start,
            time_vector=time_vector,
        )
        self.add_sorting_segment(sorting_segment)

        # fetch and add sorting properties
        if load_unit_properties:
            for property_name, property_values in self._reader._fetch_unit_properties().items():
                self.set_property(property_name, property_values)

        if reading_method == "use_pynwb":
            self.extra_requirements.append("pynwb")
        elif reading_method == "use_hdf5":
            self.extra_requirements.append("h5py")
        elif reading_method == "use_zarr":
            self.extra_requirements.append("zarr")
        if stream_mode is not None:
            self.extra_requirements.append(stream_mode)

        if stream_mode is None and file_path is not None:
            file_path = str(Path(file_path).absolute())

        if storage_options is not None and stream_mode == "zarr":
            warnings.warn(
                "The `storage_options` parameter will not be propagated to JSON or pickle files for security reasons, "
                "so the extractor will not be JSON/pickle serializable. Only in-memory mode will be available."
            )
            # not serializable if storage_options is provided
            self._serializability["json"] = False
            self._serializability["pickle"] = False

        self._kwargs = {
            "file_path": file_path,
            "electrical_series_path": self.electrical_series_path,
            "sampling_frequency": sampling_frequency,
            "samples_for_rate_estimation": samples_for_rate_estimation,
            "cache": cache,
            "stream_mode": stream_mode,
            "stream_cache_path": stream_cache_path,
            "storage_options": storage_options,
            "load_unit_properties": load_unit_properties,
            "t_start": self.t_start,
        }

    def _compute_and_cache_spike_vector(self) -> None:
        # Performance: this deliberately overrides the generic BaseSorting builder, and the override is
        # the point. The generic builder reads one spike train per unit (one streamed read per unit),
        # whereas an NWB Units table stores every unit's spikes in a single flat times dataset grouped by
        # unit. Reading that dataset once (see NwbSortingSegment._get_all_spike_samples_and_unit_indices)
        # turns num_units streamed reads into one, which is a large difference for remote/streamed files.
        # Do not drop this override in favor of the generic path without a reason: doing so silently
        # reintroduces the per-unit read pattern. An NWB Units table is always single-segment, so the
        # single segment is built directly.
        segment = self.segments[0]
        sample_indices, unit_indices = segment._get_all_spike_samples_and_unit_indices()

        # NWB stores spike_times grouped by unit, not globally ordered by time: pynwb itself notes that
        # "the earliest spike may be in any unit" (Units.get_earliest_spike_time), and within-unit ordering
        # is only a best-practice (checked by nwbinspector), not a schema guarantee. So a global sort is
        # required to build the time-ordered spike vector. It is stable so unit_index order is preserved on
        # equal sample_index ties, matching the generic BaseSorting builder; on already-ordered input the
        # sort is a no-op (argsort returns the identity permutation).
        order = np.argsort(sample_indices, stable=True)
        num_spikes = sample_indices.size

        spikes = np.zeros(num_spikes, dtype=minimum_spike_dtype)
        spikes["sample_index"] = sample_indices[order]
        spikes["unit_index"] = unit_indices[order]
        # segment_index stays 0 for the single segment.
        self._cached_time_ordered = {
            "spikes": spikes,
            "segment_slices": np.array([[0, num_spikes]], dtype="int64"),
        }

    def get_last_spike_frame(self, segment_index: int | None = None) -> int:
        # Performance: the generic BaseSorting version builds the full spike vector to take one maximum.
        # spike_times_index holds the end offset of each unit's spikes, so reading only the last spike of
        # each unit is enough. This assumes spike times are ordered within each unit, an NWB best practice
        # checked by nwbinspector, so each unit's last stored time is its latest.
        segment_index = self._check_segment_index(segment_index)
        segment = self.segments[segment_index]
        unit_ends = np.asarray(segment.spike_times_index_data[:], dtype="int64")
        unit_counts = np.diff(unit_ends, prepend=0)
        last_spike_positions = unit_ends[unit_counts > 0] - 1
        if last_spike_positions.size == 0:
            return 0
        last_spike_times = np.asarray(segment.spike_times_data[last_spike_positions], dtype="float64")
        last_spike_time = last_spike_times.max()
        last_spike_frame = segment._times_to_samples(last_spike_time)
        return int(last_spike_frame)

    @staticmethod
    def fetch_available_units_tables(
        file_path: str | Path,
        stream_mode: Optional[Literal["fsspec", "remfile", "zarr"]] = None,
        storage_options: dict | None = None,
    ) -> list[str]:
        """
        Retrieves the paths to all Units tables within an NWB (Neurodata Without Borders) file.

        Parameters
        ----------
        file_path : str or Path
            The path to the NWB (Neurodata Without Borders) file.
        stream_mode : "fsspec" | "remfile" | "zarr" | None, optional
            Determines the streaming mode for reading the file.
        storage_options : dict | None, default: None
            Additional kwargs (e.g. AWS credentials) passed to zarr.open. Only used with "zarr" stream_mode.

        Returns
        -------
        list of str
            Paths to all Units tables found in the file.
        """
        return _NWBReader.available_units_tables(file_path, stream_mode=stream_mode, storage_options=storage_options)


class NwbSortingSegment(BaseSortingSegment):
    def __init__(
        self, spike_times_data, spike_times_index_data, sampling_frequency: float, t_start: float, time_vector=None
    ):
        BaseSortingSegment.__init__(self, t_start=t_start)
        self.spike_times_data = spike_times_data
        self.spike_times_index_data = spike_times_index_data
        self._sampling_frequency = sampling_frequency
        # Per-sample timestamps for an irregular clock, else None (uniform clock -> linear mapping).
        self._time_vector = time_vector

    def _frame_to_time(self, frame):
        if self._time_vector is not None:
            return self._time_vector[frame]
        return frame / self._sampling_frequency + self._t_start

    def _times_to_samples(self, spike_times) -> np.ndarray:
        # Map seconds to samples. An irregular clock (per-sample timestamps) maps exactly with a
        # searchsorted into the time vector; a uniform clock uses sample = (t - t_start) * sampling_frequency.
        if self._time_vector is not None:
            # searchsorted needs the timestamps in memory: materialize them once, on first use, and cache.
            if not isinstance(self._time_vector, np.ndarray):
                self._time_vector = np.asarray(self._time_vector)
            samples = np.searchsorted(self._time_vector, spike_times, side="right") - 1
        else:
            samples = np.round((spike_times - self._t_start) * self._sampling_frequency)
        return samples.astype("int64", copy=False)

    def get_unit_spike_train(
        self,
        unit_id,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
    ) -> np.ndarray:
        # Convert frame boundaries to time boundaries (via the time vector when the clock is irregular)
        start_time = None if start_frame is None else self._frame_to_time(start_frame)
        end_time = None if end_frame is None else self._frame_to_time(end_frame)

        # Get spike times in seconds
        spike_times = self.get_unit_spike_train_in_seconds(unit_id=unit_id, start_time=start_time, end_time=end_time)

        return self._times_to_samples(spike_times)

    def _get_all_spike_samples_and_unit_indices(self):
        """Read all units' spike trains (as samples) in one bulk read, plus each spike's unit index.

        NWB stores all spike times in a single flat dataset grouped by unit (with per-unit
        boundaries in ``spike_times_index_data``), so the whole segment is read at once instead
        of one streamed slice per unit.
        """
        spike_times = np.asarray(self.spike_times_data[:], dtype="float64")
        # NWB stores a ragged column as one flat data array (spike_times, all units concatenated) plus an
        # index array of cumulative end offsets (spike_times_index): spike_times_index[u] is where unit u's
        # spikes end and unit u+1's begin, so unit u is spike_times[spike_times_index[u-1] : spike_times_index[u]].
        # Prepending a 0 gives every unit an explicit start, so boundaries[u]:boundaries[u+1] is unit u's
        # slice; the gap between consecutive boundaries (np.diff) is that unit's spike count, and repeating
        # each unit index by its count labels every spike with its unit.
        # Example: 3 units with 2, 0, 3 spikes -> spike_times_index = [2, 2, 5],
        #   boundaries = [0, 2, 2, 5], counts = [2, 0, 3], unit_indices = [0, 0, 2, 2, 2].
        boundaries = np.concatenate(([0], np.asarray(self.spike_times_index_data[:], dtype="int64")))
        counts = np.diff(boundaries)
        unit_indices = np.repeat(np.arange(counts.size, dtype="int64"), counts)
        sample_indices = self._times_to_samples(spike_times)
        return sample_indices, unit_indices

    def get_unit_spike_train_in_seconds(
        self,
        unit_id,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> np.ndarray:
        """Get the spike train times for a unit in seconds.

        This method returns spike times directly in seconds without conversion
        to samples, avoiding double conversion for NWB files that already store
        spike times as timestamps.

        Parameters
        ----------
        unit_id
            The unit id to retrieve spike train for
        start_time : float, default: None
            The start time in seconds for spike train extraction
        end_time : float, default: None
            The end time in seconds for spike train extraction

        Returns
        -------
        spike_times : np.ndarray
            Spike times in seconds
        """
        # Extract the spike times for the unit
        unit_index = self.parent_extractor.id_to_index(unit_id)
        if unit_index == 0:
            start_index = 0
        else:
            start_index = self.spike_times_index_data[unit_index - 1]
        end_index = self.spike_times_index_data[unit_index]
        spike_times = self.spike_times_data[start_index:end_index]

        # Filter by time range if specified
        start_index = 0
        if start_time is not None:
            start_index = np.searchsorted(spike_times, start_time, side="left")

        if end_time is not None:
            end_index = np.searchsorted(spike_times, end_time, side="left")
        else:
            end_index = spike_times.size

        return spike_times[start_index:end_index].astype("float64", copy=False)


def _find_timeseries_from_backend(group, path="", result=None, backend="hdf5"):
    """
    Recursively searches for groups with TimeSeries neurodata_type in hdf5 or zarr object,
    and returns a list with their paths.
    """
    if backend == "hdf5":
        import h5py

        group_class = h5py.Group
    else:
        import zarr

        group_class = zarr.Group

    if result is None:
        result = []

    # zarr>=3 groups have no `items()`, `keys()` works for h5py and both zarr versions
    for name in group.keys():
        value = group[name]
        if isinstance(value, group_class):
            current_path = f"{path}/{name}" if path else name
            if value.attrs.get("neurodata_type") == "TimeSeries":
                result.append(current_path)
            _find_timeseries_from_backend(value, current_path, result, backend)
    return result


class NwbTimeSeriesExtractor(BaseRecording):
    """Load a TimeSeries from an NWBFile as a RecordingExtractor.

    Parameters
    ----------
    file_path : str | Path | None
        Path to NWB file or an s3 URL. Use this parameter to specify the file location
        if not using the `file` parameter.
    timeseries_path : str | None
        The path to the TimeSeries object within the NWB file. This parameter is required
        when the NWB file contains multiple TimeSeries objects. The path corresponds to
        the location within the NWB file hierarchy, e.g. 'acquisition/MyTimeSeries'.
    load_time_vector : bool, default: False
        If True, the time vector is loaded into the recording object. Useful when
        precise timing information is needed.
    samples_for_rate_estimation : int, default: 1000
        The number of timestamps used for estimating the sampling rate when
        timestamps are used instead of a fixed rate.
    stream_mode : Literal["fsspec", "remfile", "zarr"] | None, default: None
        Determines the streaming mode for reading the file.
    file : BinaryIO | None, default: None
        A file-like object representing the NWB file. Use this parameter if you have
        an in-memory representation of the NWB file instead of a file path given by `file_path`.
    cache : bool, default: False
        If True, the file is cached locally when using streaming.
    stream_cache_path : str | Path | None, default: None
        Local path for caching. Only used if `cache` is True.
    storage_options : dict | None, default: None
        Additional kwargs (e.g. AWS credentials) passed to zarr.open. Only used with
        "zarr" stream_mode.
    use_pynwb : bool, default: False
        If True, uses pynwb library to read the NWB file. Default False uses h5py/zarr
        directly for better performance.

    Returns
    -------
    recording : NwbTimeSeriesExtractor
        A recording extractor containing the TimeSeries data.
    """

    installation_mesg = "To use the Nwb extractors, install pynwb: \n\n pip install pynwb\n\n"

    def __init__(
        self,
        file_path: str | Path | None = None,
        timeseries_path: str | None = None,
        load_time_vector: bool = False,
        samples_for_rate_estimation: int = 1_000,
        stream_mode: Optional[Literal["fsspec", "remfile", "zarr"]] = None,
        stream_cache_path: str | Path | None = None,
        *,
        file: BinaryIO | None = None,
        cache: bool = False,
        storage_options: dict | None = None,
        use_pynwb: bool = False,
    ):
        if file_path is not None and file is not None:
            raise ValueError("Provide either file_path or file, not both")
        if file_path is None and file is None:
            raise ValueError("Provide either file_path or file")

        self.file_path = file_path
        self.stream_mode = stream_mode
        self.stream_cache_path = stream_cache_path
        self.storage_options = storage_options
        self.timeseries_path = timeseries_path

        if use_pynwb and not HAVE_PYNWB:
            raise ImportError(self.installation_mesg)

        reading_method = _NWBReader._reading_method(use_pynwb, file_path, file, stream_mode, storage_options)

        self._reader = _NWBReader(reading_method=reading_method, timeseries_path=timeseries_path)
        self._reader.load_timeseries(
            file_path=file_path,
            file=file,
            stream_mode=stream_mode,
            cache=cache,
            stream_cache_path=stream_cache_path,
            storage_options=storage_options,
        )
        self.timeseries_path = self._reader.timeseries_path

        sampling_frequency, t_start, timestamps = self._reader.time_info(samples_for_rate_estimation)
        if load_time_vector and timestamps is not None:
            times_kwargs = dict(time_vector=timestamps)
        else:
            times_kwargs = dict(sampling_frequency=sampling_frequency, t_start=t_start)
        segment_data = self._reader.data()
        num_channels = 1 if segment_data.ndim == 1 else segment_data.shape[1]
        channel_ids = np.arange(num_channels)
        dtype = self._reader.dtype()

        BaseRecording.__init__(self, channel_ids=channel_ids, sampling_frequency=sampling_frequency, dtype=dtype)
        recording_segment = NwbTimeSeriesSegment(
            timeseries_data=segment_data,
            times_kwargs=times_kwargs,
        )
        self.add_recording_segment(recording_segment)

        if storage_options is not None and stream_mode == "zarr":
            warnings.warn(
                "The `storage_options` parameter will not be propagated to JSON or pickle files "
                "for security reasons, so this extractor will not be JSON/pickle serializable."
            )
            self._serializability["json"] = False
            self._serializability["pickle"] = False

        self._kwargs = {
            "file_path": file_path,
            "timeseries_path": self.timeseries_path,
            "load_time_vector": load_time_vector,
            "samples_for_rate_estimation": samples_for_rate_estimation,
            "stream_mode": stream_mode,
            "storage_options": storage_options,
            "cache": cache,
            "stream_cache_path": stream_cache_path,
            "file": file,
        }

        if reading_method == "use_pynwb":
            self.extra_requirements.append("pynwb")
        elif reading_method == "use_hdf5":
            self.extra_requirements.append("h5py")
        elif reading_method == "use_zarr":
            self.extra_requirements.append("zarr")

        if self.stream_mode == "fsspec":
            self.extra_requirements.append("fsspec")
        elif self.stream_mode == "remfile":
            self.extra_requirements.append("remfile")

    @staticmethod
    def fetch_available_timeseries_paths(
        file_path: str | Path,
        stream_mode: Optional[Literal["fsspec", "remfile", "zarr"]] = None,
        storage_options: dict | None = None,
    ) -> list[str]:
        """
        Get paths to all TimeSeries objects in a neurodata file.

        Parameters
        ----------
        file_path : str | Path
            Path to the NWB file.
        stream_mode : str | None
            Streaming mode for reading remote files.
        storage_options : dict | None
            Additional options for zarr storage.

        Returns
        -------
        list[str]
            List of paths to TimeSeries objects.
        """
        return _NWBReader.available_timeseries(file_path, stream_mode=stream_mode, storage_options=storage_options)


class NwbTimeSeriesSegment(BaseRecordingSegment):
    """Segment class for NwbTimeSeriesExtractor."""

    def __init__(self, timeseries_data, times_kwargs):
        BaseRecordingSegment.__init__(self, **times_kwargs)
        self.timeseries_data = timeseries_data
        self._num_samples = self.timeseries_data.shape[0]

    def get_num_samples(self):
        """Returns the number of samples in this signal block."""
        return self._num_samples

    def get_traces(self, start_frame, end_frame, channel_indices):
        """
        Extract traces from the TimeSeries between start_frame and end_frame for specified channels.

        Parameters
        ----------
        start_frame : int
            Start frame of the slice to extract.
        end_frame : int
            End frame of the slice to extract.
        channel_indices : array-like
            Channel indices to extract.

        Returns
        -------
        traces : np.ndarray
            Extracted traces of shape (num_frames, num_channels)
        """
        if self.timeseries_data.ndim == 1:
            traces = self.timeseries_data[start_frame:end_frame][:, np.newaxis]
        elif isinstance(channel_indices, slice):
            traces = self.timeseries_data[start_frame:end_frame, channel_indices]
        else:
            # channel_indices is np.ndarray
            if np.array(channel_indices).size > 1 and np.any(np.diff(channel_indices) < 0):
                # get around h5py constraint that it does not allow datasets
                # to be indexed out of order
                sorted_channel_indices = np.sort(channel_indices)
                resorted_indices = np.array([list(sorted_channel_indices).index(ch) for ch in channel_indices])
                recordings = self.timeseries_data[start_frame:end_frame, sorted_channel_indices]
                traces = recordings[:, resorted_indices]
            else:
                traces = self.timeseries_data[start_frame:end_frame, channel_indices]

        return traces


# Create the reading function


read_nwb_recording = define_function_from_class(source_class=NwbRecordingExtractor, name="read_nwb_recording")
read_nwb_sorting = define_function_from_class(source_class=NwbSortingExtractor, name="read_nwb_sorting")
read_nwb_timeseries = define_function_from_class(source_class=NwbTimeSeriesExtractor, name="read_nwb_timeseries")


def read_nwb(file_path, load_recording=True, load_sorting=False, electrical_series_path=None):
    """Reads NWB file into SpikeInterface extractors.

    Parameters
    ----------
    file_path : str or Path
        Path to NWB file.
    load_recording : bool, default: True
        If True, the recording object is loaded.
    load_sorting : bool, default: False
        If True, the recording object is loaded.
    electrical_series_path : str or None, default: None
        The name of the ElectricalSeries (if multiple ElectricalSeries are present)

    Returns
    -------
    extractors : extractor or tuple
        Single RecordingExtractor/SortingExtractor or tuple with both
        (depending on "load_recording"/"load_sorting") arguments.
    """
    outputs = ()
    if load_recording:
        rec = read_nwb_recording(file_path, electrical_series_path=electrical_series_path)
        outputs = outputs + (rec,)
    if load_sorting:
        sorting = read_nwb_sorting(file_path, electrical_series_path=electrical_series_path)
        outputs = outputs + (sorting,)

    if len(outputs) == 1:
        outputs = outputs[0]

    return outputs


# Where each piece of a SortingAnalyzer lives in an NWB file. Each key is the analyzer object being loaded
# and maps to an ordered list of places to look, tried until one resolves. A user mapping merges over this
# one key by key (see `nwb_to_analyzer_mapping` in `read_nwb_sorting_analyzer`), and `None` disables a key.
# Each place is a dict whose "source" names the kind of place and whose other keys say which one:
#   * "units_columns": columns of the Units table
#   * "electrodes_columns": columns of the electrodes table
#   * "peak_channel_group": a Units column holding each unit's peak electrode id; the unit covers every
#     electrode in that electrode's group, ordered by the electrodes column "order_by"
DEFAULT_NWB_TO_ANALYZER_MAPPING = {
    # which electrodes each unit's waveform covers (sparsity, and where the templates are placed)
    "sparsity": [
        {"source": "units_columns", "electrodes": "electrodes"},
    ],
    # the probe contact positions, used when no recording is attached
    "channel_locations": [
        {"source": "electrodes_columns", "x": "rel_x", "y": "rel_y"},
    ],
    "templates": [
        {"source": "units_columns", "mean": "waveform_mean", "std": "waveform_sd"},
    ],
    # "columns" is "canonical_quality" (the columns named like a SpikeInterface quality metric), a list of
    # column names, or a dict from SpikeInterface metric name to column name
    "quality_metrics": [
        {"source": "units_columns", "columns": "canonical_quality"},
    ],
}


def _mapping_structural_colnames(mapping):
    """The Units columns that the mapping reads as structure (the electrodes region and the waveforms), so
    they are not classified as metrics or properties and are read even when ragged."""
    structural = set()
    for key in ("sparsity", "templates"):
        for place in mapping.get(key) or []:
            if place.get("source") == "units_columns":
                structural.update(place.get(role) for role in ("electrodes", "mean", "std") if place.get(role))
    return structural


def _mapping_waveform_colnames(mapping):
    """The Units columns that the mapping reads as waveforms. They are read apart from the rest of the table,
    only for the selected units (see `_read_unit_rows`)."""
    waveform_colnames = set()
    for place in mapping.get("templates") or []:
        if place.get("source") == "units_columns":
            waveform_colnames.update(place.get(role) for role in ("mean", "std") if place.get(role))
    return waveform_colnames


def _read_unit_rows(units_table, column, unit_rows):
    """Read the values of a Units column for the units at the (sorted) positions `unit_rows` only.

    Works on a pynwb table and on an h5py/zarr group, for regular and ragged columns, and returns one array per
    unit. It reads the range of rows from the first to the last selected unit in one request: over a stream a
    few large reads are much faster than many small ones, and the selected units are usually stored together
    (e.g. the units of one probe). At worst the range is the whole column, which is what reading it all costs.
    """
    column_object = units_table[column]
    if hasattr(units_table, "colnames"):  # pynwb: a ragged column is its VectorIndex
        ragged = hasattr(column_object, "target")
        data = column_object.target.data if ragged else column_object.data
        index = column_object.data if ragged else None
    else:  # h5py or zarr group
        data = column_object
        index = units_table[f"{column}_index"] if f"{column}_index" in units_table else None

    unit_rows = np.asarray(unit_rows)
    if unit_rows.size == 0:
        return []
    first, last = int(unit_rows[0]), int(unit_rows[-1])
    if index is None:
        values = np.asarray(data[first : last + 1])
        return [values[row - first] for row in unit_rows]

    # ragged: unit u holds the data rows stops[u - 1]:stops[u]
    stops = np.asarray(index[: last + 1], dtype="int64")
    starts = np.concatenate(([0], stops[:-1]))
    span_start = int(starts[first])
    values = np.asarray(data[span_start : int(stops[last])])
    return [values[starts[row] - span_start : stops[row] - span_start] for row in unit_rows]


def _resolve_nwb_to_analyzer_mapping(mapping, scalar_colnames, all_colnames):
    """Resolve the Units-table places of the mapping against the columns of the Units table.

    Returns which place gives each unit's electrodes, which columns hold the templates, which columns are
    quality metrics (as a dict from metric name to column) and which scalar columns become sorting
    properties.
    `scalar_colnames` are the 1D per-unit columns eligible to be metrics or properties, `all_colnames` is
    every column name.
    """
    from spikeinterface.metrics.quality import ComputeQualityMetrics

    resolved = {
        "unit_electrodes": None,
        "templates_column": None,
        "templates_std_column": None,
        "quality_metric_columns": {},
    }

    for place in mapping.get("sparsity") or []:
        kind = place.get("source")
        if kind == "units_columns" and place.get("electrodes") in all_colnames:
            resolved["unit_electrodes"] = place
            break
        if kind == "peak_channel_group" and place.get("peak_channel") in all_colnames:
            resolved["unit_electrodes"] = place
            break

    for place in mapping.get("templates") or []:
        if place.get("source") == "units_columns" and place.get("mean") in all_colnames:
            resolved["templates_column"] = place["mean"]
            std_column = place.get("std")
            resolved["templates_std_column"] = std_column if std_column in all_colnames else None
            break

    for place in mapping.get("quality_metrics") or []:
        if place.get("source") != "units_columns":
            continue
        spec = place.get("columns")
        if spec == "canonical_quality":
            canonical = set(ComputeQualityMetrics.get_metric_columns())
            columns = {c: c for c in scalar_colnames if c in canonical}
        elif isinstance(spec, dict):
            columns = {metric: column for metric, column in spec.items() if column in scalar_colnames}
        else:  # a list of column names, kept under their own names
            columns = {c: c for c in spec if c in scalar_colnames}
        resolved["quality_metric_columns"] = columns
        break

    # every scalar column not read as a quality metric becomes a sorting property
    claimed = set(resolved["quality_metric_columns"].values())
    resolved["property_colnames"] = [c for c in scalar_colnames if c not in claimed]
    return resolved


def _resolve_channel_location_columns(mapping, electrodes_colnames):
    """The (x, y) electrodes-table columns of the first "channel_locations" place present in the table."""
    for place in mapping.get("channel_locations") or []:
        if place.get("source") == "electrodes_columns":
            if place.get("x") in electrodes_colnames and place.get("y") in electrodes_colnames:
                return place["x"], place["y"]
    return None


def _electrode_rows_from_peak_channel_group(peak_electrode_ids, electrodes_table, order_by):
    """For each unit, the electrodes-table rows of every electrode in the group of its peak electrode,
    ordered by the `order_by` column (table order when `order_by` is None)."""
    if "group_name" not in electrodes_table.columns:
        raise ValueError("A 'peak_channel_group' place needs a 'group_name' column in the electrodes table.")
    if order_by is not None and order_by not in electrodes_table.columns:
        raise ValueError(f"The 'order_by' column {order_by!r} is not in the electrodes table.")
    peak_rows = electrodes_table.index.get_indexer(np.asarray(peak_electrode_ids))
    if np.any(peak_rows < 0):
        raise ValueError("Some peak electrode ids are not ids of the electrodes table.")
    group_names = electrodes_table["group_name"].to_numpy()
    rows_of_group = {}
    for group in np.unique(group_names):
        rows = np.flatnonzero(group_names == group)
        if order_by is not None:
            rows = rows[np.argsort(electrodes_table[order_by].to_numpy()[rows], kind="stable")]
        rows_of_group[group] = rows
    return [rows_of_group[group_names[row]] for row in peak_rows]


def read_nwb_sorting_analyzer(
    file_path: str | Path,
    electrical_series_path: str | None,
    t_start: float | None = None,
    sampling_frequency: float | None = None,
    recording_duration: float | None = None,
    unit_table_path: str | None = None,
    stream_mode: Literal["fsspec", "remfile", "zarr"] | None = None,
    stream_cache_path: str | Path | None = None,
    cache: bool = False,
    storage_options: dict | None = None,
    use_pynwb: bool = False,
    group_name: str | None = None,
    compute_extra: List[str] | None = ["unit_locations"],
    compute_extra_params: dict | None = None,
    nwb_to_analyzer_mapping: dict | None = None,
    rescale_templates_to_uV: bool = True,
    verbose: bool = False,
) -> SortingAnalyzer:
    """
    Build a SortingAnalyzer from the Units table of an NWB file.

    The analyzer is assembled from what the file stores, not recomputed: templates come from
    `waveform_mean` (and `waveform_sd`), sparsity from the per-unit `electrodes` region, quality metrics
    from the canonical quality-metric columns, and every other per-unit scalar column becomes a sorting
    property. Per-spike columns (e.g. spike amplitudes) are not read. Files that store these elsewhere can
    be read by passing `nwb_to_analyzer_mapping` (see the example below).

    Parameters
    ----------
    file_path : str or Path
        Path to the NWB file.
    electrical_series_path : str or None
        Path of the ElectricalSeries holding the recording the sorting was run on. It has no default, so
        attaching a recording is always an explicit choice. When given, that recording is attached to the
        analyzer and provides the channel ids, the channel groups (for `group_name`) and the time base
        (`sampling_frequency` and `t_start`, so neither can be passed as well). When None, the analyzer
        has no recording: the probe is built from the electrodes table and the recording duration is
        taken from `recording_duration`, or estimated (see `recording_duration`).
    t_start : float or None, default: None
        Time (in seconds, on the NWB session clock) of the recording's first sample. Only used when
        `electrical_series_path` is None, where it defaults to 0.
    sampling_frequency : float or None, default: None
        The sampling frequency in Hz. Only used when `electrical_series_path` is None. If None, it is read
        from the Units table ``resolution`` attribute.
    recording_duration : float or None, default: None
        Duration of the recording in seconds, used when `electrical_series_path` is None. If None, the
        duration is estimated from the spike times and a warning is raised: the metrics stored in the file
        are unaffected, but recomputing metrics that depend on the duration (e.g. firing_rate,
        presence_ratio, isi_violation) will give wrong values.
    unit_table_path : str or None, default: None
        The path of the Units table in the NWB file. If None, the canonical ``/units`` table is used.
    stream_mode : "fsspec" | "remfile" | "zarr" | None, default: None
        The streaming mode to use. If None it assumes the file is on the local disk.
    stream_cache_path : str or Path or None, default: None
        Local path for caching. If None it uses the system temporary directory.
    cache : bool, default: False
        If True, the file is cached in the file passed to stream_cache_path.
    storage_options : dict or None, default: None
        Additional kwargs (e.g. AWS credentials) passed to the zarr.open convenience function.
        Only used with the "zarr" stream_mode.
    use_pynwb : bool, default: False
        Uses the pynwb library to read the NWB file. If False, h5py (or zarr) is used directly.
    group_name : str or None, default: None
        The electrode group whose units are loaded. Required when the units span more than one group.
    compute_extra : list of str or None, default: ["unit_locations"]
        Extensions to compute on the analyzer after it is built.
    compute_extra_params : dict or None, default: None
        Parameters passed to `analyzer.compute()` for `compute_extra`.
    nwb_to_analyzer_mapping : dict or None, default: None
        Where each analyzer object lives in the file, merged key by key over
        `DEFAULT_NWB_TO_ANALYZER_MAPPING`. Each key is an analyzer object ("sparsity", "channel_locations",
        "templates", "quality_metrics", ...) and maps to a list of places tried in order. Setting a key to
        None disables it.
    rescale_templates_to_uV : bool, default: True
        Convert the templates to microvolts. The scale comes from the `unit` attribute of `waveform_mean` when
        it is set to something other than the default "volts", and is inferred from the magnitude otherwise.
    verbose : bool, default: False
        If True, print progress messages.

    Returns
    -------
    sorting_analyzer : SortingAnalyzer
        An in-memory SortingAnalyzer with the `random_spikes` and `templates` extensions (when the file
        stores templates), `quality_metrics` (when it stores canonical metric columns) and `compute_extra`.

    Notes
    -----
    `random_spikes` is set to cover every spike, because it is a required dependency of `templates`.
    Without a recording, extensions that need traces (e.g. waveforms) cannot be computed. With a
    recording they can, but recompute `random_spikes` first to extract waveforms from a subset of spikes,
    and note that recomputing `templates` replaces the templates read from the file.

    Examples
    --------
    The Allen Institute Neuropixels files on DANDI (e.g. 000021, 000253) have no Units `electrodes` column.
    Each unit stores its peak electrode id in `peak_channel_id` and its waveform on every electrode of that
    probe, the electrode positions are in `probe_horizontal_position` and `probe_vertical_position`, and
    some metric columns use other names:

    >>> allen_mapping = {
    ...     "sparsity": [{"source": "peak_channel_group", "peak_channel": "peak_channel_id", "order_by": "local_index"}],
    ...     "channel_locations": [
    ...         {"source": "electrodes_columns", "x": "probe_horizontal_position", "y": "probe_vertical_position"}
    ...     ],
    ...     "quality_metrics": [{"source": "units_columns", "columns": {
    ...         "amplitude_cutoff": "amplitude_cutoff", "d_prime": "d_prime", "firing_rate": "firing_rate",
    ...         "isi_violations_ratio": "isi_violations", "isolation_distance": "isolation_distance",
    ...         "l_ratio": "l_ratio", "nn_hit_rate": "nn_hit_rate", "nn_miss_rate": "nn_miss_rate",
    ...         "presence_ratio": "presence_ratio", "silhouette": "silhouette_score", "snr": "snr",
    ...     }}],
    ... }
    >>> analyzer = read_nwb_sorting_analyzer(
    ...     file_path, electrical_series_path=None, group_name="probeA", nwb_to_analyzer_mapping=allen_mapping
    ... )  # doctest: +SKIP
    """
    # the user mapping merges key by key over DEFAULT_NWB_TO_ANALYZER_MAPPING; see its comment
    mapping = dict(DEFAULT_NWB_TO_ANALYZER_MAPPING)
    if nwb_to_analyzer_mapping is not None:
        mapping.update(nwb_to_analyzer_mapping)
    # The recording is attached only when the caller names its ElectricalSeries. Guessing it would attach
    # whatever single series the file holds (e.g. LFP), and a failed load would silently fall back to the
    # recordingless case. electrical_series_path=None is the explicit opt-out.
    if electrical_series_path is not None:
        recording = NwbRecordingExtractor(
            file_path=file_path,
            electrical_series_path=electrical_series_path,
            stream_mode=stream_mode,
            stream_cache_path=stream_cache_path,
            cache=cache,
            storage_options=storage_options,
            use_pynwb=use_pynwb,
        )
        # the ElectricalSeries provides the time base, so t_start is passed through as given and the
        # sorting raises if the caller also set it
        t_start_tmp = t_start
    else:
        recording = None
        t_start_tmp = 0 if t_start is None else t_start

    sorting = NwbSortingExtractor(
        file_path=file_path,
        electrical_series_path=electrical_series_path,
        unit_table_path=unit_table_path,
        stream_mode=stream_mode,
        stream_cache_path=stream_cache_path,
        cache=cache,
        storage_options=storage_options,
        use_pynwb=use_pynwb,
        t_start=t_start_tmp,
        sampling_frequency=sampling_frequency,
        load_unit_properties=False,  # columns are read deliberately below, into their extensions
    )

    # Read the spike count of each unit (from spike_times_index, ~KB) and, when the duration has to be estimated,
    # the last stored spike time (one chunk) from the NWB arrays now. A group selection below replaces `sorting`
    # with a UnitsSelectionSorting, which could only get them by building the parent's whole spike vector
    # (~130-480 MB).
    sorting_segment = sorting._sorting_segments[0]
    per_unit_spike_counts = np.diff(sorting_segment.spike_times_index_data[:], prepend=0)
    last_stored_spike_time = None
    if recording is None and recording_duration is None:
        spike_times_data = sorting_segment.spike_times_data
        last_stored_spike_time = 0.0 if spike_times_data.shape[0] == 0 else float(np.asarray(spike_times_data[-1]))
    # Recordingless case without a `t_start`: leave it at 0 (set when the sorting was constructed). NWB spike times are
    # in seconds from session start, so they are always >= 0 and map to non-negative frames with
    # t_start = 0. Anchoring t_start to the first spike would only remove empty space before it on the
    # timeline (cosmetic) and would cost a streamed read, so we skip it to keep the build cheap.

    # Read the Units table deliberately. Classify each column and only materialize the ones that
    # become part of the analyzer: `waveform_mean` (templates), the `electrodes` region (sparsity), the
    # per-unit numeric metric columns (quality/template metrics), and the per-unit label columns
    # (identity properties). The large per-spike columns (spike amplitudes, spike depths, each as long
    # as the whole spike vector) are never read here, which is what makes streaming this table viable.
    if use_pynwb:
        from hdmf.common import VectorIndex

        units_table = sorting.units_table
        colnames = list(units_table.colnames)
        # ragged columns (per-spike data) are excluded so to_dataframe never reads them; electrodes is
        # ragged too but is the per-unit region needed for sparsity
        # the structural columns (electrodes region, waveforms) are kept even when ragged, and the waveforms
        # are read later, only for the selected units
        structural = _mapping_structural_colnames(mapping)
        waveform_colnames = _mapping_waveform_colnames(mapping)
        excluded_colnames = {
            c
            for c in colnames
            if c in waveform_colnames or (c not in structural and isinstance(units_table[c], VectorIndex))
        }
        units = units_table.to_dataframe(index=True, exclude=excluded_colnames)
        metric_colnames = [c for c in units.columns if c not in structural and units[c].dtype.kind in "fiu"]
        label_colnames = [
            c
            for c in units.columns
            if c not in structural
            and units[c].dtype.kind == "O"
            and not isinstance(units[c].iloc[0], (list, np.ndarray))
        ]
    else:
        units_group = sorting.units_table
        colnames = list(units_group.keys())
        structural = {"id", "spike_times"} | _mapping_structural_colnames(mapping)
        metric_colnames, label_colnames = [], []
        for column_name in colnames:
            if column_name.endswith("_index") or column_name in structural or f"{column_name}_index" in colnames:
                continue  # index columns, structural columns, and ragged/per-spike columns
            dataset = units_group[column_name]
            if dataset.attrs.get("neurodata_type") == "DynamicTableRegion":
                continue  # e.g. max_electrode: a per-unit reference into electrodes, not a metric
            if dataset.ndim == 1 and dataset.dtype.kind in "fiu":
                metric_colnames.append(column_name)
            elif dataset.ndim == 1 and dataset.dtype.kind in "OSU":
                label_colnames.append(column_name)

    # Resolve the mapping against the Units columns: where each unit's electrodes come from, which column
    # holds the templates, and which scalar columns are quality metrics vs plain sorting properties.
    scalar_colnames = metric_colnames + label_colnames
    resolved = _resolve_nwb_to_analyzer_mapping(mapping, scalar_colnames, colnames)
    unit_electrodes = resolved["unit_electrodes"]
    templates_column = resolved["templates_column"]
    templates_std_column = resolved["templates_std_column"]
    quality_metric_columns = resolved["quality_metric_columns"]
    property_colnames = resolved["property_colnames"]
    electrodes_column = None
    if unit_electrodes is not None and unit_electrodes["source"] == "units_columns":
        electrodes_column = unit_electrodes["electrodes"]

    # the unit and alignment attributes of the templates column (read before a group selection replaces `sorting`)
    units_table_object = sorting.units_table
    templates_attributes = {}
    if templates_column is not None:
        templates_attributes = _column_attributes(units_table_object, templates_column)

    if not use_pynwb:
        # deliberate read: only the electrodes region and the scalar columns that become metrics or properties
        # are materialized here; ragged/per-spike columns are not, and the waveforms are read later, only for
        # the selected units
        needed = [electrodes_column] if electrodes_column in colnames else []
        needed += scalar_colnames
        units = _create_df_from_nwb_table(units_group, columns=needed)

    # positions in the Units table of the units that are loaded, narrowed by a group selection below
    unit_rows = np.arange(len(units))

    if use_pynwb:
        electrodes_table = sorting._reader.nwbfile.electrodes.to_dataframe(index=True)
    else:
        electrodes_table = _create_df_from_nwb_table(sorting._reader.file["/general/extracellular_ephys/electrodes"])

    # each unit's electrodes, as rows of the electrodes table
    electrodes_indices = None
    if electrodes_column is not None:
        # the schema also allows a non-ragged electrodes column (one electrode row per unit, no
        # electrodes_index); make every unit's region an array so both layouts are handled the same way
        electrodes_indices = [np.atleast_1d(region) for region in units[electrodes_column]]
    elif unit_electrodes is not None:  # "peak_channel_group"
        electrodes_indices = _electrode_rows_from_peak_channel_group(
            units[unit_electrodes["peak_channel"]].to_numpy(), electrodes_table, unit_electrodes.get("order_by")
        )

    if electrodes_indices is not None:
        # here we assume all groups are the same for each unit, so we just check one.
        if "group_name" in electrodes_table.columns:
            group_names = np.array([electrodes_table.iloc[int(ei[0])]["group_name"] for ei in electrodes_indices])
            unique_group_names = np.unique(group_names)
            available_groups = ", ".join(repr(str(name)) for name in unique_group_names)
            if group_name is None and len(unique_group_names) > 1:
                raise ValueError(
                    f"The units span {len(unique_group_names)} electrode groups. Pass `group_name` to load one: "
                    f"{available_groups}"
                )
            if group_name is not None and group_name not in unique_group_names:
                raise ValueError(f"No units in group {group_name!r}. The units' groups are: {available_groups}")
            if group_name is not None and len(unique_group_names) > 1:
                unit_mask = group_names == group_name
                if verbose:
                    print(f"Selecting {sum(unit_mask)} / {len(units)} units from {group_name}")
                sorting = sorting.select_units(unit_ids=sorting.unit_ids[unit_mask])
                units = units.loc[units.index[unit_mask]]
                unit_rows = unit_rows[unit_mask]
                per_unit_spike_counts = per_unit_spike_counts[unit_mask]
                electrodes_indices = [region for region, keep in zip(electrodes_indices, unit_mask) if keep]

    # Every scalar column not claimed as a quality metric becomes a sorting property (labels like
    # cluster_uuid, and any non-canonical numeric column). Properties show up in the GUI's unit table
    # alongside metrics, so nothing is lost, without asserting an unknown column is a "quality metric".
    for property_column in property_colnames:
        if property_column in units.columns and len(units[property_column]) == sorting.get_num_units():
            sorting.set_property(property_column, units[property_column].values)

    # Obtain a recording for the analyzer. With a real recording we use it directly. Without one (the
    # streaming curation case) we build a lightweight placeholder recording that carries only the probe
    # geometry, hand it to the standard constructor, and drop it afterwards. This mirrors
    # `read_kilosort_as_analyzer` and avoids hand-assembling `rec_attributes` and channel ids.
    if recording is not None:
        group_names = np.unique(recording.get_channel_groups())
        if group_name is not None and len(group_names) > 1:
            recording = recording.split_by("group")[group_name]
        analyzer_recording = recording
        analyzer_channel_ids = list(recording.get_channel_ids())
    else:
        # The placeholder recording only needs to loosely bound the timeline: it is dropped right after the
        # build and its length feeds the GUI time axis, not any curation quantity. Reading the full
        # spike_times array for the exact last spike would cost ~130 MB over a stream, so instead read only
        # the last stored spike (one chunk, ~4 MB) and double it. spike_times is stored per-unit-
        # concatenated (not globally time-sorted), so the last stored value is a lower bound on the true
        # last spike; doubling generously covers the gap while over-estimating only adds a harmless empty
        # tail.
        if recording_duration is not None:
            placeholder_duration = recording_duration
        else:
            placeholder_duration = max(last_stored_spike_time * 2.0, 1.0)
            warnings.warn(
                "No recording attached and no `recording_duration` given, so the recording duration is estimated. "
                "Recomputing metrics that depend on it (firing_rate, presence_ratio, isi_violation, rp_violation, "
                "sliding_rp_violation, firing_range, amplitude_cv, drift) will give wrong values. The metrics "
                "stored in the file are unaffected. Pass `recording_duration` (in seconds) if it is known."
            )
        if electrodes_indices is None:
            raise ValueError(
                "Without a recording, the channels are taken from the electrodes of each unit, but no 'sparsity' "
                "place of the mapping was found in the Units table (by default the 'electrodes' column). Set "
                "'sparsity' in `nwb_to_analyzer_mapping` to where the file stores each unit's electrodes."
            )
        location_columns = _resolve_channel_location_columns(mapping, electrodes_table.columns)
        if location_columns is None:
            raise ValueError(
                "No 'channel_locations' place of the mapping was found in the electrodes table (by default the "
                "'rel_x' and 'rel_y' columns). Set 'channel_locations' in `nwb_to_analyzer_mapping` to the "
                "columns holding the electrode positions."
            )
        analyzer_recording, analyzer_channel_ids = _make_placeholder_recording_from_electrodes(
            sorting,
            electrodes_table,
            electrodes_indices,
            location_columns,
            duration=placeholder_duration,
            verbose=verbose,
        )

    # Per-unit sparsity and channel map from the Units `electrodes` region. Each unit's `waveform_mean`
    # is stored only on a subset of channels (near its peak); the region gives which channels those are.
    # We use it both for the analyzer sparsity and to scatter the waveforms onto their true channel
    # positions instead of stacking the sparse block densely.
    sparsity, unit_local_channels = _make_sparsity_from_electrodes(
        sorting, electrodes_table, electrodes_indices, analyzer_channel_ids
    )

    # Instantiate the analyzer through the standard constructor. For the recordingless case keep the
    # lazy sorting (copy_sorting=False) so spike_times is read on demand rather than materialized here,
    # and drop the placeholder recording once its geometry has been captured into rec_attributes.
    analyzer = SortingAnalyzer.create_memory(
        sorting=sorting,
        recording=analyzer_recording,
        sparsity=sparsity,
        return_in_uV=True,
        peak_sign="neg",
        peak_mode="extremum",
        rec_attributes=None,
        copy_sorting=recording is not None,
    )
    if recording is None:
        analyzer._recording = None

    num_channels = len(analyzer_channel_ids)

    # templates (from the resolved templates column), and the required random_spikes extension
    if templates_column is not None and unit_local_channels is not None:
        # random_spikes only needs the total spike count of the selected units, read above
        total_num_spikes = int(per_unit_spike_counts.sum())
        _make_random_spikes(analyzer, total_num_spikes)
        waveform_mean_rows = _read_unit_rows(units_table_object, templates_column, unit_rows)
        waveform_sd_rows = None
        if templates_std_column is not None:
            waveform_sd_rows = _read_unit_rows(units_table_object, templates_std_column, unit_rows)
        _make_templates(
            analyzer,
            templates_column,
            waveform_mean_rows,
            waveform_sd_rows,
            unit_local_channels,
            num_channels,
            rescale_to_uV=rescale_templates_to_uV,
            waveform_unit=templates_attributes.get("unit"),
            time_before_peak_ms=templates_attributes.get("time_before_peak_in_ms"),
        )

    # the resolved quality-metric columns -> quality_metrics extension
    _make_metrics(analyzer, units, quality_metric_columns, verbose=verbose)

    # compute extra required
    if compute_extra is not None:
        if verbose:
            print(f"Computing extra extensions: {compute_extra}")
        compute_extra_params = {} if compute_extra_params is None else compute_extra_params
        analyzer.compute(compute_extra, **compute_extra_params)

    return analyzer


def _make_placeholder_recording_from_electrodes(
    sorting, electrodes_table, electrodes_indices, location_columns, duration, verbose=False
):
    """Build a lightweight placeholder recording that carries only the probe geometry of the electrodes
    a unit's waveforms live on, for the recordingless (streaming) case.

    Mirrors `read_kilosort_as_analyzer`: `generate_ground_truth_recording` produces a fully lazy
    recording (noise generated on the fly, no traces materialized) whose only purpose is to feed probe
    geometry, channel ids, and a bounding length into the standard analyzer constructor. The caller drops
    the recording (`analyzer._recording = None`) right after construction. Returns the recording and the
    ordered channel ids.
    """
    from probeinterface import Probe

    # union of electrode rows referenced by any unit, in sorted order
    electrode_indices_all = []
    for region in electrodes_indices:
        electrode_indices_all.extend(region)
    electrode_indices_all = np.sort(np.unique(electrode_indices_all))
    if verbose:
        print(f"Found {len(electrode_indices_all)} electrodes")
    electrodes_table_sliced = electrodes_table.iloc[electrode_indices_all]

    if "channel_name" in electrodes_table_sliced:
        # channel_name is already decoded to str at the source (_create_df_from_nwb_table), but pandas
        # holds string columns as object dtype; cast to a numpy unicode array so SpikeInterface accepts
        # the channel ids (object-dtype ids are rejected).
        channel_ids = np.asarray(electrodes_table_sliced["channel_name"][:], dtype=str)
    else:
        channel_ids = electrodes_table_sliced.index.to_numpy()

    x_column, y_column = location_columns
    locations = np.array([electrodes_table_sliced[x_column][:], electrodes_table_sliced[y_column][:]]).T

    probe = Probe(si_units="um")
    probe.set_contacts(locations, shapes="circle", shape_params={"radius": 1})
    probe.set_device_channel_indices(np.arange(len(channel_ids)))

    recording, _ = generate_ground_truth_recording(
        durations=[duration],
        sampling_frequency=sorting.sampling_frequency,
        probe=probe,
        num_units=1,
        seed=0,
    )
    recording = recording.rename_channels(channel_ids)
    return recording, list(channel_ids)


def _make_sparsity_from_electrodes(sorting, electrodes_table, electrodes_indices, analyzer_channel_ids):
    """Build the analyzer `ChannelSparsity` and the per-unit local channel lists from the Units
    `electrodes` region, mapping each unit's electrode rows onto positions in `analyzer_channel_ids`.
    Returns (sparsity, unit_local_channels), or (None, None) if there is no electrodes region."""
    if electrodes_indices is None:
        return None, None

    num_channels = len(analyzer_channel_ids)
    if "channel_name" in electrodes_table.columns:
        electrode_row_to_channel_id = electrodes_table["channel_name"].to_numpy()
    else:
        electrode_row_to_channel_id = electrodes_table.index.to_numpy()
    position_of_channel_id = {channel_id: pos for pos, channel_id in enumerate(analyzer_channel_ids)}

    # Every electrode of a unit has to be an analyzer channel. Only an attached recording can miss one (without it
    # the channels are built from the units' electrodes), and then the recording does not match the sorting.
    missing_electrodes = {}
    for unit_id, region in zip(sorting.unit_ids, electrodes_indices):
        missing = [electrode_row_to_channel_id[int(row)] for row in region]
        missing = [channel_id for channel_id in missing if channel_id not in position_of_channel_id]
        if len(missing) > 0:
            missing_electrodes[unit_id] = missing
    if len(missing_electrodes) > 0:
        examples = ", ".join(f"{unit_id}: {missing}" for unit_id, missing in list(missing_electrodes.items())[:5])
        raise ValueError(
            f"{len(missing_electrodes)} units have electrodes that are not channels of the recording ({examples}), "
            "so the recording does not match the sorting. Check that `electrical_series_path` is the series the "
            "sorting was run on, or pass `electrical_series_path=None`."
        )

    unit_local_channels = []
    sparsity_mask = np.zeros((sorting.get_num_units(), num_channels), dtype=bool)
    for unit_index, region in enumerate(electrodes_indices):
        positions = [position_of_channel_id[electrode_row_to_channel_id[int(row)]] for row in region]
        unit_local_channels.append(positions)
        sparsity_mask[unit_index, positions] = True
    sparsity = ChannelSparsity(
        mask=sparsity_mask,
        unit_ids=np.asarray(sorting.unit_ids),
        channel_ids=np.asarray(analyzer_channel_ids),
    )
    return sparsity, unit_local_channels


def _make_random_spikes(analyzer, total_num_spikes):
    """Attach the required `random_spikes` extension, always using the "all" method.

    With no recording this extension is never used to extract waveforms (there are no traces), but it is a
    required dependency of templates, so it must exist and be consistent with the sorting's spike count.
    `method="all"` means the indices are just `arange(total_num_spikes)`; the caller supplies the count
    (read cheaply from `spike_times_index`) so this never materializes the spike vector.
    """

    random_spikes_ext = ComputeRandomSpikes(sorting_analyzer=analyzer)
    random_spikes_ext.set_params(method="all")
    random_spikes_ext.data["random_spikes_indices"] = np.arange(total_num_spikes, dtype="int64")
    random_spikes_ext.run_info["run_completed"] = True
    analyzer.extensions["random_spikes"] = random_spikes_ext


# factor from a waveform `unit` attribute to microvolts
_WAVEFORM_UNIT_TO_UV = {"volts": 1e6, "V": 1e6, "millivolts": 1e3, "mV": 1e3, "microvolts": 1.0, "uV": 1.0, "µV": 1.0}


def _column_attributes(units_table, column):
    """The attributes of a Units column, from a pynwb table or an h5py/zarr group."""
    column_object = units_table[column]
    column_object = getattr(column_object, "target", column_object)  # a ragged pynwb column is its VectorIndex
    dataset = getattr(column_object, "data", column_object)
    attributes = {}
    for key, value in getattr(dataset, "attrs", {}).items():
        attributes[key] = value.decode("utf-8") if isinstance(value, bytes) else value
    return attributes


def _infer_template_scale_to_uV(dense_templates):
    """Infer the factor that brings templates into microvolts, SpikeInterface's convention.

    Used when the waveform `unit` attribute cannot be trusted (see `_make_templates`). An extracellular spike
    peaks at roughly tens to hundreds of microvolts, so pick the factor in {1, 1e3, 1e6} that lands the median
    per-unit peak in that physiological window. This reads no extra data (it operates on the already-built
    templates). Returns 1.0 if the magnitude is unusable (all zero).
    """
    per_unit_peak = np.abs(dense_templates).max(axis=(1, 2))
    per_unit_peak = per_unit_peak[per_unit_peak > 0]
    if per_unit_peak.size == 0:
        return 1.0
    median_peak = float(np.median(per_unit_peak))
    for factor in (1.0, 1e3, 1e6):
        if 5.0 <= median_peak * factor <= 2000.0:
            return factor
    return 1.0


def _make_templates(
    analyzer,
    templates_column,
    waveform_mean_rows,
    waveform_sd_rows,
    unit_local_channels,
    num_channels,
    rescale_to_uV=False,
    waveform_unit=None,
    time_before_peak_ms=None,
):
    """Attach the `templates` extension from the waveforms of the resolved templates column (and its std
    column, when there is one), one array per unit, scattering each unit's sparse waveform block onto its true
    channel positions. `waveform_unit` and `time_before_peak_ms` are the `unit` and `time_before_peak_in_ms`
    attributes of the templates column, when it has them."""

    waveform_mean = np.array([np.asarray(t, dtype="float") for t in waveform_mean_rows])
    # The schema also allows one waveform per unit with no electrode axis (e.g. DANDI 000363). It belongs to
    # the unit's electrode only when the region has exactly one, otherwise we cannot tell which one it is.
    single_channel = waveform_mean.ndim == 2
    if single_channel:
        if any(len(positions) != 1 for positions in unit_local_channels):
            warnings.warn(
                f"`{templates_column}` has one waveform per unit but some units have several electrodes, "
                "so the electrode of each waveform is unknown. The templates extension is not loaded."
            )
            return
        waveform_mean = waveform_mean[:, :, np.newaxis]
    # Some writers store each unit's waveform as electrodes x samples (e.g. the Allen Institute files)
    # instead of the schema's samples x electrodes. We read it in that orientation when every unit's waveform
    # has exactly one row per electrode of the unit and a different number of columns.
    electrodes_by_samples = len(unit_local_channels) > 0 and all(
        waveform_mean.shape[1] == len(positions) and waveform_mean.shape[2] != len(positions)
        for positions in unit_local_channels
    )
    if electrodes_by_samples:
        waveform_mean = waveform_mean.transpose(0, 2, 1)
    num_samples_template = waveform_mean.shape[1]

    # Scatter each unit's waveform onto its channels: column i is the unit's electrodes-region entry i. In
    # the schema's single waveform array every unit has the same number of columns, so a writer whose units
    # cover different numbers of electrodes pads the shorter ones at the end (e.g. the IBL files). The first
    # k = len(region) columns are the unit's electrodes and the padding after them is dropped by [:, :k].
    dense_templates = np.zeros((analyzer.get_num_units(), num_samples_template, num_channels), dtype="float32")
    for unit_index, positions in enumerate(unit_local_channels):
        k = len(positions)
        dense_templates[unit_index][:, positions] = waveform_mean[unit_index][:, :k]

    # Convert to microvolts when requested, applying the same factor to the std templates below. Before NWB
    # 2.11 the waveform `unit` attribute was fixed to "volts" whatever the real scale, and since then it can
    # be set but still defaults to "volts". So a unit other than "volts" is trusted, and otherwise the factor
    # is inferred from the template magnitude. It can be turned off to keep the file's native unit, since the
    # scale does not affect peak channel, shape, location, or sparsity.
    template_scale = 1.0
    if rescale_to_uV:
        template_scale = None if waveform_unit == "volts" else _WAVEFORM_UNIT_TO_UV.get(waveform_unit)
        if template_scale is None:
            template_scale = _infer_template_scale_to_uV(dense_templates)
    if template_scale != 1.0:
        dense_templates *= template_scale

    # scalar alignment (nbefore): the `time_before_peak_in_ms` attribute (NWB 2.11) when the file has it,
    # otherwise the sample where the average peak-channel amplitude is largest
    if time_before_peak_ms is not None:
        nbefore = int(round(float(time_before_peak_ms) * analyzer.sampling_frequency / 1000))
    else:
        peak_amplitude_per_sample = np.abs(np.nan_to_num(waveform_mean)).max(axis=2).mean(axis=0)
        nbefore = int(np.argmax(peak_amplitude_per_sample))

    templates_ext = ComputeTemplates(sorting_analyzer=analyzer)
    templates_ext.data["average"] = dense_templates
    operators = ["average"]

    # Only expose the "std" operator when the file actually stores a std column (resolved). Fabricating a
    # zero std would falsely imply the unit's spikes have no waveform variability, so when it is absent we
    # declare only "average" rather than inventing data.
    if waveform_sd_rows is not None:
        waveform_sd = np.array([np.asarray(t, dtype="float") for t in waveform_sd_rows])
        if single_channel:
            waveform_sd = waveform_sd[:, :, np.newaxis]
        if electrodes_by_samples:
            waveform_sd = waveform_sd.transpose(0, 2, 1)
        dense_std = np.zeros((analyzer.get_num_units(), num_samples_template, num_channels), dtype="float32")
        for unit_index, positions in enumerate(unit_local_channels):
            k = len(positions)
            dense_std[unit_index][:, positions] = waveform_sd[unit_index][:, :k]
        if template_scale != 1.0:
            dense_std *= template_scale
        templates_ext.data["std"] = dense_std
        operators.append("std")

    templates_ext.set_params(
        ms_before=nbefore / analyzer.sampling_frequency * 1000,
        ms_after=(num_samples_template - nbefore) / analyzer.sampling_frequency * 1000,
        operators=operators,
    )
    templates_ext.run_info["run_completed"] = True
    analyzer.extensions["templates"] = templates_ext


def _make_metrics(analyzer, units, quality_metric_columns, verbose=False):
    """Attach the `quality_metrics` extension from the resolved quality-metric columns, a dict from metric
    name to Units column. Other per-unit
    scalar columns are loaded as sorting properties instead (see the caller), and `template_metrics` is
    never synthesized from value columns because it carries structured data a values-only table lacks."""
    import pandas as pd
    from spikeinterface.metrics.quality import ComputeQualityMetrics

    quality_metric_df = pd.DataFrame(index=analyzer.unit_ids)
    for metric_name, column in quality_metric_columns.items():
        if column in units.columns:
            quality_metric_df.loc[:, metric_name] = units[column].values

    if len(quality_metric_df.columns) > 0:
        if verbose:
            print("Adding quality metrics")
        quality_metrics_ext = ComputeQualityMetrics(analyzer)
        quality_metrics_ext.data["metrics"] = quality_metrics_ext._cast_metrics(quality_metric_df)
        quality_metrics_ext.run_info["run_completed"] = True
        analyzer.extensions["quality_metrics"] = quality_metrics_ext


def _create_df_from_nwb_table(group, columns=None):
    """Makes pandas DataFrame from hdf5/zarr NWB group.

    If `columns` is given, only those columns (plus the `id` index) are read; the data of every other
    column is never touched. This lets callers avoid materializing large columns, e.g. the per-spike
    arrays of a Units table (spike amplitudes, spike depths), when only a few columns are needed.
    """
    import pandas as pd

    all_colnames = list(group.keys())
    if columns is None:
        colnames = all_colnames
    else:
        colnames = [c for c in ["id", *columns] if c in all_colnames]
    data = {}
    for col in colnames:
        if col.endswith("_index") and col[: -len("_index")] in all_colnames:
            continue  # the index of a ragged column (e.g. spike_times_index), read with that column
        item = group[col][:]
        if f"{col}_index" in all_colnames:
            item = np.split(item, group[f"{col}_index"][:])[:-1]
            data[col] = item
        elif item.ndim > 1:
            data[col] = [item_flat for item_flat in item]
        else:
            if item.dtype.kind in ("O", "S"):
                # HDF5 stores string columns as variable-length or fixed-length bytes (e.g. b"AP0",
                # b"Probe00"). Decode to str at the source so every caller gets plain strings: channel and
                # group ids must be str (SpikeInterface rejects object-dtype byte-string ids), and group
                # selection compares the column against a str argument.
                item = np.array([v.decode("utf-8") if isinstance(v, bytes) else v for v in item])
            data[col] = item
    df = pd.DataFrame(data=data)
    df.set_index("id", inplace=True)
    return df
