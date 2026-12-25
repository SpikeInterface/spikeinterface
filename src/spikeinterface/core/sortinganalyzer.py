from typing import Literal, Optional, Any, Iterable
from pathlib import Path
from itertools import chain
import os
import json
import math
import pickle
import weakref
import shutil
import warnings
import importlib
from copy import copy
from packaging.version import parse
from time import perf_counter

import numpy as np
import zarr

import probeinterface
import spikeinterface
from spikeinterface.core import BaseRecording, BaseSorting, aggregate_channels, aggregate_units
from spikeinterface.core.waveform_tools import has_exceeding_spikes

from .recording_tools import get_rec_attributes, do_recording_attributes_match
from .core_tools import (
    check_json,
    retrieve_importing_provenance,
    is_path_remote,
    clean_zarr_folder_name,
)
from .sorting_tools import (
    generate_unit_ids_for_merge_group,
    generate_unit_ids_for_split,
    check_unit_splits_consistency,
    _get_ids_after_merging,
    _get_ids_after_splitting,
)
from .job_tools import split_job_kwargs, fix_job_kwargs
from .numpyextractors import NumpySorting
from .sparsity import ChannelSparsity, estimate_sparsity
from .sortingfolder import NumpyFolderSorting
from .zarrextractors import get_default_zarr_compressor, ZarrSortingExtractor, super_zarr_open
from .zarr_tools import (
    iterate_zarr_group,
    get_zarr_attr_or_legacy_object,
    write_json_array,
    write_pickle_array,
    read_encoded_array,
)
from .node_pipeline import run_node_pipeline

# Ignore Zarr consolidated metadata warning
warnings.filterwarnings(
    "ignore",
    message="Consolidated metadata is currently not part",
    category=UserWarning,
)

# Typing hints
PeakSignType = Literal["both", "neg", "pos"]
PeakModeType = Literal["extremum", "at_index", "peak_to_peak"]


# high level function
def create_sorting_analyzer(
    sorting: BaseSorting | dict[Any, BaseSorting],
    recording: BaseRecording | dict[Any, BaseRecording],
    format: Literal["memory", "binary_folder", "zarr"] = "memory",
    folder: str | Path | None = None,
    main_channel_indices: np.ndarray | None = None,
    lazy: bool = False,
    peak_sign: PeakSignType = "both",
    peak_mode: PeakModeType = "extremum",
    num_spikes_for_main_channel: int = 100,
    seed: int | None = None,
    sparse: bool = True,
    sparsity: ChannelSparsity | None = None,
    set_sparsity_by_dict_key: bool = False,
    return_in_uV: bool = True,
    overwrite: bool = False,
    backend_options: dict[str, Any] | None = None,
    sparsity_kwargs: dict[str, Any] | None = None,
    job_kwargs: dict[str, Any] | None = None,
    **extra_kwargs,
) -> "SortingAnalyzer":
    """
    Create a SortingAnalyzer by pairing a Sorting and the corresponding Recording.

    This object will handle a list of AnalyzerExtension for all the post processing steps like: waveforms,
    templates, unit locations, spike locations, quality metrics ...

    This object will be also use used for plotting purpose.

    The main_channel_indices can be externally provided. If not, then this is taken from
    sorting property. If not, then the main_channel_indices is estimated using
    `estimate_templates_with_accumulator()`  which is fast and parallel but need to traverse
    the recording.


    Parameters
    ----------
    sorting : Sorting | dict
        The sorting object, or a dict of them
    recording : Recording | dict
        The recording object, or a dict of them
    folder : str or Path or None, default: None
        The folder where analyzer is cached
    format : "memory | "binary_folder" | "zarr", default: "memory"
        The mode to store analyzer. If "folder", the analyzer is stored on disk in the specified folder.
        The "folder" argument must be specified in case of mode "folder".
        If "memory" is used, the analyzer is stored in RAM. Use this option carefully!
    main_channel_indices : None | np.array
        The main_channel_indices can be externally provided
    peak_sign : "both" | "neg" | "pos"
        When main channel is estimated, the peak sign used to find the main channel.
    peak_mode : "extremum" | "at_index" | "peak_to_peak", default: "extremum"
        Where the amplitude is computed
        * "extremum" : take the peak value (max or min depending on `peak_sign`)
        * "at_index" : take value at `nbefore` index
        * "peak_to_peak" : take the peak-to-peak amplitude
    num_spikes_for_main_channel : int, default: 100
        How many spikes per units to compute the main channel.
    seed : int | None, default: None
        Random seed for reproducibility when estimating main channel indices. None means no seed is set.
    sparse : bool, default: True
        If True, then a sparsity mask is computed using the `estimate_sparsity()` function using
        a few spikes to get an estimate of dense templates to create a ChannelSparsity object.
        Then, the sparsity will be propagated to all ResultExtention that handle sparsity (like wavforms, pca, ...)
        You can control `estimate_sparsity()` : all extra arguments are propagated to it (included job_kwargs)
    sparsity : ChannelSparsity or None, default: None
        The sparsity used to compute exensions. If this is given, `sparse` is ignored.
    set_sparsity_by_dict_key : bool, default: False
        If True and passing recording and sorting dicts, will set the sparsity based on the dict keys,
        and other `sparsity_kwargs` are overwritten. If False, use other sparsity settings.
    return_in_uV : bool, default: True
        If True, all extensions that play with traces will use this global return_in_uV : "waveforms", "noise_levels", "templates".
        This prevent return_in_uV being differents from different extensions and having wrong snr for instance.
    overwrite: bool, default: False
        If True, overwrite the folder if it already exists.
    backend_options : dict | None, default: None
        Keyword arguments for the backend specified by format. It can contain the:

            * storage_options: dict | None (fsspec storage options)
            * saving_options: dict | None (additional saving options for creating and saving datasets, e.g. compression/filters for zarr)
    sparsity_kwargs : dict | None, default None
        Dict of kwargs that is passed to `estimate_sparsity`.

    Returns
    -------
    sorting_analyzer : SortingAnalyzer
        The SortingAnalyzer object

    Examples
    --------
    >>> import spikeinterface as si

    >>> # Create dense analyzer and save to disk with binary_folder format.
    >>> sorting_analyzer = si.create_sorting_analyzer(sorting, recording, format="binary_folder", folder="/path/to_my/result")

    >>> # Can be reload
    >>> sorting_analyzer = si.load_sorting_analyzer(folder="/path/to_my/result")

    >>> # Can run extension
    >>> sorting_analyzer = si.compute("unit_locations", ...)

    >>> # Can be copy to another format (extensions are propagated)
    >>> sorting_analyzer2 = sorting_analyzer.save_as(format="memory")
    >>> sorting_analyzer3 = sorting_analyzer.save_as(format="zarr", folder="/path/to_my/result.zarr")

    >>> # Can make a copy with a subset of units (extensions are propagated for the unit subset)
    >>> sorting_analyzer4 = sorting_analyzer.select_units(unit_ids=sorting.units_ids[:5], format="memory")
    >>> sorting_analyzer5 = sorting_analyzer.select_units(unit_ids=sorting.units_ids[:5], format="binary_folder", folder="/result_5units")

    Notes
    -----

    By default creating a SortingAnalyzer can be slow because the sparsity is estimated by default.
    In some situation, sparsity is not needed, so to make it fast creation, you need to turn
    sparsity off (or give external sparsity) like this.
    """
    assert format in ["memory", "binary_folder", "zarr"], "Format must be 'memory', 'binary_folder' or 'zarr'."

    # Remove folder if overwrite is True
    if format != "memory":
        assert folder is not None, "For format='binary_folder'|'zarr', folder name must be provided"
        if not is_path_remote(folder):
            folder = clean_zarr_folder_name(folder) if format == "zarr" else Path(folder)
            if folder.exists():
                if overwrite:
                    shutil.rmtree(folder)
                else:
                    raise ValueError(f"Folder {folder} already exists! Use overwrite=True to overwrite it.")

    # We used to allow users to pass sparsity kwargs directly to create_sorting_analyzer.
    # This is for backwards compatibility
    if len(extra_kwargs) >= 1:
        sparsity_kwargs, job_kwargs = split_job_kwargs(extra_kwargs)
        warnings.warn(
            "Passing sparsity and job arguments via keyword arguments will be deprecated in 0.106.0. "
            "Please pass them as a `sparsity_kwargs` or `job_kwargs` dictionary instead.",
            category=FutureWarning,
            stacklevel=2,
        )
    else:
        job_kwargs = fix_job_kwargs(job_kwargs)
        if sparsity_kwargs is None:
            sparsity_kwargs = {}

    # Aggregate split recordings and sortings if they are provided as dicts
    if isinstance(sorting, dict) and isinstance(recording, dict):
        if sorting.keys() != recording.keys():
            raise ValueError(
                f"Keys of `sorting`, {sorting.keys()}, and `recording`, {recording.keys()}, dicts do not match."
            )

        aggregated_recording = aggregate_channels(recording)
        aggregated_sorting = aggregate_units(sorting)

        if sparsity is None:
            if set_sparsity_by_dict_key:
                # In this case we estimate and construct sparsity by property
                sparsity_kwargs = {"method": "by_property", "by_property": "aggregation_key"}
            elif sparsity_kwargs.get("method") != "by_property":
                # In this case, we estimate the sparsity on different splitted groups and then we
                # aggregate the sparsity_masks and main_channel_indices
                from .template_tools import estimate_main_channel_from_recording

                num_total_units = aggregated_sorting.get_num_units()
                num_total_channels = aggregated_recording.get_num_channels()
                sparsity_mask = np.zeros((num_total_units, num_total_channels), dtype=bool)
                main_channel_indices = np.full(num_total_units, -1, dtype=int)
                unit_offset = 0
                channel_offset = 0
                for key, one_sorting in sorting.items():
                    one_recording = recording[key]
                    num_units = one_sorting.get_num_units()
                    num_channels = one_recording.get_num_channels()
                    unit_slice = slice(unit_offset, unit_offset + num_units)
                    channel_slice = slice(channel_offset, channel_offset + num_channels)

                    one_main_channel_indices = estimate_main_channel_from_recording(
                        one_recording,
                        one_sorting,
                        peak_sign=peak_sign,
                        peak_mode=peak_mode,
                        num_spikes_for_main_channel=num_spikes_for_main_channel,
                        seed=seed,
                        **job_kwargs,
                    )
                    main_channel_indices[unit_slice] = one_main_channel_indices + channel_offset
                    one_sparsity = estimate_sparsity(
                        one_sorting,
                        one_recording,
                        main_channel_indices=one_main_channel_indices,
                        peak_sign=peak_sign,
                        amplitude_mode=peak_mode,
                        **sparsity_kwargs,
                    )
                    sparsity_mask[unit_slice, channel_slice] = one_sparsity.mask

                    unit_offset += num_units
                    channel_offset += num_channels

                sparsity = ChannelSparsity(
                    unit_ids=aggregated_sorting.unit_ids,
                    channel_ids=aggregated_recording.channel_ids,
                    mask=sparsity_mask,
                )
                sparsity_kwargs = {}

        return create_sorting_analyzer(
            sorting=aggregated_sorting,
            recording=aggregated_recording,
            format=format,
            folder=folder,
            lazy=lazy,
            sparse=sparse,
            sparsity=sparsity,
            main_channel_indices=main_channel_indices,
            return_in_uV=return_in_uV,
            overwrite=overwrite,
            backend_options=backend_options,
            sparsity_kwargs=sparsity_kwargs,
            **job_kwargs,
        )

    # Handle main_channel_indices
    if main_channel_indices is None:  # retrieve or compute it
        if "main_channel_id" in sorting.get_property_keys():
            main_channel_indices = recording.ids_to_indices(sorting.get_property("main_channel_id"))
        else:
            # this is weird but due to the cyclic import
            from .template_tools import estimate_main_channel_from_recording

            main_channel_indices = estimate_main_channel_from_recording(
                recording,
                sorting,
                peak_sign=peak_sign,
                peak_mode=peak_mode,
                num_spikes_for_main_channel=num_spikes_for_main_channel,
                seed=seed,
                **job_kwargs,
            )
    else:  # main_channel_indices provided as argument
        assert len(main_channel_indices) == sorting.get_num_units(), (
            "len(main_channel_indices) must equal the number of units in the `sorting`"
        )
        if sparsity is None and sparse:  # sparsity needs to be calculated
            sparsity_method = sparsity_kwargs.get("method", "radius")  # default method is radius
            assert sparsity_method == "radius", (
                'If you pass `main_channel_indices`, you need to use sparsity method "radius"'
            )

    # Handle sparsity
    if sparsity is not None:
        # some checks
        assert isinstance(sparsity, ChannelSparsity), "'sparsity' must be a ChannelSparsity object"
        assert np.array_equal(sorting.unit_ids, sparsity.unit_ids), (
            "create_sorting_analyzer(): if external sparsity is given unit_ids must correspond"
        )
        assert np.array_equal(recording.channel_ids, sparsity.channel_ids), (
            "create_sorting_analyzer(): if external sparsity is given unit_ids must correspond"
        )
        assert all(sparsity.mask[u, c] for u, c in enumerate(main_channel_indices)), (
            "sparsity is not consistent with main_channel_indices"
        )
    elif sparse:
        sparsity = estimate_sparsity(
            sorting,
            recording,
            main_channel_indices=main_channel_indices,
            peak_sign=peak_sign,
            amplitude_mode=peak_mode,
            **sparsity_kwargs,
        )
    else:
        sparsity = None

    # Handle return_in_uV parameter for recordings without scaling
    if return_in_uV and not recording.has_scaleable_traces() and recording.get_dtype().kind == "i":
        warnings.warn("create_sorting_analyzer: recording does not have scaling to uV, forcing return_in_uV=False")
        return_in_uV = False

    sorting_analyzer = SortingAnalyzer.create(
        sorting,
        recording,
        format=format,
        folder=folder,
        lazy=lazy,
        main_channel_indices=main_channel_indices,
        peak_sign=peak_sign,
        peak_mode=peak_mode,
        sparsity=sparsity,
        return_in_uV=return_in_uV,
        backend_options=backend_options,
    )

    return sorting_analyzer


def load_sorting_analyzer(
    folder, load_extensions=True, format="auto", backend_options=None, lazy=False, read_only=False
) -> "SortingAnalyzer":
    """
    Load a SortingAnalyzer object from disk.

    Parameters
    ----------
    folder : str or Path
        The folder / zarr folder where the analyzer is stored. If the folder is a remote path stored in the cloud,
        the backend_options can be used to specify credentials. If the remote path is not accessible,
        and backend_options is not provided, the function will try to load the object in anonymous mode (anon=True),
        which enables to load data from open buckets.
    load_extensions : bool, default: True
        Load all extensions or not.
    format : "auto" | "binary_folder" | "zarr"
        The format of the folder.
    backend_options : dict | None, default: None
        The backend options for the backend.
        The dictionary can contain the following keys:

            * storage_options: dict | None (fsspec storage options)
            * saving_options: dict | None (additional saving options for creating and saving datasets)
    lazy : bool, default: False
        If True, the extensions are not loaded at load time, but only when they are accessed for the first time.
    read_only : bool, default: False
        If True, the SortingAnalyzer is loaded in read-only mode. This means that the extensions cannot be modified or deleted.

    Returns
    -------
    sorting_analyzer : SortingAnalyzer
        The loaded SortingAnalyzer

    """
    return SortingAnalyzer.load(
        folder,
        load_extensions=load_extensions,
        format=format,
        backend_options=backend_options,
        lazy=lazy,
        read_only=read_only,
    )


class SortingAnalyzer:
    """
    Class to make a pair of Recording-Sorting which will be used used for all post postprocessing,
    visualization and quality metric computation.

    This internally maintains a list of computed Extension (waveform, pca, unit position, spike position, ...).

    This can live in memory and/or can be be persistent to disk in 2 internal formats (folder/json/npz or zarr).
    A SortingAnalyzer can be transfer to another format using `save_as()`

    This handle unit sparsity that can be propagated to Extension.

    This handle spike sampling that can be propagated to ResultExtention : works on only a subset of spikes.

    This internally saves a copy of the Sorting and extracts main recording attributes (without traces) so
    the SortingAnalyzer object can be reloaded even if references to the original sorting and/or to the original recording
    are lost.

    SortingAnalyzer() should never be used directly for creating: use instead create_sorting_analyzer(sorting, resording, ...)
    or eventually SortingAnalyzer.create(...)
    """

    def __init__(
        self,
        sorting: BaseSorting,
        recording: BaseRecording | None = None,
        format: Literal["memory", "binary_folder", "zarr"] = "memory",
        rec_attributes: dict | None = None,
        sparsity: ChannelSparsity | None = None,
        return_in_uV: bool = True,
        peak_sign: PeakSignType = "both",
        peak_mode: PeakModeType = "extremum",
        backend_options: dict | None = None,
        lazy: bool = False,
        read_only: bool = False,
    ):
        # very fast init because checks are done in load and create
        self.sorting = sorting
        # self.recording will be a property
        self._recording = recording
        self.rec_attributes = rec_attributes
        self.format = format
        self.sparsity = sparsity
        self.return_in_uV = return_in_uV
        self.peak_sign = peak_sign
        self.peak_mode = peak_mode
        self._main_channel_indices = None
        self.folder: str | Path | None = None

        # this is used to store temporary recording
        self._temporary_recording = None

        # backend-specific kwargs for different formats, which can be used to
        # set some parameters for saving (e.g., compression)
        #
        # - storage_options: dict | None (fsspec storage options)
        # - saving_options: dict | None
        # (additional saving options for creating and saving datasets, e.g. compression/filters for zarr)
        self._backend_options = {} if backend_options is None else backend_options

        # the lazy flag is used to load the extensions in a lazy way (only when needed)
        self._lazy = lazy
        # the read_only flag is used to load the extensions in a read-only way (cannot be modified)
        self._read_only = read_only

        if self.format == "memory":
            if self._lazy:
                warnings.warn(
                    "Lazy mode is not supported for format='memory'. The extensions will be loaded in memory.",
                )
                self._lazy = False
            if self._read_only:
                warnings.warn(
                    "Read-only mode is not supported for format='memory'. Extensions can be modified in memory, but changes will not be saved to disk.",
                )
                self._read_only = False

        # extensions are not loaded at init
        self.extensions = dict()

    def __del__(self):
        # Best-effort cleanup: close any memmap handles held by loaded extensions so that the
        # on-disk files are not locked when the object is garbage-collected.  This is a safety net
        # for code that does not call close() explicitly; it is not guaranteed to fire promptly
        # because the back-reference from each AnalyzerExtension to its SortingAnalyzer creates a
        # reference cycle that requires the cyclic GC (not reference counting) to collect.
        try:
            for ext in self.__dict__.get("extensions", {}).values():
                ext._close_memmaps()
        except Exception:
            pass

    def __repr__(self) -> str:
        clsname = self.__class__.__name__
        nseg = self.get_num_segments()
        nchan = self.get_num_channels()
        nunits = self.get_num_units()
        txt = f"{clsname}: {nchan} channels - {nunits} units - {nseg} segments - {self.format}"
        if self.format != "memory":
            if is_path_remote(self.folder):
                if self._lazy:
                    txt += " (remote + lazy)"
                else:
                    txt += " (remote)"
            elif self._lazy:
                txt += " (lazy)"
        if self.is_sparse():
            txt += " - sparse"
        if self.has_recording():
            txt += " - has recording"
        if self.has_temporary_recording():
            txt += " - has temporary recording"

        ext_txt = f"Loaded {len(self.extensions)} extensions"
        if len(self.extensions) > 0:
            ext_txt += f": {', '.join(self.extensions.keys())}"
        txt += "\n" + ext_txt
        return txt

    ## create and load zone

    @classmethod
    def create(
        cls,
        sorting: BaseSorting,
        recording: BaseRecording,
        main_channel_indices: np.ndarray,
        format: Literal["memory", "binary_folder", "zarr"] = "memory",
        folder: str | Path | None = None,
        lazy: bool = False,
        sparsity: ChannelSparsity | None = None,
        return_in_uV: bool = True,
        peak_sign: PeakSignType = "both",
        peak_mode: PeakModeType = "extremum",
        backend_options: dict[str, Any] | None = None,
    ):
        assert recording is not None, "To create a SortingAnalyzer you need to specify the recording"
        assert main_channel_indices is not None, (
            "To create a SortingAnalyzer you need to specify the main_channel_indices"
        )

        # some checks
        if sorting.sampling_frequency != recording.sampling_frequency:
            if math.isclose(sorting.sampling_frequency, recording.sampling_frequency, abs_tol=1e-2, rel_tol=1e-5):
                warnings.warn(
                    "Sorting and Recording have a small difference in sampling frequency. "
                    "This could be due to rounding of floats. Using the sampling frequency from the Recording."
                )
                # we make a copy here to change the sampling frequency
                sorting = NumpySorting.from_sorting(sorting, with_metadata=True, copy_spike_vector=True)
                sorting._sampling_frequency = recording.sampling_frequency
            else:
                raise ValueError(
                    f"Sorting and Recording sampling frequencies are too different: "
                    f"recording: {recording.sampling_frequency} - sorting: {sorting.sampling_frequency}. "
                    "Ensure that you are associating the correct Recording and Sorting when creating a SortingAnalyzer."
                )

        if has_exceeding_spikes(sorting=sorting, recording=recording):
            warnings.warn(
                "Your sorting has spikes with samples times greater than your recording length. These spikes have been removed."
            )
            # import here to avoid circular import
            from spikeinterface.curation.remove_excess_spikes import RemoveExcessSpikesSorting

            sorting = RemoveExcessSpikesSorting(sorting=sorting, recording=recording)

        # Create the sorting analyzer based on the specified format
        if format == "memory":
            sorting_analyzer = cls.create_memory(
                sorting,
                recording,
                sparsity,
                return_in_uV,
                peak_sign,
                peak_mode,
                rec_attributes=None,
            )
        elif format == "binary_folder":
            assert folder is not None, "For format='binary_folder' folder must be provided"
            sorting_analyzer = cls.create_binary_folder(
                folder,
                sorting,
                recording,
                sparsity,
                return_in_uV,
                peak_sign,
                peak_mode,
                rec_attributes=None,
                backend_options=backend_options,
                lazy=lazy,
            )
        elif format == "zarr":
            assert folder is not None, "For format='zarr' folder must be provided"
            sorting_analyzer = cls.create_zarr(
                folder,
                sorting,
                recording,
                sparsity,
                return_in_uV,
                peak_sign,
                peak_mode,
                rec_attributes=None,
                backend_options=backend_options,
                lazy=lazy,
            )
        else:
            raise ValueError(f"SortingAnalyzer.create: wrong format {format}")

        # Store main_channel_ids in analyzer
        main_channel_ids = sorting_analyzer.channel_ids[main_channel_indices]
        sorting_analyzer.set_sorting_property("main_channel_id", main_channel_ids, save=True)

        return sorting_analyzer

    @classmethod
    def load(
        cls,
        folder: str | Path,
        recording: BaseRecording | None = None,
        load_extensions: bool = True,
        format: Literal["auto", "binary_folder", "zarr"] = "auto",
        backend_options: dict | None = None,
        lazy: bool = False,
        read_only: bool = False,
    ):
        """
        Load folder or zarr.
        The recording can be given if the recording location has changed.
        Otherwise the recording is loaded when possible.
        """
        if format == "auto":
            # make better assumption and check for auto guess format
            is_zarr = Path(folder).suffix == ".zarr" or is_path_remote(folder)
            format = "zarr" if is_zarr else "binary_folder"

        if format == "binary_folder":
            sorting_analyzer = SortingAnalyzer.load_from_binary_folder(
                folder, recording=recording, backend_options=backend_options, lazy=lazy, read_only=read_only
            )
        elif format == "zarr":
            sorting_analyzer = SortingAnalyzer.load_from_zarr(
                folder, recording=recording, backend_options=backend_options, lazy=lazy, read_only=read_only
            )
        else:
            raise ValueError(f"SortingAnalyzer.load: wrong format {format}")

        if load_extensions and not lazy and not is_path_remote(folder):
            sorting_analyzer.load_all_saved_extension()

        return sorting_analyzer

    @classmethod
    def create_memory(
        cls,
        sorting: BaseSorting,
        recording: BaseRecording,
        sparsity: ChannelSparsity | None,
        return_in_uV: bool,
        peak_sign: PeakSignType,
        peak_mode: PeakModeType,
        rec_attributes: dict | None,
        copy_sorting: bool = True,
    ):
        # used by create and save_as

        if rec_attributes is None:
            assert recording is not None
            rec_attributes = get_rec_attributes(recording)
            rec_attributes["probegroup"] = recording.get_probegroup()
        else:
            # a copy is done to avoid shared dict between instances (which can block garbage collector)
            rec_attributes = rec_attributes.copy()

        if copy_sorting:
            # a copy of sorting is materialized in memory for fast access
            analyzer_sorting = NumpySorting.from_sorting(sorting, with_metadata=True, copy_spike_vector=True)
        else:
            # keep the given (possibly lazy) sorting as-is: its spike times are read on demand rather
            # than materialized up front. Useful for large streamed sortings where a view may need only
            # a few units' trains (e.g. curation from stored templates + metrics).
            analyzer_sorting = sorting

        sorting_analyzer = SortingAnalyzer(
            sorting=analyzer_sorting,
            recording=recording,
            rec_attributes=rec_attributes,
            format="memory",
            sparsity=sparsity,
            return_in_uV=return_in_uV,
            peak_sign=peak_sign,
            peak_mode=peak_mode,
        )
        return sorting_analyzer

    @classmethod
    def create_binary_folder(
        cls,
        folder: str | Path,
        sorting: BaseSorting,
        recording: BaseRecording,
        sparsity: ChannelSparsity | None,
        return_in_uV: bool,
        peak_sign: PeakSignType,
        peak_mode: PeakModeType,
        rec_attributes: dict | None,
        backend_options: dict | None,
        lazy: bool = False,
    ) -> "SortingAnalyzer":
        # used by create and save_as
        folder = Path(folder)
        if is_path_remote(folder):
            raise ValueError(f"Folder {folder} is a remote path. Use format='zarr' for remote paths.")
        if folder.exists():
            raise ValueError(f"Folder {folder} already exists")

        # Create main analyzer folder (and recording info folder)
        folder.mkdir(parents=True)
        recording_info_folder = folder / "recording_info"  # to save rec_attributes and probe group
        recording_info_folder.mkdir()

        # Set names for output files
        info_file = folder / "spikeinterface_info.json"
        settings_file = folder / "settings.json"
        sorting_folder = folder / "sorting"
        sparsity_file = folder / "sparsity_mask.npy"
        recording_provenance_file = folder / "recording"  # .json (default) or .pickle (if not json-serializable)
        rec_attributes_file = recording_info_folder / "recording_attributes.json"
        probegroup_file = recording_info_folder / "probegroup.json"

        # Save general info
        info = {"version": spikeinterface.__version__, "dev_mode": spikeinterface.DEV_MODE, "object": "SortingAnalyzer"}
        with open(info_file, mode="w") as f:
            json.dump(check_json(info), f, indent=4)

        # Save settings
        settings = {"return_in_uV": return_in_uV, "peak_sign": peak_sign, "peak_mode": peak_mode}
        with open(settings_file, mode="w") as f:
            json.dump(check_json(settings), f, indent=4)

        # Save the sorting output
        mmap_mode = "r" if lazy else None
        sorting_cached = sorting.save(folder=sorting_folder, relative_to=folder, mmap_mode=mmap_mode)

        # Save sparsity
        if sparsity is not None:
            np.save(sparsity_file, sparsity.mask)

        # Dump recording provenance
        if recording is not None:
            # save recording and sorting provenance
            if recording.check_serializability("json"):
                recording.dump(recording_provenance_file.with_suffix(".json"), relative_to=folder)
            elif recording.check_serializability("pickle"):
                recording.dump(recording_provenance_file.with_suffix(".pickle"), relative_to=folder)
            else:
                warnings.warn("The Recording is not serializable! The recording link will be lost for future load")
        else:
            assert rec_attributes is not None, "recording or rec_attributes must be provided"
            warnings.warn("Recording not provided, instantiating SortingAnalyzer in recordingless mode.")

        # Save recording attributes
        has_rec_attributes = rec_attributes is not None
        if has_rec_attributes:
            rec_attributes_to_save = rec_attributes.copy()
            rec_attributes_to_save.pop("probegroup")
        else:
            rec_attributes_to_save = get_rec_attributes(recording)
        rec_attributes_file.write_text(json.dumps(check_json(rec_attributes_to_save), indent=4), encoding="utf8")

        # Save probegroup
        probegroup = rec_attributes["probegroup"] if has_rec_attributes else recording.get_probegroup()
        if probegroup is not None:
            probeinterface.write_probeinterface(probegroup_file, probegroup)

        # Create SortingAnalyzer
        sorting_analyzer = SortingAnalyzer(
            sorting=sorting_cached,
            recording=recording,
            rec_attributes={**rec_attributes_to_save, "probegroup": probegroup},
            format="binary_folder",
            sparsity=sparsity,
            return_in_uV=return_in_uV,
            peak_sign=peak_sign,
            peak_mode=peak_mode,
            backend_options=backend_options,
            lazy=lazy,
        )
        sorting_analyzer.folder = folder

        return sorting_analyzer

    @classmethod
    def _handle_backward_compatibility_settings_pre_init(cls, settings: dict[str, Any]):
        """
        backward compatibility before the __init__ to handle the settings:
          * return_scaled > return_in_uV
          * peak_sign
          * peak_mode

        Note :
         * see also _handle_backward_compatibility_settings_post_init
         * there is also something at extension level to handle changes in parameters with different mechanisms
        """

        new_settings = settings.copy()
        if "return_in_uV" not in new_settings:
            # use return_scaled if available, else set to True (for older versions without settings)
            new_settings["return_in_uV"] = new_settings.pop("return_scaled", True)
        else:
            new_settings.pop("return_scaled", None)

        if "peak_sign" not in new_settings:
            # before 0.105.0 peak_sign was not in settings.
            # TODO make something more fancy that explore the previous params of extension
            # We decided to not do something fancy, as the `peak_sign`s in different
            # extensions may not match the `peak_sign` that was used to create the analyzer.
            # So instead we make it simple and use the current defaults
            new_settings["peak_sign"] = "both"
            new_settings["peak_mode"] = "extremum"

        return new_settings

    @property
    def main_channel_indices(self):
        if self._main_channel_indices is None:
            sorting_main_channel_ids = self.get_sorting_property("main_channel_id")
            if sorting_main_channel_ids is not None and (self.has_recording() or self.rec_attributes):
                if self.has_recording():
                    main_channel_indices = self.recording.ids_to_indices(sorting_main_channel_ids)
                elif self.rec_attributes.get("channel_ids") is not None:
                    channel_ids = np.array(self.rec_attributes.get("channel_ids"))
                    main_channel_indices = np.array(
                        [list(channel_ids).index(id) for id in sorting_main_channel_ids], dtype=int
                    )
                else:
                    main_channel_indices = None
                self._main_channel_indices = main_channel_indices
            else:
                self._main_channel_indices = self._compute_main_channel_backwards_compatibility()
                main_channel_ids = self.channel_ids[self._main_channel_indices]
                self.set_sorting_property("main_channel_id", main_channel_ids, save=False)

        return self._main_channel_indices

    def _compute_main_channel_backwards_compatibility(self):
        """
        Computes the `main_channel_indices` for an old analyzer, with `peak_sign` = "both"
         and `peak_mode` = "extremum". Logic is:

        1) If you have the `templates` extension: use this to find the main_channel_indices.
        This will naturally be restricted to the sparsity of the analyzer, since the templates
        are only non-zero on the sparsity mask.

        2) If you do not have the `templates` extension but do have `waveforms`: compute
        `templates` in memory, then go to 1)

        3) If you do not have `templates` or `waveforms`, but do have `sparsity = True`, we
        will take the "average" channel as the `main_channel_index`

        4) Failing that, if you have an attached `recording`, compute the `main_channel_indices`
        using the accumulator.

        5) If you have a dense analyzer with no `templates`, `waveforms` or `recording`, your
        analyzer is not compatible with newer versions of SpikeInterface. Raise an error
        and ask the user to attach a recording.
        """

        warnings.warn(
            "This sorting analyzer is from an an older version of spikeinterface (<0.105.0). "
            "For future compatibility we will compute the `main_channel_indices`. "
            "To keep this information on disk, please save your analyzer using `analyzer.save_as()`."
        )

        main_channel_indices = None

        templates_array = None
        peak_sign = "both"
        peak_mode = "extremum"

        # Case 1
        if self.has_extension("templates"):
            templates = self.get_extension("templates")
            for k in ("average", "median"):
                if k in templates.data:
                    templates_array = templates.data[k]
                    break
        else:
            # Case 2 - from waveforms
            if self.has_extension("waveforms") and self.has_extension("random_spikes"):
                from spikeinterface.core.analyzer_extension_core import ComputeTemplates

                templates = ComputeTemplates(self)
                templates_array = templates.data["average"]

        if templates_array is not None:
            from .template_tools import _get_main_channel_from_template_array

            main_channel_indices = _get_main_channel_from_template_array(
                templates_array, peak_mode=peak_mode, peak_sign=peak_sign, nbefore=templates.nbefore
            )
            return main_channel_indices

        # Case 3
        if self.is_sparse():
            channel_locations = self.get_channel_locations()
            sparsity = self.sparsity
            main_channel_indices = []
            for channel_indices in sparsity.unit_id_to_channel_indices.values():
                unit_channel_locations = channel_locations[channel_indices]
                average_unit_channel_location = np.average(unit_channel_locations, axis=0)
                distance_from_average_channel = np.linalg.norm(
                    channel_locations - average_unit_channel_location, axis=1
                )
                closest_channel_index = np.argmin(distance_from_average_channel)
                main_channel_indices.append(closest_channel_index)

            return main_channel_indices

        # Case 4
        if self.has_recording() or self.has_temporary_recording():
            from .template_tools import estimate_main_channel_from_recording

            main_channel_indices = estimate_main_channel_from_recording(
                self.recording,
                self.sorting,
                peak_sign=peak_sign,
                peak_mode=peak_mode,
                num_spikes_for_main_channel=100,
            )

            return main_channel_indices

        raise ValueError(
            "This analyzer is dense, and has no attached recording, waveforms or templates. Hence we cannot estimate the `main_channel_indices`, making the analyzer incompatible with newer versions of spikeinterface. Please attach a recording to continue, or re-create your analyzer from scratch."
        )

    @classmethod
    def load_from_binary_folder(
        cls,
        folder: str | Path,
        recording: BaseRecording | None = None,
        backend_options: dict | None = None,
        lazy: bool = False,
        read_only: bool = False,
    ) -> "SortingAnalyzer":
        from .loading import load

        folder = Path(folder)
        assert folder.is_dir(), f"Folder {folder} does not exist"
        assert not is_path_remote(folder), f"Folder {folder} is a remote path. Use load_from_zarr for remote paths."

        # Expected file names (as saved in create_binary_folder)
        settings_file = folder / "settings.json"
        sorting_folder = folder / "sorting"
        sparsity_file = folder / "sparsity_mask.npy"
        recording_provenance_file = folder / "recording"  # .json (default) or .pickle (if not json-serializable)
        rec_attributes_file = folder / "recording_info" / "recording_attributes.json"
        probegroup_file = folder / "recording_info" / "probegroup.json"

        # Check all required files are present
        if not (settings_file.is_file() and sorting_folder.is_dir() and rec_attributes_file.is_file()):
            raise ValueError(
                f"Folder {folder} is not a valid SortingAnalyzer binary folder."
                " Please ensure that you are loading a valid SortingAnalyzer folder."
            )

        # Load settings file
        with open(settings_file, "r") as f:
            settings = json.load(f)
        settings = cls._handle_backward_compatibility_settings_pre_init(settings)

        # Load sorting (in memory or lazy)
        if lazy:
            numpy_folder_kwargs = dict(mmap_mode="r")
            copy_spike_vector = False
        else:
            numpy_folder_kwargs = dict()
            copy_spike_vector = True

        sorting = NumpySorting.from_sorting(
            NumpyFolderSorting(folder / "sorting", **numpy_folder_kwargs),
            with_metadata=True,
            copy_spike_vector=copy_spike_vector,
        )

        # Load recording (if available)
        if recording is None:
            for file_ext in (".json", ".pickle"):
                filename = recording_provenance_file.with_suffix(file_ext)
                if filename.is_file():
                    try:
                        recording = load(filename, base_folder=folder)
                        break
                    except Exception:
                        pass

        # Load recording attributes
        with open(rec_attributes_file, "r") as f:
            rec_attributes = json.load(f)

        # Load probe group
        rec_attributes["probegroup"] = (
            probeinterface.read_probeinterface(probegroup_file) if probegroup_file.is_file() else None
        )

        # Load sparsity
        if sparsity_file.is_file():
            sparsity_mask = np.load(sparsity_file)
            sparsity = ChannelSparsity(sparsity_mask, sorting.unit_ids, rec_attributes["channel_ids"])
        else:
            sparsity = None

        sorting_analyzer = SortingAnalyzer(
            sorting=sorting,
            recording=recording,
            rec_attributes=rec_attributes,
            format="binary_folder",
            sparsity=sparsity,
            return_in_uV=settings["return_in_uV"],
            peak_sign=settings["peak_sign"],
            peak_mode=settings["peak_mode"],
            backend_options=backend_options,
            lazy=lazy,
            read_only=read_only,
        )
        sorting_analyzer.folder = folder

        return sorting_analyzer

    def _get_zarr_root(self, mode="r+"):
        assert mode in ("r+", "a", "r"), "mode must be 'r+', 'a' or 'r'"

        storage_options = self._backend_options.get("storage_options", {})

        zarr_root = super_zarr_open(self.folder, mode=mode, storage_options=storage_options)
        return zarr_root

    @classmethod
    def create_zarr(
        cls,
        folder: str | Path,
        sorting: BaseSorting,
        recording: BaseRecording,
        sparsity: ChannelSparsity | None,
        return_in_uV: bool,
        peak_sign: PeakSignType,
        peak_mode: PeakModeType,
        rec_attributes: dict | None,
        backend_options: dict | None,
        lazy: bool = False,
    ) -> "SortingAnalyzer":
        from .zarrextractors import add_sorting_to_zarr_group, ZarrSortingExtractor

        is_remote = is_path_remote(folder)
        if not is_remote:
            folder = clean_zarr_folder_name(folder)
            if folder.exists():
                raise ValueError(f"Folder {folder} already exists")

        # Read backend options
        backend_options = {} if backend_options is None else backend_options
        storage_options = backend_options.get("storage_options", {})
        saving_options = backend_options.get("saving_options", {})

        if not is_remote:
            storage_options_kwargs = {}
        else:
            storage_options_kwargs = {"storage_options": storage_options}

        # Create zarr root group (and subgroups)
        zarr_root = zarr.open(folder, mode="w", **storage_options_kwargs)
        sorting_group = zarr_root.create_group("sorting")  # for sorting output
        recording_info_group = zarr_root.create_group("recording_info")  # rec_attributes and probe group
        zarr_root.create_group("extensions")  # used later

        # Save general info
        info = {"version": spikeinterface.__version__, "dev_mode": spikeinterface.DEV_MODE, "object": "SortingAnalyzer"}
        zarr_root.attrs["spikeinterface_info"] = check_json(info)

        # Save settings
        settings = {"return_in_uV": return_in_uV, "peak_sign": peak_sign, "peak_mode": peak_mode}
        zarr_root.attrs["settings"] = check_json(settings)

        relative_to = None if is_remote else folder
        # Save the sorting output
        add_sorting_to_zarr_group(sorting, sorting_group, relative_to=folder, **saving_options)
        sorting_cached = ZarrSortingExtractor(folder / "sorting", lazy_spike_vector=lazy)

        # Save sparsity
        if sparsity is not None:
            zarr_root.create_array("sparsity_mask", data=sparsity.mask, **saving_options)

        # Dump recording provenance
        if recording is not None:
            rec_dict = recording.to_dict(relative_to=relative_to, recursive=True)
            if recording.check_serializability("json"):
                compressors = saving_options.get("compressors", get_default_zarr_compressor())
                write_json_array(zarr_root, "recording", check_json(rec_dict), compressors=compressors)
            else:
                warnings.warn(
                    "The recording is not JSON-serializable, so it is not saved in the zarr SortingAnalyzer, which "
                    "will load without a recording. Use `set_temporary_recording()` after loading to attach it "
                    "again, or save the SortingAnalyzer in 'binary_folder' format, which keeps it."
                )
        else:
            assert rec_attributes is not None, "recording or rec_attributes must be provided"
            warnings.warn("Recording not provided, instantiating SortingAnalyzer in recordingless mode.")

        # Save recording attributes
        has_rec_attributes = rec_attributes is not None
        if has_rec_attributes:
            rec_attributes_to_save = rec_attributes.copy()
            rec_attributes_to_save.pop("probegroup")
        else:
            rec_attributes_to_save = get_rec_attributes(recording)
        recording_info_group.attrs["recording_attributes"] = check_json(rec_attributes_to_save)

        # Save probegroup
        probegroup = rec_attributes["probegroup"] if has_rec_attributes else recording.get_probegroup()
        if probegroup is not None:
            recording_info_group.attrs["probegroup"] = check_json(probegroup.to_dict())

        # Consolidate metadata (for faster reads)
        zarr.consolidate_metadata(zarr_root.store)

        # Create SortingAnalyzer
        sorting_analyzer = SortingAnalyzer(
            sorting=sorting_cached,
            recording=recording,
            rec_attributes={**rec_attributes_to_save, "probegroup": probegroup},
            format="zarr",
            sparsity=sparsity,
            return_in_uV=return_in_uV,
            peak_sign=peak_sign,
            peak_mode=peak_mode,
            backend_options=backend_options,
            lazy=lazy,
        )
        sorting_analyzer.folder = folder

        return sorting_analyzer

    @classmethod
    def load_from_zarr(
        cls,
        folder: str | Path,
        recording: BaseRecording | None = None,
        backend_options: dict | None = None,
        lazy: bool = False,
        read_only: bool = False,
    ) -> "SortingAnalyzer":

        from .loading import load

        backend_options = {} if backend_options is None else backend_options
        storage_options = backend_options.get("storage_options", {})
        if not is_path_remote(str(folder)):
            storage_options_kwargs = {}
        else:
            storage_options_kwargs = storage_options

        # Open root group
        zarr_root = super_zarr_open(str(folder), mode="r", storage_options=storage_options)

        # Consolidate metadata (if needed)
        # v0.101.0 did not have a consolidate metadata step after computing extensions.
        # Here we try to consolidate the metadata and throw a warning if it fails.
        si_info = zarr_root.attrs["spikeinterface_info"]
        if parse(si_info["version"]) < parse("0.101.1"):
            try:
                zarr_root_a = zarr.open(str(folder), mode="a", **storage_options_kwargs)
                zarr.consolidate_metadata(zarr_root_a.store)
            except Exception:
                warnings.warn(
                    "The zarr store was not consolidated prior to v0.101.1. "
                    "This may lead to unexpected behavior in loading extensions. "
                    "Consider re-generating the SortingAnalyzer object."
                )

        # Check all required inputs exist
        if (
            zarr_root.attrs.get("settings") is None
            or zarr_root.get("sorting") is None
            or zarr_root.get("recording_info") is None
            or zarr_root["recording_info"].attrs.get("recording_attributes") is None
        ):
            raise ValueError(
                f"Folder {folder} is not a valid SortingAnalyzer Zarr folder."
                " Please ensure that you are loading a valid SortingAnalyzer folder."
            )

        # Load settings
        settings = zarr_root.attrs["settings"]
        settings = cls._handle_backward_compatibility_settings_pre_init(settings)

        # Load sorting (in memory or lazy)
        zarr_sorting = ZarrSortingExtractor(
            folder, zarr_group="sorting", storage_options=storage_options, lazy_spike_vector=lazy
        )
        if lazy:
            sorting = zarr_sorting
        else:
            sorting = NumpySorting.from_sorting(zarr_sorting, with_metadata=True, copy_spike_vector=True)

        # Load recording (if available)
        if recording is None:
            try:
                rec_field = zarr_root.get("recording")
                rec_dict = read_encoded_array(rec_field) if rec_field is not None else None
            except Exception:
                # legacy zarr v2 object array, which zarr v3 cannot open natively
                rec_dict = get_zarr_attr_or_legacy_object(zarr_root, "recording")
            if rec_dict is not None:
                try:
                    recording = load(rec_dict, base_folder=folder)
                except Exception:
                    pass

        # Load recording attributes
        rec_attributes = zarr_root["recording_info"].attrs["recording_attributes"]

        # Load probegroup
        probegroup_dict = zarr_root["recording_info"].attrs.get("probegroup")
        rec_attributes["probegroup"] = (
            probeinterface.ProbeGroup.from_dict(probegroup_dict) if probegroup_dict is not None else None
        )

        # Load sparsity
        if "sparsity_mask" in zarr_root:
            sparsity = ChannelSparsity(
                np.array(zarr_root["sparsity_mask"]), sorting.unit_ids, rec_attributes["channel_ids"]
            )
        else:
            sparsity = None

        sorting_analyzer = SortingAnalyzer(
            sorting=sorting,
            recording=recording,
            rec_attributes=rec_attributes,
            format="zarr",
            sparsity=sparsity,
            return_in_uV=settings["return_in_uV"],
            peak_sign=settings["peak_sign"],
            peak_mode=settings["peak_mode"],
            backend_options=backend_options,
            lazy=lazy,
            read_only=read_only,
        )
        sorting_analyzer.folder = folder

        return sorting_analyzer

    def set_temporary_recording(self, recording: BaseRecording, check_dtype: bool = True):
        """
        Sets a temporary recording object. This function can be useful to temporarily set
        a "cached" recording object that is not saved in the SortingAnalyzer object to speed up
        computations. Upon reloading, the SortingAnalyzer object will try to reload the recording
        from the original location in a lazy way.


        Parameters
        ----------
        recording : BaseRecording
            The recording object to set as temporary recording.
        check_dtype : bool, default: True
            If True, check that the dtype of the temporary recording is the same as the original recording.
        """
        # check that recording is compatible
        attributes_match, exception_str = do_recording_attributes_match(
            recording, self.rec_attributes, check_dtype=check_dtype
        )
        if not attributes_match:
            raise ValueError(exception_str)
        if not np.array_equal(recording.get_channel_locations(), self.get_channel_locations()):
            raise ValueError("Recording channel locations do not match.")
        if self._recording is not None:
            warnings.warn("SortingAnalyzer recording is already set. The current recording is temporarily replaced.")
        self._temporary_recording = recording

    def set_sorting_property(
        self,
        key,
        values: list | np.ndarray | tuple,
        ids: list | np.ndarray | tuple | None = None,
        missing_value: Any = None,
        save: bool = True,
    ) -> None:
        """
        Set property vector for unit ids.

        If the SortingAnalyzer backend is in memory, the property will be only set in memory.
        If the SortingAnalyzer backend is `binary_folder` or `zarr`, the property will also
        be saved to to the backend.

        Parameters
        ----------
        key : str
            The property name
        values : np.array
            Array of values for the property
        ids : list/np.array, default: None
            List of subset of ids to set the values.
            if None all the ids are set or changed
        missing_value : Any, default: None
            In case the property is set on a subset of values ("ids" not None),
            This argument specifies how to fill missing values.
            The `missing_value` is required for types int and unsigned int.
        save : bool, default: True
            If True, the property is saved to the backend if possible.
        """
        self.sorting.set_property(key, values, ids=ids, missing_value=missing_value)
        if not self.is_read_only() and save:
            if self.format == "binary_folder":
                np.save(self.folder / "sorting" / "properties" / f"{key}.npy", self.sorting.get_property(key))
            elif self.format == "zarr":
                zarr_root = self._get_zarr_root(mode="r+")
                prop_values = self.sorting.get_property(key)
                if prop_values.dtype.kind == "O":
                    warnings.warn(f"Property {key} not saved because it is a python Object type")
                else:
                    if key in zarr_root["sorting"]["properties"]:
                        zarr_root["sorting"]["properties"][key][:] = prop_values
                    else:
                        zarr_root["sorting"]["properties"].create_array(name=key, data=prop_values, compressors=None)
                    # IMPORTANT: we need to re-consolidate the zarr store!
                    zarr.consolidate_metadata(zarr_root.store)

    def get_sorting_property(self, key: str, ids: Optional[Iterable] = None) -> np.ndarray:
        """
        Get property vector for unit ids.

        Parameters
        ----------
        key : str
            The property name
        ids : list/np.array, default: None
            List of subset of ids to get the values.
            if None all the ids are returned

        Returns
        -------
        values : np.array
            Array of values for the property
        """
        return self.sorting.get_property(key, ids=ids)

    def get_sorting_property_keys(self) -> list[str]:
        """
        Get the list of property keys for the sorting object.

        Returns
        -------
        keys : list[str]
            List of property keys
        """
        return self.sorting.get_property_keys()

    def get_recording_property(self, key: str, ids: Optional[Iterable] = None) -> np.ndarray:
        """
        Get property vector for channel ids.

        Parameters
        ----------
        key : str
            The property name
        ids : list/np.array, default: None
            List of subset of ids to get the values.
            if None all the ids are returned
        """
        if self.has_recording() or self.has_temporary_recording():
            return self.recording.get_property(key, ids=ids)
        else:
            properties = self.rec_attributes.get("properties", {})
            if key not in properties:
                raise ValueError(f"Property {key} not found in recording attributes")
            values = properties[key]
            if ids is not None:
                channel_ids = self.channel_ids
                indices = [np.where(channel_ids == id)[0][0] for id in ids]
                values = values[indices]
            return values

    def get_recording_property_keys(self) -> list[str]:
        """
        Get the list of property keys for the recording object.

        Returns
        -------
        keys : list[str]
            List of property keys
        """
        if self.has_recording() or self.has_temporary_recording():
            return self.recording.get_property_keys()
        else:
            properties = self.rec_attributes.get("properties", {})
            return list(properties.keys())

    def get_main_channels(self, outputs: Literal["index", "id"] = "index", with_dict: bool = False):
        """
        Returns the main_channels of the analyzer.

        Parameters
        ----------
        outputs = "index" | "id", default: "index"
            Return either the channel indices, or the channel ids
        with_dict: bool, default: False
            If False, returns just the channel informatiom. If True, returns a dict
            with keys equal to the unit ids and values their channel information
        """
        main_channel_indices = self.main_channel_indices
        if outputs == "index":
            main_chans = main_channel_indices
        elif outputs == "id":
            main_chans = self.channel_ids[main_channel_indices]
        else:
            raise ValueError("wrong outputs")

        if with_dict:
            return dict(zip(self.unit_ids, main_chans))
        else:
            return main_chans

    def is_aggregated(self):
        """
        Returns True if the SortingAnalyzer is aggregated, False otherwise.
        """
        return (
            "aggregation_key" in self.get_sorting_property_keys()
            and "aggregation_key" in self.get_recording_property_keys()
        )

    def split_by(self):
        """
        Returns a dictionary of SortingAnalyzer objects, split by the aggregation_key.
        The keys of the dictionary are the unique values of the aggregation_key, and the values
        are the SortingAnalyzer objects corresponding to each unique value.
        """
        if not self.is_aggregated():
            raise ValueError("SortingAnalyzer is not aggregated")

        units_aggregation_key = self.get_sorting_property("aggregation_key")
        channel_aggregation_key = self.get_recording_property("aggregation_key")
        unique_keys = np.unique(units_aggregation_key)
        split_analyzers = {}
        for key in unique_keys:
            unit_ids = self.unit_ids[units_aggregation_key == key]
            channel_ids = self.channel_ids[channel_aggregation_key == key]
            analyzer_units = self.select_units(unit_ids)
            analyzer_split = analyzer_units._select_channels(channel_ids)
            split_analyzers[key] = analyzer_split

        return split_analyzers

    def are_units_mergeable(
        self,
        merge_unit_groups: list[str | int],
        merging_mode: str = "soft",
        sparsity_overlap: float = 0.75,
        return_masks: bool = False,
    ):
        """
        Check if soft merges can be performed given sparsity_overlap param.

        Parameters
        ----------
        merge_unit_groups : list/tuple of lists/tuples
            A list of lists for every merge group. Each element needs to have at least two elements
            (two units to merge).
        merging_mode : "soft" | "hard", default: "soft"
            How merges are performed. In the "soft" mode, merges will be approximated, with no smart merging
            of the extension data.
        sparsity_overlap : float, default: 0.75
            The percentage of overlap that units should share in order to accept merges.
        return_masks : bool, default: False
            If True, return the masks used for the merge.

        Returns
        -------
        mergeable : dict[bool]
            Dictionary of of mergeable units. The keys are the merge unit groups (as tuple), and boolean
            values indicate if the merge is possible.
        masks : dict[np.array]
            Dictionary of masks used for the merge. The keys are the merge unit groups, and the values
            are the masks used for the merge.
        """
        mergeable = {}
        masks = {}

        for merge_unit_group in merge_unit_groups:
            merge_unit_indices = self.sorting.ids_to_indices(merge_unit_group)
            union_mask = np.sum(self.sparsity.mask[merge_unit_indices], axis=0) > 0
            intersection_mask = np.prod(self.sparsity.mask[merge_unit_indices], axis=0) > 0
            thr = np.sum(intersection_mask) / np.sum(union_mask)

            if self.sparsity is None or merging_mode == "hard":
                mergeable[tuple(merge_unit_group)] = True
                masks[tuple(merge_unit_group)] = union_mask
            else:
                mergeable[tuple(merge_unit_group)] = thr >= sparsity_overlap
                masks[tuple(merge_unit_group)] = intersection_mask

        if return_masks:
            return mergeable, masks
        else:
            return mergeable

    def _save_or_select_or_merge_or_split(
        self,
        format="binary_folder",
        folder=None,
        unit_ids=None,
        merge_unit_groups=None,
        censor_ms=None,
        merging_mode="soft",
        sparsity_overlap=0.75,
        merge_new_unit_ids=None,
        split_units=None,
        splitting_mode="soft",
        split_new_unit_ids=None,
        backend_options=None,
        verbose=False,
        **job_kwargs,
    ) -> "SortingAnalyzer":
        """
        Internal method used by both `save_as()`, `copy()`, `select_units()`, and `merge_units()`.

        Parameters
        ----------
        format : "memory" | "binary_folder" | "zarr", default: "binary_folder"
            The format to save the SortingAnalyzer object
        folder : str | Path | None, default: None
            The folder where the SortingAnalyzer object will be saved
        unit_ids : list or None, default: None
            The unit ids to keep in the new SortingAnalyzer object. If `merge_unit_groups` is not None,
            `unit_ids` must be given it must contain all unit_ids.
        merge_unit_groups : list/tuple of lists/tuples or None, default: None
            A list of lists for every merge group. Each element needs to have at least two elements
            (two units to merge). If `merge_unit_groups` is not None, `new_unit_ids` must be given.
        censor_ms : None or float, default: None
            When merging units, any spikes violating this refractory period will be discarded.
        merging_mode : "soft" | "hard", default: "soft"
            How merges are performed. In the "soft" mode, merges will be approximated, with no smart merging
            of the extension data. In the "hard" mode, the extensions for merged units will be recomputed.
        sparsity_overlap : float, default 0.75
            The percentage of overlap that units should share in order to accept merges. If this criteria is not
            achieved, soft merging will not be performed.
        merge_new_unit_ids : list or None, default: None
            The new unit ids for merged units. Required if `merge_unit_groups` is not None.
        split_units : dict or None, default: None
            A dictionary with the keys being the unit ids to split and the values being the split indices.
        splitting_mode : "soft" | "hard", default: "soft"
            How splits are performed. In the "soft" mode, splits will be approximated, with no smart splitting.
            If `splitting_mode` is "hard", the extensions for split units will be recomputed.
        split_new_unit_ids : list or None, default: None
            The new unit ids for split units. Required if `split_units` is not None.
        verbose : bool, default: False
            If True, output is verbose.
        backend_options : dict | None, default: None
            Keyword arguments for the backend specified by format. It can contain the:

                * storage_options: dict | None (fsspec storage options)
                * saving_options: dict | None (additional saving options for creating and saving datasets, e.g. compression/filters for zarr)
        job_kwargs : keyword arguments
            Keyword arguments for the job parallelization.

        Returns
        -------
        new_sorting_analyzer : SortingAnalyzer
            The newly created SortingAnalyzer object.
        """
        if self._read_only:
            raise ValueError(
                "Cannot save, select, merge or split units when the SortingAnalyzer is read-only. "
                "Please load the SortingAnalyzer with read_only=False."
            )
        if self._lazy:
            # extensions are only registered in self.extensions on first access when lazy, so a lazily
            # loaded analyzer that hasn't touched every extension yet would otherwise silently lose any
            # untouched extension during copy/select/merge/split below. Force-load the registry (this
            # keeps each extension's data as a memmap/zarr handle, it does not eagerly materialize it).
            self.load_all_saved_extension()
        if self.has_recording():
            recording = self._recording
        elif self.has_temporary_recording():
            recording = self._temporary_recording
        else:
            recording = None

        has_removed = unit_ids is not None
        has_merges = merge_unit_groups is not None
        has_splits = split_units is not None
        assert not has_merges if has_splits else True, "Cannot merge and split at the same time"

        if self.sparsity is not None:
            if not has_removed and not has_merges and not has_splits:
                # no changes in units
                sparsity = self.sparsity
            elif has_removed and not has_merges and not has_splits:
                # remove units
                sparsity_mask = self.sparsity.mask[self.sorting.ids_to_indices(unit_ids), :]
                sparsity = ChannelSparsity(sparsity_mask, unit_ids, self.channel_ids)
            elif has_merges:
                # merge units
                all_unit_ids = unit_ids
                sparsity_mask = np.zeros((len(all_unit_ids), self.sparsity.mask.shape[1]), dtype=bool)
                _, masks = self.are_units_mergeable(
                    merge_unit_groups,
                    sparsity_overlap=sparsity_overlap,
                    merging_mode=merging_mode,
                    return_masks=True,
                )

                for unit_index, unit_id in enumerate(all_unit_ids):
                    if unit_id in merge_new_unit_ids:
                        merge_unit_group = tuple(merge_unit_groups[merge_new_unit_ids.index(unit_id)])
                        sparsity_mask[unit_index] = masks[merge_unit_group]
                    else:
                        # This means that the unit is already in the previous sorting
                        index = self.sorting.id_to_index(unit_id)
                        sparsity_mask[unit_index] = self.sparsity.mask[index]
                sparsity = ChannelSparsity(sparsity_mask, list(all_unit_ids), self.channel_ids)
            elif has_splits:
                # split units
                all_unit_ids = unit_ids
                original_unit_ids = self.unit_ids
                sparsity_mask = np.zeros((len(all_unit_ids), self.sparsity.mask.shape[1]), dtype=bool)
                for unit_index, unit_id in enumerate(all_unit_ids):
                    if unit_id not in original_unit_ids:
                        # then it is a new unit
                        # we assign the original sparsity
                        for split_unit, new_unit_ids in zip(split_units, split_new_unit_ids):
                            if unit_id in new_unit_ids:
                                original_unit_index = self.sorting.id_to_index(split_unit)
                                sparsity_mask[unit_index] = self.sparsity.mask[original_unit_index]
                                break
                    else:
                        original_unit_index = self.sorting.id_to_index(unit_id)
                        sparsity_mask[unit_index] = self.sparsity.mask[original_unit_index]
                sparsity = ChannelSparsity(sparsity_mask, list(all_unit_ids), self.channel_ids)
        else:
            sparsity = None

        # Note that the sorting is a copy we need to go back to the original sorting (if available)
        sorting_provenance = self.get_sorting_provenance()
        if sorting_provenance is None:
            # if the original sorting object is not available anymore (kilosort folder deleted, ....), take the copy
            sorting_provenance = self.sorting
        # add in-memory properties added to the analyzer
        for key in self.sorting.get_property_keys():
            if key not in sorting_provenance.get_property_keys():
                sorting_provenance.set_property(key, self.sorting.get_property(key))

        if merge_unit_groups is None and split_units is None:
            # when only some unit_ids then the sorting must be sliced
            sorting_provenance = sorting_provenance.select_units(unit_ids)
        elif merge_unit_groups is not None:
            assert split_units is None, "split_units must be None when merge_unit_groups is None"
            from spikeinterface.core.sorting_tools import apply_merges_to_sorting

            sorting_provenance, keep_mask, _ = apply_merges_to_sorting(
                sorting=sorting_provenance,
                merge_unit_groups=merge_unit_groups,
                new_unit_ids=merge_new_unit_ids,
                censor_ms=censor_ms,
                return_extra=True,
            )
            if censor_ms is None:
                # in this case having keep_mask None is faster instead of having a vector of ones
                keep_mask = None
        elif split_units is not None:
            assert merge_unit_groups is None, "merge_unit_groups must be None when split_units is not None"
            from spikeinterface.core.sorting_tools import apply_splits_to_sorting

            sorting_provenance = apply_splits_to_sorting(
                sorting=sorting_provenance,
                unit_splits=split_units,
                new_unit_ids=split_new_unit_ids,
            )

        backend_options = {} if backend_options is None else backend_options

        if format == "memory":
            # This make a copy of actual SortingAnalyzer
            new_sorting_analyzer = SortingAnalyzer.create_memory(
                sorting_provenance,
                recording,
                sparsity,
                self.return_in_uV,
                self.peak_sign,
                self.peak_mode,
                self.rec_attributes,
            )

        elif format == "binary_folder":
            # create  a new folder
            assert folder is not None, "For format='binary_folder' folder must be provided"
            folder = Path(folder)
            new_sorting_analyzer = SortingAnalyzer.create_binary_folder(
                folder,
                sorting_provenance,
                recording,
                sparsity,
                self.return_in_uV,
                self.peak_sign,
                self.peak_mode,
                self.rec_attributes,
                backend_options=backend_options,
                lazy=self._lazy,
            )

        elif format == "zarr":
            assert folder is not None, "For format='zarr' folder must be provided"
            folder = clean_zarr_folder_name(folder)
            new_sorting_analyzer = SortingAnalyzer.create_zarr(
                folder,
                sorting_provenance,
                recording,
                sparsity,
                self.return_in_uV,
                self.peak_sign,
                self.peak_mode,
                self.rec_attributes,
                backend_options=backend_options,
                lazy=self._lazy,
            )
        else:
            raise ValueError(f"SortingAnalyzer.save: unsupported format: {format}")

        recompute_dict = {}
        extensions_to_compute = _sort_extensions_by_dependency(
            {ext.extension_name: ext.params for ext in self.extensions.values()}
        )
        for extension_name in extensions_to_compute:
            extension = self.extensions[extension_name]
            if merge_unit_groups is None and split_units is None:
                # copy full or select
                new_sorting_analyzer.extensions[extension_name] = extension.copy(
                    new_sorting_analyzer, unit_ids=unit_ids
                )
            elif merge_unit_groups is not None:
                # merge
                if merging_mode == "soft":
                    new_sorting_analyzer.extensions[extension_name] = extension.merge(
                        new_sorting_analyzer,
                        merge_unit_groups=merge_unit_groups,
                        new_unit_ids=merge_new_unit_ids,
                        keep_mask=keep_mask,
                        verbose=verbose,
                        **job_kwargs,
                    )
                elif merging_mode == "hard":
                    recompute_dict[extension_name] = extension.params
            else:
                # split
                if splitting_mode == "soft":
                    new_sorting_analyzer.extensions[extension_name] = extension.split(
                        new_sorting_analyzer, split_units=split_units, new_unit_ids=split_new_unit_ids, verbose=verbose
                    )
                elif splitting_mode == "hard":
                    recompute_dict[extension_name] = extension.params

        if len(recompute_dict) > 0:
            new_sorting_analyzer.compute_several_extensions(recompute_dict, save=True, verbose=verbose, **job_kwargs)

        return new_sorting_analyzer

    def save_as(self, format="memory", folder=None, backend_options=None) -> "SortingAnalyzer":
        """
        Save SortingAnalyzer object into another format.
        Uselful for memory to zarr or memory to binary.

        Note that the recording provenance or sorting provenance can be lost.

        Mainly propagates the copied sorting and recording properties.

        Parameters
        ----------
        folder : str | Path | None, default: None
            The output folder if `format` is "zarr" or "binary_folder"
        format : "memory" | "binary_folder" | "zarr", default: "memory"
            The new backend format to use
        backend_options : dict | None, default: None
            Keyword arguments for the backend specified by format. It can contain the:

                * storage_options: dict | None (fsspec storage options)
                * saving_options: dict | None (additional saving options for creating and saving datasets, e.g. compression/filters for zarr)
        """
        if format == "zarr":
            folder = clean_zarr_folder_name(folder)
        return self._save_or_select_or_merge_or_split(format=format, folder=folder, backend_options=backend_options)

    def select_units(self, unit_ids, format="memory", folder=None) -> "SortingAnalyzer":
        """
        This method is equivalent to `save_as()` but with a subset of units.
        Filters units by creating a new sorting analyzer object in a new folder.

        Extensions are also updated to filter the selected unit ids.

        Parameters
        ----------
        unit_ids : list or array
            The unit ids to keep in the new SortingAnalyzer object
        format : "memory" | "binary_folder" | "zarr" , default: "memory"
            The format of the returned SortingAnalyzer.
        folder : Path | None, default: None
            The new folder where the analyzer with selected units is copied if `format` is
            "binary_folder" or "zarr"

        Returns
        -------
        analyzer :  SortingAnalyzer
            The newly create sorting_analyzer with the selected units
        """
        if format == "zarr":
            folder = clean_zarr_folder_name(folder)
        return self._save_or_select_or_merge_or_split(format=format, folder=folder, unit_ids=unit_ids)

    def _select_channels(self, channel_ids) -> "SortingAnalyzer":
        """
        This method is equivalent to `save_as()` but with a subset of channels.
        Filters channels by creating a new sorting analyzer object in a new folder.

        Extensions are also updated to filter the selected channel ids.

        Parameters
        ----------
        channel_ids : list or array
            The channel ids to keep in the new SortingAnalyzer object

        Returns
        -------
        analyzer :  SortingAnalyzer
            The newly create sorting_analyzer with the selected channels
        """
        # Check that all channel_ids are in the current channel_ids
        if not np.all(np.isin(channel_ids, self.channel_ids)):
            wrong_channel_ids = [ch for ch in channel_ids if ch not in self.channel_ids]
            raise ValueError(f"Some channel_ids are not in the current channel_ids: {wrong_channel_ids}")

        select_channel_indices_in_old_recording = self.channel_ids_to_indices(channel_ids)

        if self.has_recording() or self.has_temporary_recording():
            new_recording = self.recording.select_channels(channel_ids)
            new_rec_attributes = None
        else:
            new_recording = None
            new_rec_attributes = self.rec_attributes.copy()
            new_rec_attributes["channel_ids"] = np.array(channel_ids)
            # slice properties according to channel_ids
            if "properties" in new_rec_attributes:
                new_properties = {}
                for key, values in new_rec_attributes["properties"].items():
                    values_arr = np.array(values)
                    if len(values_arr) == len(self.channel_ids):
                        # only slice properties that have the same length as channel_ids
                        new_properties[key] = values_arr[select_channel_indices_in_old_recording]
                    else:
                        new_properties[key] = values_arr
                new_rec_attributes["properties"] = new_properties
            if new_rec_attributes.get("probegroup") is not None:
                slice_indices = self.channel_ids_to_indices(channel_ids)
                new_probegroup = new_rec_attributes["probegroup"].get_slice(slice_indices)
                new_rec_attributes["probegroup"] = new_probegroup

        if self.sparsity is not None:
            sparsity_mask = self.sparsity.mask[:, select_channel_indices_in_old_recording]
            new_sparsity = ChannelSparsity(sparsity_mask, self.unit_ids, np.array(channel_ids))
        else:
            new_sparsity = None
        new_sorting_analyzer = SortingAnalyzer.create_memory(
            sorting=self.sorting,
            recording=new_recording,
            sparsity=new_sparsity,
            return_in_uV=self.return_in_uV,
            peak_sign=self.peak_sign,
            peak_mode=self.peak_mode,
            rec_attributes=new_rec_attributes,
        )
        for extension_name, extension in self.extensions.items():
            new_sorting_analyzer.extensions[extension_name] = extension.copy(
                new_sorting_analyzer, channel_ids=channel_ids
            )
        return new_sorting_analyzer

    def remove_units(self, remove_unit_ids, format="memory", folder=None) -> "SortingAnalyzer":
        """
        This method is equivalent to `save_as()` but with removal of a subset of units.
        Filters units by creating a new sorting analyzer object in a new folder.

        Extensions are also updated to remove the unit ids.

        Parameters
        ----------
        remove_unit_ids : list or array
            The unit ids to remove in the new SortingAnalyzer object.
        format : "memory" | "binary_folder" | "zarr" , default: "memory"
            The format of the returned SortingAnalyzer.
        folder : Path or None, default: None
            The new folder where the analyzer without removed units is copied if `format`
            is "binary_folder" or "zarr"

        Returns
        -------
        analyzer :  SortingAnalyzer
            The newly create sorting_analyzer with the selected units
        """
        unit_ids = self.unit_ids[~np.isin(self.unit_ids, remove_unit_ids)]
        if format == "zarr":
            folder = clean_zarr_folder_name(folder)
        return self._save_or_select_or_merge_or_split(format=format, folder=folder, unit_ids=unit_ids)

    def merge_units(
        self,
        merge_unit_groups: list[list[str | int]] | list[tuple[str | int]],
        new_unit_ids: list[int | str] | None = None,
        censor_ms: float | None = None,
        merging_mode: str = "soft",
        sparsity_overlap: float = 0.75,
        raise_error_if_overlap_fails: bool = True,
        new_id_strategy: str = "append",
        return_new_unit_ids: bool = False,
        format: str = "memory",
        folder: Path | str | None = None,
        verbose: bool = False,
        **job_kwargs,
    ) -> "SortingAnalyzer | tuple[SortingAnalyzer, list[int | str]]":
        """
        This method is equivalent to `save_as()` but with a list of merges that have to be achieved.
        Merges units by creating a new SortingAnalyzer object with the appropriate merges

        Extensions are also updated to display the merged `unit_ids`.

        Parameters
        ----------
        merge_unit_groups : list/tuple of lists/tuples
            A list of lists for every merge group. Each element needs to have at least two elements (two units to merge),
            but it can also have more (merge multiple units at once).
        new_unit_ids : None | list, default: None
            A new unit_ids for merged units. If given, it needs to have the same length as `merge_unit_groups`. If None,
            merged units will have the first unit_id of every lists of merges
        censor_ms : None | float, default: None
            When merging units, any spikes violating this refractory period will be discarded. If None all units are kept
        merging_mode : ["soft", "hard"], default: "soft"
            How merges are performed. If the `merge_mode` is "soft" , merges will be approximated, with no reloading of the
            waveforms. This will lead to approximations. If `merge_mode` is "hard", recomputations are accurately performed,
            reloading waveforms if needed
        sparsity_overlap : float, default 0.75
            The percentage of overlap that units should share in order to accept merges. If this criteria is not
            achieved for a pair of units, soft merging will not be applied to them.
        raise_error_if_overlap_fails : bool, default: True
            If True and `sparsity_overlap` fails for any unit merges, this will raise an error. If False, units which fail the
            `sparsity_overlap` threshold will be skipped in the merge.
        new_id_strategy : "append" | "take_first", default: "append"
            The strategy that should be used, if `new_unit_ids` is None, to create new unit_ids.

                * "append" : new_units_ids will be added at the end of max(sorting.unit_ids)
                * "take_first" : new_unit_ids will be the first unit_id of every list of merges
        return_new_unit_ids : bool, default False
            Alse return new_unit_ids which are the ids of the new units.
        folder : Path | None, default: None
            The new folder where the analyzer with merged units is copied for `format` "binary_folder" or "zarr"
        format : "memory" | "binary_folder" | "zarr", default: "memory"
            The format of SortingAnalyzer
        verbose : bool, default: False
            Whether to display calculations (such as sparsity estimation)

        Returns
        -------
        analyzer :  SortingAnalyzer
            The newly create `SortingAnalyzer` with the selected units
        """

        if format == "zarr":
            folder = clean_zarr_folder_name(folder)

        assert merging_mode in ["soft", "hard"], "Merging mode should be either soft or hard"

        if len(merge_unit_groups) == 0:
            raise ValueError("Merging requires at least one group of units to merge")

        for units in merge_unit_groups:
            if len(units) < 2:
                raise ValueError("Merging requires at least two units to merge")

        # remove units which do not pass the sparsity threshold
        if self.sparsity is not None and merging_mode == "soft":
            mergeable = self.are_units_mergeable(
                merge_unit_groups,
                sparsity_overlap=sparsity_overlap,
                merging_mode=merging_mode,
                return_masks=False,
            )

            mergeable_unit_groups = []
            unmergeable_unit_groups = []
            new_unit_ids_mergeable = [] if new_unit_ids is not None else None
            for i, (merge_unit_group, mergeable) in enumerate(zip(merge_unit_groups, mergeable.values())):
                if mergeable:
                    mergeable_unit_groups.append(merge_unit_group)
                    if new_unit_ids_mergeable is not None:
                        new_unit_ids_mergeable.append(new_unit_ids[i])
                else:
                    unmergeable_unit_groups.append(merge_unit_group)

            if len(unmergeable_unit_groups) > 0:
                if raise_error_if_overlap_fails:
                    error_message = f"The sparsity of the units in the merge groups {unmergeable_unit_groups} do not overlap enough for a soft merge using a sparsity threshold of {sparsity_overlap}. Either lower your `sparsity_overlap` or use the flag `raise_error_if_overlap_fails = False` to skip these units in your merge."
                    raise Exception(error_message)
                else:
                    warning_message = f"The sparsity of the units in the merge groups {unmergeable_unit_groups} do not overlap enough for a soft merge using a sparsity threshold of {sparsity_overlap}. They will not be merged."
                    warnings.warn(warning_message)
        else:
            mergeable_unit_groups = merge_unit_groups
            new_unit_ids_mergeable = new_unit_ids

        if len(mergeable_unit_groups) == 0:
            warnings.warn("No mergeable unit groups found.")
            return self if not return_new_unit_ids else (self, [])

        new_unit_ids = generate_unit_ids_for_merge_group(
            self.unit_ids, mergeable_unit_groups, new_unit_ids_mergeable, new_id_strategy
        )
        all_unit_ids = _get_ids_after_merging(self.unit_ids, mergeable_unit_groups, new_unit_ids=new_unit_ids)

        new_analyzer = self._save_or_select_or_merge_or_split(
            format=format,
            folder=folder,
            merge_unit_groups=mergeable_unit_groups,
            unit_ids=all_unit_ids,
            censor_ms=censor_ms,
            merging_mode=merging_mode,
            sparsity_overlap=sparsity_overlap,
            verbose=verbose,
            merge_new_unit_ids=new_unit_ids,
            **job_kwargs,
        )
        if return_new_unit_ids:
            return new_analyzer, new_unit_ids
        else:
            return new_analyzer

    def split_units(
        self,
        split_units: dict[list[str | int], list[int] | list[list[int]]],
        new_unit_ids: list[list[int | str]] | None = None,
        new_id_strategy: str = "append",
        return_new_unit_ids: bool = False,
        format: str = "memory",
        folder: Path | str | None = None,
        verbose: bool = False,
        **job_kwargs,
    ) -> "SortingAnalyzer | tuple[SortingAnalyzer, list[int | str]]":
        """
        This method is equivalent to `save_as()` but with a list of splits that have to be achieved.
        Split units by creating a new SortingAnalyzer object with the appropriate splits

        Extensions are also updated to display the split `unit_ids`.

        Parameters
        ----------
        split_units : dict
            A dictionary with the keys being the unit ids to split and the values being the split indices.
            The split indices for each unit MUST be a list of lists, where each sublist (at least two) contains the
            indices of the spikes to be assigned to the each split. The sum of the lengths of the sublists must equal
            the number of spikes in the unit.
        new_unit_ids : None | list, default: None
            A new unit_ids for split units. If given, it needs to have the same length as `merge_unit_groups`. If None,
            merged units will have the first unit_id of every lists of merges
        new_id_strategy : "append" | "split", default: "append"
            The strategy that should be used, if `new_unit_ids` is None, to create new unit_ids.

                * "append" : new_units_ids will be added at the end of max(sorting.unit_ids)
                * "split" : new_unit_ids will be the original unit_id to split with -{subsplit}
        return_new_unit_ids : bool, default False
            Alse return new_unit_ids which are the ids of the new units.
        folder : Path | None, default: None
            The new folder where the analyzer with merged units is copied for `format` "binary_folder" or "zarr"
        format : "memory" | "binary_folder" | "zarr", default: "memory"
            The format of SortingAnalyzer
        verbose : bool, default: False
            Whether to display calculations (such as sparsity estimation)

        Returns
        -------
        analyzer :  SortingAnalyzer
            The newly create `SortingAnalyzer` with the selected units
        """

        if format == "zarr":
            folder = clean_zarr_folder_name(folder)

        if len(split_units) == 0:
            raise ValueError("Splitting requires at least one unit to split")

        check_unit_splits_consistency(split_units, self.sorting)

        new_unit_ids = generate_unit_ids_for_split(self.unit_ids, split_units, new_unit_ids, new_id_strategy)
        all_unit_ids = _get_ids_after_splitting(self.unit_ids, split_units, new_unit_ids=new_unit_ids)

        new_analyzer = self._save_or_select_or_merge_or_split(
            format=format,
            folder=folder,
            split_units=split_units,
            unit_ids=all_unit_ids,
            verbose=verbose,
            split_new_unit_ids=new_unit_ids,
            **job_kwargs,
        )
        if return_new_unit_ids:
            return new_analyzer, new_unit_ids
        else:
            return new_analyzer

    def copy(self):
        """
        Create a a copy of SortingAnalyzer with format "memory".
        """
        return self._save_or_select_or_merge_or_split(format="memory", folder=None)

    def is_read_only(self) -> bool:
        if self._read_only:
            return True
        if self.format == "memory":
            return False
        elif self.format == "binary_folder":
            return not os.access(self.folder, os.W_OK)
        else:
            if not is_path_remote(self.folder):
                return not os.access(self.folder, os.W_OK)
            else:
                # in this case we don't know if the file is read only so an error
                # will be raised if we try to save/append
                return False

    ## map attribute and property zone

    @property
    def recording(self) -> BaseRecording:
        if not self.has_recording() and not self.has_temporary_recording():
            raise ValueError("SortingAnalyzer could not load the recording")
        return self._temporary_recording or self._recording

    @property
    def channel_ids(self) -> np.ndarray:
        return np.array(self.rec_attributes["channel_ids"])

    @property
    def sampling_frequency(self) -> float:
        return self.sorting.get_sampling_frequency()

    @property
    def unit_ids(self) -> np.ndarray:
        return self.sorting.unit_ids

    def has_recording(self) -> bool:
        return self._recording is not None

    def has_temporary_recording(self) -> bool:
        return self._temporary_recording is not None

    def is_sparse(self) -> bool:
        return self.sparsity is not None

    def is_filtered(self) -> bool:
        return self.rec_attributes["is_filtered"]

    def get_sorting_provenance(self):
        """
        Get the original sorting if possible otherwise return None
        """
        from .loading import load

        sorting_provenance = None
        if self.format == "memory":
            # the original sorting provenance is not kept in that case
            pass
        elif self.format == "binary_folder":
            for type in ("json", "pickle"):
                filename = self.folder / "sorting" / f"provenance.{type}"
                sorting_provenance = None
                if not filename.is_file():
                    # Legacy location
                    filename = self.folder / "sorting_provenance.json"
                # try-except here is because it's not required to be able
                # to load the sorting provenance, as the user might have deleted
                # the original sorting folder
                if filename.is_file():
                    try:
                        sorting_provenance = load(filename, base_folder=self.folder)
                        break
                    except Exception:
                        pass
        elif self.format == "zarr":
            zarr_root = self._get_zarr_root(mode="r")
            sorting_provenance = None
            # In zarr v3, sorting_provenance is stored in attributes (in zarr v2 it was an object array)
            sort_dict = zarr_root["sorting"].attrs.get("provenance")
            if sort_dict is None:
                # Legacy
                sort_dict = get_zarr_attr_or_legacy_object(zarr_root, "sorting_provenance")
            if sort_dict is not None:
                # try-except here is because it's not required to be able
                # to load the sorting provenance, as the user might have deleted
                # the original sorting folder
                try:
                    sorting_provenance = load(sort_dict, base_folder=self.folder)
                except Exception:
                    pass

        return sorting_provenance

    def get_num_samples(self, segment_index: Optional[int] = None) -> int:
        # we use self.sorting to check segment_index
        segment_index = self.sorting._check_segment_index(segment_index)
        return self.rec_attributes["num_samples"][segment_index]

    def get_total_samples(self) -> int:
        s = 0
        for segment_index in range(self.get_num_segments()):
            s += self.get_num_samples(segment_index)
        return s

    def get_total_duration(self) -> float:
        if self.has_recording() or self.has_temporary_recording():
            duration = self.recording.get_total_duration()
        else:
            duration = self.get_total_samples() / self.sampling_frequency
        return duration

    def get_num_channels(self) -> int:
        return self.rec_attributes["num_channels"]

    def get_num_segments(self) -> int:
        return self.sorting.get_num_segments()

    def get_probegroup(self):
        return self.rec_attributes["probegroup"]

    def get_probe(self):
        probegroup = self.get_probegroup()
        assert len(probegroup.probes) == 1, "There are several probes. Use `get_probegroup()`"
        return probegroup.probes[0]

    def get_channel_locations(self) -> np.ndarray:
        # important note : contrary to recording
        # this give all channel locations, so no kwargs like channel_ids and axes
        probegroup = self.get_probegroup()
        probe_as_numpy_array = probegroup.to_numpy(complete=True)
        # we need to sort by device_channel_indices to ensure the order of locations is correct
        probe_as_numpy_array = probe_as_numpy_array[np.argsort(probe_as_numpy_array["device_channel_indices"])]
        ndim = probegroup.ndim
        locations = np.zeros((probe_as_numpy_array.size, ndim), dtype="float64")
        # here we only loop through xy because only 2d locations are supported
        for i, dim in enumerate(["x", "y"][:ndim]):
            locations[:, i] = probe_as_numpy_array[dim]
        return locations

    def channel_ids_to_indices(self, channel_ids) -> np.ndarray:
        all_channel_ids = list(self.rec_attributes["channel_ids"])
        indices = np.array([all_channel_ids.index(id) for id in channel_ids], dtype=int)
        return indices

    def get_dtype(self):
        return self.rec_attributes["dtype"]

    def get_num_units(self) -> int:
        return self.sorting.get_num_units()

    def frame_slice(self, start_frame=None, end_frame=None, slice_mode="hard", **job_kwargs):
        """
        Do a frame slice.
        """

        assert slice_mode in ["soft", "hard"]

        sorting = self.sorting.frame_slice(start_frame=start_frame, end_frame=end_frame)
        recording = self.recording.frame_slice(start_frame=start_frame, end_frame=end_frame)
        sparsity = self.sparsity

        new_sorting_analyzer = SortingAnalyzer.create_memory(
            sorting, recording, sparsity, self.return_in_uV, self.rec_attributes
        )

        sorted_extensions = _sort_extensions_by_dependency(self.extensions)
        qm_extension_params = sorted_extensions.pop("quality_metrics", None)
        if qm_extension_params is not None:
            sorted_extensions["quality_metrics"] = qm_extension_params

        if slice_mode == "hard":
            extensions_dict = {
                extension_name: extension.params for extension_name, extension in sorted_extensions.items()
            }
            new_sorting_analyzer.compute(extensions_dict)
        elif slice_mode == "soft":
            for extension_name, extension in sorted_extensions.items():
                new_sorting_analyzer.extensions[extension_name] = extension.frame_slice(
                    new_sorting_analyzer,
                    start_frame=start_frame,
                    end_frame=end_frame,
                    **job_kwargs,
                )

        return new_sorting_analyzer

    ## extensions zone
    def compute(self, input, save=True, extension_params=None, verbose=False, **kwargs) -> "AnalyzerExtension | None":
        """
        Compute one extension or several extensiosn.
        Internally calls compute_one_extension() or compute_several_extensions() depending on the input type.

        Parameters
        ----------
        input : str or dict or list
            The extensions to compute, which can be passed as:
            * a string: compute one extension. Additional parameters can be passed as key word arguments.
            * a dict: compute several extensions. The keys are the extension names and the values are dictionaries with the extension parameters.
            * a list: compute several extensions. The list contains the extension names. Additional parameters can be passed with the extension_params
            argument.
        save : bool, default: True
            If True the extension is saved to disk (only if sorting analyzer format is not "memory").
        extension_params : dict or None, default: None
            If input is a list, this parameter can be used to specify parameters for each extension.
            The extension_params keys must be included in the input list.
        **kwargs:
            All other kwargs are transmitted to extension.set_params() (if input is a string) or job_kwargs

        Returns
        -------
        extension : SortingAnalyzerExtension | None
            The extension instance if input is a string, None otherwise.

        Examples
        --------
        This function accepts the following possible signatures for flexibility:

        Compute one extension, with parameters:
        >>> analyzer.compute("waveforms", ms_before=1.5, ms_after=2.5)

        Compute two extensions with a list as input and with default parameters:
        >>> analyzer.compute(["random_spikes", "waveforms"])

        Compute two extensions with dict as input, one dict per extension
        >>> analyzer.compute({"random_spikes":{}, "waveforms":{"ms_before":1.5, "ms_after", "2.5"}})

        Compute two extensions with an input list specifying custom parameters for one
        (the other will use default parameters):
        >>> analyzer.compute(\
["random_spikes", "waveforms"],\
extension_params={"waveforms":{"ms_before":1.5, "ms_after": "2.5"}}\
)

        """
        if self._read_only:
            # If the analyzer is read-only, we can compute extensions in memory but we won't save / overwrite any existing
            # extension on disk. This is to avoid overwriting existing extensions when the analyzer is read-only.
            save = False
        if isinstance(input, str):
            return self.compute_one_extension(extension_name=input, save=save, verbose=verbose, **kwargs)
        elif isinstance(input, dict):
            params_, job_kwargs = split_job_kwargs(kwargs)
            assert len(params_) == 0, (
                "Too many arguments for SortingAnalyzer.compute_several_extensions(), "
                f"please remove the arguments {set(params_)} from the compute function."
            )
            self.compute_several_extensions(extensions=input, save=save, verbose=verbose, **job_kwargs)
        elif isinstance(input, list):
            params_, job_kwargs = split_job_kwargs(kwargs)
            assert len(params_) == 0, (
                "Too many arguments for SortingAnalyzer.compute_several_extensions(), "
                f"please remove the arguments {set(params_)} from the compute function."
            )
            extensions = {k: {} for k in input}
            if extension_params is not None:
                for ext_name, ext_params in extension_params.items():
                    assert ext_name in input, (
                        f"SortingAnalyzer.compute(): Parameters specified for {ext_name}, which is not in the specified {input}"
                    )
                    extensions[ext_name] = ext_params
            self.compute_several_extensions(extensions=extensions, save=save, verbose=verbose, **job_kwargs)
        else:
            raise ValueError("SortingAnalyzer.compute() needs a str, dict or list")

    def compute_one_extension(self, extension_name, save=True, verbose=False, **kwargs) -> "AnalyzerExtension":
        """
        Compute one extension.

        Important note: when computing again an extension, all extensions that depend on it
        will be automatically and silently deleted to keep a coherent data.

        Parameters
        ----------
        extension_name : str
            The name of the extension.
            For instance "waveforms", "templates", ...
        save : bool, default: True
            If True the extension is saved to disk (only if sorting analyzer format is not "memory").
            If False the extension will only live in memory as long as the object is deleted.
            save=False is convenient to try some parameters without changing an already saved extension.

        **kwargs:
            All other kwargs are transmitted to extension.set_params() or job_kwargs

        Returns
        -------
        result_extension : AnalyzerExtension
            Return the extension instance

        Examples
        --------

        >>> Note that the return is the instance extension.
        >>> extension = sorting_analyzer.compute("waveforms", **some_params)
        >>> extension = sorting_analyzer.compute_one_extension("waveforms", **some_params)
        >>> wfs = extension.data["waveforms"]
        >>> # Note this can be be done in the old way style BUT the return is not the same it return directly data
        >>> wfs = compute_waveforms(sorting_analyzer, **some_params)

        """
        if self._read_only:
            save = False
        extension_class = get_extension_class(extension_name)

        self._delete_children(extension_name, self._get_extensions_params())

        params, job_kwargs = split_job_kwargs(kwargs)

        # check dependencies
        if extension_class.need_recording:
            assert self.has_recording() or self.has_temporary_recording(), (
                f"Extension {extension_name} requires the recording"
            )
        required_dependencies = extension_class.get_required_dependencies(**params)
        for dependency_name in required_dependencies:
            if "|" in dependency_name:
                ok = any(self.get_extension(name) is not None for name in dependency_name.split("|"))
            else:
                ok = self.get_extension(dependency_name) is not None
            assert ok, f"Extension {extension_name} requires {dependency_name} to be computed first"

        extension_instance = extension_class(self)
        should_save = save and not self.is_read_only()
        try:
            extension_instance.set_params(save=save, **params)
            if extension_class.need_job_kwargs:
                extension_instance.run(save=save, verbose=verbose, **job_kwargs)
            else:
                extension_instance.run(save=save, verbose=verbose)
            if not self._lazy:
                for variable_name in extension_instance.data.keys():
                    # Materialize the data if not in lazy mode
                    if isinstance(extension_instance.data[variable_name], (np.memmap, zarr.Array)):
                        extension_instance.data[variable_name] = np.array(extension_instance.data[variable_name])
        except (Exception, KeyboardInterrupt):
            if should_save:
                extension_instance._delete_extension_folder()
                self.extensions.pop(extension_name, None)
            raise

        self.extensions[extension_name] = extension_instance
        return extension_instance

    def compute_several_extensions(
        self, extensions, save=True, verbose=False, gather_mode=None, gather_kwargs=None, **job_kwargs
    ):
        """
        Compute several extensions

        Important note: when computing again an extension, all extensions that depend on it
        will be automatically and silently deleted to keep a coherent data.


        Parameters
        ----------
        extensions : dict
            Keys are extension_names and values are params.
        save : bool, default: True
            If the extension can be saved then it is saved.
            If not then the extension will only live in memory as long as the object is deleted.
            save=False is convenient to try some parameters without changing an already saved extension.
            If True the extension is saved to disk (only if sorting analyzer format is not "memory" or read-only).
        gather_mode : "memory" | "numpy" | "zarr" | None, default: None
            Gather mode for node_pipeline extensions. If None, the results are gathered using the same format
            as the SortingAnalyzer ("memory" for "memory", "npy" for "binary_folder", "zarr" for "zarr").
        gather_kwargs : dict | None, default: None
            Additional keyword arguments for the gather function. If None, default gather kwargs are used.
            If True the extension is saved to disk (only if sorting analyzer format is not "memory").

        Returns
        -------
        No return

        Examples
        --------

        >>> sorting_analyzer.compute({"waveforms": {"ms_before": 1.2}, "templates" : {"operators": ["average", "std", ]} })
        >>> sorting_analyzer.compute_several_extensions({"waveforms": {"ms_before": 1.2}, "templates" : {"operators": ["average", "std"]}})

        """
        if self._read_only:
            save = False
        # Check dependencies: either already computed or in the extensions to compute
        extensions_to_compute = list(extensions.keys())
        for extension_name, extension_params in extensions.items():
            required_dependencies = get_extension_class(extension_name).get_required_dependencies(**extension_params)
            for dependency_name in required_dependencies:
                if "|" in dependency_name:
                    ok = any(
                        self.has_extension(name) or name in extensions_to_compute for name in dependency_name.split("|")
                    )
                else:
                    ok = self.has_extension(dependency_name) or dependency_name in extensions_to_compute
                assert ok, f"Extension {extension_name} requires {dependency_name} to be computed first"

        # Sort extensions by dependency order
        sorted_extensions = _sort_extensions_by_dependency(extensions)

        all_extensions_params = {**self._get_extensions_params(), **extensions}
        for extension_name in sorted_extensions.keys():
            self._delete_children(extension_name, all_extensions_params)

        # Group extensions by pipeline usage, to run them together
        # Extensions whose dependencies (required or optional) include pipeline extensions are run after the pipeline
        extensions_with_pipeline = {}
        extensions_pre_pipeline = {}
        extensions_post_pipeline = {}
        for extension_name, extension_params in sorted_extensions.items():
            extension_class = get_extension_class(extension_name)
            if extension_class.use_nodepipeline:
                extensions_with_pipeline[extension_name] = extension_params
            elif any(
                get_extension_class(d).use_nodepipeline
                for d in extension_class.get_any_dependencies(**extension_params)
                if d in sorted_extensions
            ):
                extensions_post_pipeline[extension_name] = extension_params
            else:
                extensions_pre_pipeline[extension_name] = extension_params

        # First extensions without pipeline
        for extension_name, extension_params in extensions_pre_pipeline.items():
            extension_class = get_extension_class(extension_name)
            if extension_class.need_job_kwargs:
                self.compute_one_extension(extension_name, save=save, verbose=verbose, **extension_params, **job_kwargs)
            else:
                self.compute_one_extension(extension_name, save=save, verbose=verbose, **extension_params)
        # then extensions with pipeline
        if len(extensions_with_pipeline) > 0:
            all_nodes = []
            result_routage = []
            extension_instances = {}

            # decide how the pipeline results are gathered.
            # when we save to a disk format we gather directly to the extension final location
            # (npy files or zarr datasets) to avoid an extra in-memory copy. Otherwise (memory
            # format, save=False or read-only analyzer) we gather in memory.
            save_to_disk = save and not self.is_read_only()
            if gather_mode is None:
                if save_to_disk and self.format == "binary_folder":
                    gather_mode = "npy"
                elif save_to_disk and self.format == "zarr":
                    gather_mode = "zarr"
                else:
                    gather_mode = "memory"
            if gather_kwargs is None:
                gather_kwargs = {}

            # for disk gather modes we build one destination per output variable
            gather_dest = [] if gather_mode in ("npy", "zarr") else None

            try:
                for extension_name, extension_params in extensions_with_pipeline.items():
                    extension_class = get_extension_class(extension_name)
                    assert self.has_recording() or self.has_temporary_recording(), (
                        f"Extension {extension_name} requires the recording"
                    )

                    extension_folder = self.folder / "extensions" / extension_name if gather_dest is not None else None
                    for variable_name in extension_class.nodepipeline_variables:
                        result_routage.append((extension_name, variable_name))
                        if gather_mode == "npy":
                            gather_dest.append(extension_folder / f"{variable_name}.npy")
                        elif gather_mode == "zarr":
                            gather_dest.append(extension_folder / variable_name)

                    extension_instance = extension_class(self)
                    extension_instance.set_params(save=save, **extension_params)
                    extension_instances[extension_name] = extension_instance

                    nodes = extension_instance.get_pipeline_nodes()
                    all_nodes.extend(nodes)

                # reset and save params before running so the pipeline can gather directly into the
                # (freshly created) extension folders/groups (mirrors AnalyzerExtension.run())
                if save_to_disk:
                    for extension_instance in extension_instances.values():
                        extension_instance._save_params()
                        extension_instance._save_importing_provenance()

                job_name = "Compute : " + " + ".join(extensions_with_pipeline.keys())

                t_start = perf_counter()
                results = run_node_pipeline(
                    self.recording,
                    all_nodes,
                    job_kwargs=job_kwargs,
                    job_name=job_name,
                    gather_mode=gather_mode,
                    dest=gather_dest,
                    gather_kwargs=gather_kwargs,
                    squeeze_output=False,
                    verbose=verbose,
                )
                t_end = perf_counter()
                # for pipeline node extensions we can only track the runtime of the run_node_pipeline
                runtime_s = t_end - t_start

                for r, result in enumerate(results):
                    extension_name, variable_name = result_routage[r]
                    extension_instances[extension_name].data[variable_name] = result
                    extension_instances[extension_name].run_info["runtime_s"] = runtime_s
                    extension_instances[extension_name].run_info["run_completed"] = True

                for extension_name, extension_instance in extension_instances.items():
                    if save_to_disk:
                        # params/provenance already saved above (before the run). Here we only persist
                        # the run info and the data. For disk gather modes the data is already written
                        # to its final location so _save_data() is a no-op for those variables.
                        extension_instance._save_run_info()
                        extension_instance._save_data()
                        if self.format == "zarr":
                            zarr.consolidate_metadata(self._get_zarr_root().store)
                    if not self._lazy and gather_mode != "memory":
                        # Materialize the data if not in lazy mode
                        for variable_name in list(extension_instance.data.keys()):
                            if isinstance(extension_instance.data[variable_name], (np.memmap, zarr.Array)):
                                extension_instance.data[variable_name] = np.array(
                                    extension_instance.data[variable_name]
                                )
                    self.extensions[extension_name] = extension_instance

            except (Exception, KeyboardInterrupt):
                for extension_name, extension_instance in extension_instances.items():
                    self.extensions.pop(extension_name, None)
                    if save and not self.is_read_only():
                        extension_instance._delete_extension_folder()
                raise

        for extension_name, extension_params in extensions_post_pipeline.items():
            extension_class = get_extension_class(extension_name)
            if extension_class.need_job_kwargs:
                self.compute_one_extension(extension_name, save=save, verbose=verbose, **extension_params, **job_kwargs)
            else:
                self.compute_one_extension(extension_name, save=save, verbose=verbose, **extension_params)

    def get_saved_extension_names(self):
        """
        Get extension names saved in folder or zarr that can be loaded.
        This do not load data, this only explores the directory.
        """
        saved_extension_names = []
        if self.format == "binary_folder":
            ext_folder = self.folder / "extensions"
            if ext_folder.is_dir():
                for extension_folder in ext_folder.iterdir():
                    is_saved = extension_folder.is_dir() and (extension_folder / "params.json").is_file()
                    if not is_saved:
                        continue
                    saved_extension_names.append(extension_folder.stem)

        elif self.format == "zarr":
            zarr_root = self._get_zarr_root(mode="r")
            # Avoid iterating zarr_root.keys() because legacy v2 stores may contain
            # object-dtype arrays (e.g. "recording", "sorting_provenance") that zarr v3
            # cannot parse, causing ValueError on enumeration.
            try:
                extension_group = zarr_root["extensions"]
            except KeyError:
                extension_group = None
            if extension_group is not None:
                for extension_name, extension in iterate_zarr_group(extension_group):
                    if "params" in extension.attrs.keys():
                        saved_extension_names.append(extension_name)

        else:
            raise ValueError("SortingAnalyzer.get_saved_extension_names() works only with binary_folder and zarr")

        return saved_extension_names

    def get_extension(self, extension_name: str):
        """
        Get a AnalyzerExtension.
        If not loaded then load is automatic.

        Return None if the extension is not computed yet (this avoids the use of has_extension() and then get it)

        """
        if extension_name in self.extensions:
            return self.extensions[extension_name]

        elif self.format != "memory" and self.has_extension(extension_name):
            self.load_extension(extension_name)
            return self.extensions[extension_name]

        else:
            return None

    def load_extension(self, extension_name: str):
        """
        Load an extension from a folder or zarr into the `SortingAnalyzer.extensions` dict.

        Parameters
        ----------
        extension_name : str
            The extension name.

        Returns
        -------
        ext_instance:
            The loaded instance of the extension

        """
        assert self.format != "memory", (
            "SortingAnalyzer.load_extension() does not work for format='memory' use SortingAnalyzer.get_extension() instead"
        )

        extension_class = get_extension_class(extension_name)

        if extension_class is None:
            return None

        extension_instance = extension_class.load(self, lazy=self._lazy)

        self.extensions[extension_name] = extension_instance

        return extension_instance

    def load_all_saved_extension(self):
        """
        Load all saved extensions in memory.
        """
        for extension_name in self.get_saved_extension_names():
            self.load_extension(extension_name)

    def _delete_extension_storage(self, extension_name) -> None:
        if self.format == "binary_folder":
            extension_folder = Path(self.folder).joinpath("extensions", extension_name)
            if extension_folder.is_dir():
                shutil.rmtree(extension_folder)
        if self.format == "zarr":
            zarr_root = self._get_zarr_root(mode="r+")
            if extension_name in (root := zarr_root["extensions"]):
                del root[extension_name]
                zarr.consolidate_metadata(zarr_root.store)

    def delete_extension(self, extension_name) -> None:
        """
        Delete the extension from the dict and also in the persistent zarr or folder.
        """
        extension = self.extensions.get(extension_name)
        if extension is not None:
            # Call delete() on the loaded instance so it closes any open memmap handles before
            # removing the on-disk files (otherwise rmtree can raise a PermissionError on Windows).
            extension.delete()
        elif self.format != "memory" and not self._read_only:
            self._delete_extension_storage(extension_name)

        # remove from dict
        self.extensions.pop(extension_name, None)

    def _delete_children(self, extension_name, all_extension_params) -> None:
        """
        Delete the children of ``extension_name`` before it is recomputed.
        """
        children = _get_children_dependencies(extension_name, all_extension_params)
        deleted_parents = {extension_name, *children}
        deleted = []
        for child in children:
            extension = self.get_extension(child)
            if extension is None or extension._remove_dependent_data(deleted_parents):
                continue
            self.delete_extension(child)
            deleted.append(child)
        if len(deleted) > 0:
            warnings.warn(
                f"Deleted extensions {deleted} because they depend on '{extension_name}', which is being recomputed."
            )

    def get_loaded_extension_names(self):
        """
        Return the loaded or already computed extensions names.
        """
        return list(self.extensions.keys())

    def _get_extensions_params(self) -> dict[str, dict]:
        """
        Return the params of all computed extensions (loaded or saved), keyed by extension name.
        """
        # saved-but-unloaded extensions fall back to default params rather than being read from disk
        params: dict[str, dict] = {}
        if self.format != "memory":
            params = {name: {} for name in self.get_saved_extension_names()}
        params.update({name: ext.params for name, ext in self.extensions.items()})
        return params

    def has_extension(self, extension_name: str) -> bool:
        """
        Check if the extension exists in memory (dict) or in the folder or in zarr.
        """
        if extension_name in self.extensions:
            return True
        elif self.format == "memory":
            return False
        elif extension_name in self.get_saved_extension_names():
            return True
        else:
            return False

    def get_computable_extensions(self):
        """
        Get all extensions that can be computed by the analyzer.
        """
        return get_available_analyzer_extensions()

    def get_default_extension_params(self, extension_name: str) -> dict:
        """
        Get the default params for an extension.

        Parameters
        ----------
        extension_name : str
            The extension name

        Returns
        -------
        default_params : dict
            The default parameters for the extension
        """
        return get_default_analyzer_extension_params(extension_name)

    def get_metrics_extension_data(self):
        """
        Get all metrics data into a single dataframe.

        Returns
        -------
        metrics_df : pandas.DataFrame
            A concatenated dataframe with all available metrics.

        Notes
        -----
        Duplicated columns are removed (can happen if several metric extensions have a metric with the same name).
        """
        import pandas as pd
        from spikeinterface.core.analyzer_extension_core import BaseMetricExtension

        all_metrics_data = []
        for extension_name in get_available_analyzer_extensions():
            extension_class = get_extension_class(extension_name)
            if issubclass(extension_class, BaseMetricExtension):
                # load available metric extensions even if not yet loaded
                if self.has_extension(extension_name):
                    ext = self.get_extension(extension_name)
                    metric_data = ext.get_data()
                    all_metrics_data.append(metric_data)

        if len(all_metrics_data) > 0:
            metrics_df = pd.concat(all_metrics_data, axis=1)
        else:
            metrics_df = pd.DataFrame(index=self.unit_ids)

        # Remove duplicated columns (can happen if several metric extensions have a metric with the same name)
        metrics_df = metrics_df.loc[:, ~metrics_df.columns.duplicated()]

        return metrics_df


def _sort_extensions_by_dependency(extensions):
    """
    Sorts a dictionary of extensions so that the parents of each extension are on the "left" of their children.
    Assumes there is a valid ordering of the included extensions.

    Parameters
    ----------
    extensions : dict
        A dict of extensions and their parameters.

    Returns
    -------
    sorted_extensions : dict
        A dict of extensions, with the parents on the left of their children.
    """

    extensions_list = list(extensions.keys())
    extension_params_list = list(extensions.values())

    i = 0
    while i < len(extensions_list):
        extension = extensions_list[i]
        extension_params = extension_params_list[i]

        required_dependencies = get_extension_class(extension).get_required_dependencies(**extension_params)
        optional_dependencies = get_extension_class(extension).get_optional_dependencies(**extension_params)

        # Split cases with an "or" in them, and flatten into a list
        all_dependencies = required_dependencies + optional_dependencies
        dependencies = list(chain.from_iterable([dependency.split("|") for dependency in all_dependencies]))

        # Should only iterate if nothing has happened.
        # Otherwise, should check the dependency which has just been moved => at position i
        did_nothing = True
        for dependency in dependencies:
            # if dependency is on the right, move it left of the current dependency
            if dependency in extensions_list[i:]:
                dependency_arg = extensions_list.index(dependency)

                extension_params_list.pop(dependency_arg)
                extension_params_list.insert(i, extensions[dependency])

                extensions_list.pop(dependency_arg)
                extensions_list.insert(i, dependency)

                did_nothing = False

        if did_nothing:
            i += 1

    return dict(zip(extensions_list, extension_params_list))


global _possible_extensions
_possible_extensions = []


def _get_children_dependencies(extension_name, all_extension_params):
    """
    Extension classes have a `depend_on` attribute to declare on which class they
    depend on. For instance "templates" depends on "waveforms". "waveforms" depends on "random_spikes".

    This function is going the opposite way: it finds all children that depend on a
    particular extension.

    The implementation is recursive so that the output includes children, grand children, great grand children, etc.

    This function is useful for deleting existing extensions on recompute.
    For instance, recomputing the "waveforms" needs to delete the "templates", since the latter depends on the former.
    For this particular example, if we change the "ms_before" parameter of the "waveforms", also the "templates" will
    require recomputation as this parameter is inherited.

    Depending on their parameters, certain extensions depend on different combinations of extensions. E.g. if you're
    computing snrs, then noise_levels has quality_metrics as a child. But if you're just computing firing_rate,
    then it does not. Hence the dependency graph depends on what other extensions are being computed, or are saved
    in the analyzer. We account for these through the `all_extension_params` argument.

    Parameters
    ----------
    extension_name : str
        The parent extension name.
    all_extension_params : dict
        Mapping of computed + new extension name as keys and their params as values.

    Returns
    -------
    names : list
        The children, grand children, etc. of ``extension_name``.
    """
    names = []
    for child, params in all_extension_params.items():
        extension_class = get_extension_class(child)
        if extension_class is None:
            # the dependencies of an unknown extension (e.g. a custom extension not imported) are not known
            continue
        if child not in names and extension_name in extension_class.get_any_dependencies(**params):
            names.append(child)
            names.extend(n for n in _get_children_dependencies(child, all_extension_params) if n not in names)
    return names


def register_result_extension(extension_class):
    """
    This maintains a list of possible extensions that are available.
    It depends on the imported submodules (e.g. for postprocessing module).

    For instance with:
    import spikeinterface as si
    only one extension will be available
    but with
    import spikeinterface.postprocessing
    more extensions will be available
    """
    assert issubclass(extension_class, AnalyzerExtension)
    assert extension_class.extension_name is not None, "extension_name must not be None"
    global _possible_extensions

    already_registered = any(extension_class is ext for ext in _possible_extensions)
    if not already_registered:
        assert all(extension_class.extension_name != ext.extension_name for ext in _possible_extensions), (
            "Extension name already exists"
        )

        _possible_extensions.append(extension_class)


def get_extension_class(extension_name: str, auto_import=True):
    """
    Get extension class from name and check if registered.

    Parameters
    ----------
    extension_name : str
        The extension name.
    auto_import : bool, default: True
        Auto import the module if the extension class is not registered yet.

    Returns
    -------
    ext_class:
        The class of the extension.
    """
    global _possible_extensions
    extensions_dict = {ext.extension_name: ext for ext in _possible_extensions}

    if extension_name not in extensions_dict:
        if extension_name in _builtin_extensions:
            module = _builtin_extensions[extension_name]
            if auto_import:
                _ = importlib.import_module(module)
                extensions_dict = {ext.extension_name: ext for ext in _possible_extensions}
            else:
                raise ValueError(
                    f"Extension '{extension_name}' is not registered, please import related module before use: 'import {module}'"
                )
        else:
            warnings.warn(
                f"Extension '{extension_name}' is unknown. Maybe this is an external extension, a typo or was computed by a different version of SpikeInterface."
            )
            return None

    ext_class = extensions_dict[extension_name]
    return ext_class


def get_available_analyzer_extensions():
    """
    Get all extensions that can be computed by the analyzer.
    """
    return list(_builtin_extensions.keys())


def get_default_analyzer_extension_params(extension_name: str):
    """
    Get the default params for an extension.

    Parameters
    ----------
    extension_name : str
        The extension name

    Returns
    -------
    default_params : dict
        The default parameters for the extension
    """
    import inspect

    extension_class = get_extension_class(extension_name)

    sig = inspect.signature(extension_class._set_params)
    default_params = {
        k: v.default for k, v in sig.parameters.items() if k != "self" and v.default != inspect.Parameter.empty
    }

    return default_params


class AnalyzerExtension:
    """
    This the base class to extend the SortingAnalyzer.
    It can handle persistency to disk for any computations related to:

    For instance:
      * waveforms
      * principal components
      * spike amplitudes
      * quality metrics

    Possible extension can be registered on-the-fly at import time with register_result_extension() mechanism.
    It also enables any custom computation on top of the SortingAnalyzer to be implemented by the user.

    An extension needs to inherit from this class and implement some attributes and abstract methods:

      * extension_name
      * depend_on
      * need_recording
      * use_nodepipeline
      * nodepipeline_variables only if use_nodepipeline=True
      * need_job_kwargs
      * _set_params()
      * _run()
      * _select_units_extension_data()
      * _select_channels_extension_data()
      * _merge_extension_data()
      * _split_extension_data()
      * _get_data()

    The subclass must also set an `extension_name` class attribute which is not None by default.

    The subclass must also hanle an attribute `data` which is a dict contain the results after the `run()`.

    All AnalyzerExtension will have a function associate for instance (this use the function_factory):
    compute_unit_location(sorting_analyzer, ...) will be equivalent to sorting_analyzer.compute("unit_location", ...)


    """

    extension_name = None
    depend_on = []
    need_recording = False
    use_nodepipeline = False
    nodepipeline_variables = None
    need_job_kwargs = False
    need_backward_compatibility_on_load = False

    def __init__(self, sorting_analyzer):
        self._sorting_analyzer = weakref.ref(sorting_analyzer)

        self.params = None
        self.run_info = self._default_run_info_dict()
        self.data = dict()

        # Flag to notify the run if it can save directly to disk
        self._save_to_disk = False

    def __del__(self):
        # Best-effort: __del__ must never raise.  _close_memmaps is safe to call here.
        self._close_memmaps()

    def _close_memmaps(self):
        """
        Close any open np.memmap handles held by this extension's data and null out the entries.

        Closing the mmap handle releases the OS file lock; nulling the data dict entry drops the
        numpy array view so the mapped memory is unmapped.  Both steps are required on Windows to
        fully release the file before it can be deleted or overwritten.

        Safe to call from ``__del__`` (never raises, accesses ``data`` via ``__dict__`` so it
        works even when the object is being garbage-collected).  Non-memmap entries (e.g. a
        DataFrame) are left untouched.
        """
        data = self.__dict__.get("data", None)
        if not data:
            return
        for key, value in list(data.items()):
            if not isinstance(value, np.memmap):
                continue
            mmap = getattr(value, "_mmap", None)
            if mmap is not None:
                try:
                    mmap.close()
                except Exception:
                    pass
            try:
                data[key] = None
            except Exception:
                pass

    def _default_run_info_dict(self):
        return dict(run_completed=False, runtime_s=None)

    #######
    # This 3 methods must be implemented in the subclass!!!
    # See DummyAnalyzerExtension in test_sortinganalyzer.py as a simple example
    def _run(self, **kwargs):
        # must be implemented in subclass
        # must populate the self.data dictionary
        raise NotImplementedError

    def _set_params(self, **params):
        # must be implemented in subclass
        # must return a cleaned version of params dict
        raise NotImplementedError

    def _select_units_extension_data(self, unit_ids):
        # must be implemented in subclass
        raise NotImplementedError

    def _merge_extension_data(
        self, merge_unit_groups, new_unit_ids, new_sorting_analyzer, keep_mask, verbose=False, **job_kwargs
    ):
        # must be implemented in subclass
        raise NotImplementedError

    def _frame_slice_extension_data(self, start_frame, end_frame, **job_kwargs):
        # must be implemented in subclass
        raise NotImplementedError

    def _split_extension_data(self, split_units, new_unit_ids, new_sorting_analyzer, verbose=False, **job_kwargs):
        # must be implemented in subclass
        raise NotImplementedError

    def _select_channels_extension_data(self, channel_ids):
        return self.data

    def _get_pipeline_nodes(self):
        # must be implemented in subclass only if use_nodepipeline=True
        raise NotImplementedError

    def _get_data(self):
        # must be implemented in subclass
        raise NotImplementedError

    def _handle_backward_compatibility_on_load(self):
        # must be implemented in subclass only if need_backward_compatibility_on_load=True
        raise NotImplementedError

    @classmethod
    def function_factory(cls):
        # make equivalent
        # comptute_unit_location(sorting_analyzer, ...) <> sorting_analyzer.compute("unit_location", ...)
        # this also make backcompatibility
        # comptute_unit_location(we, ...)

        class FuncWrapper:
            def __init__(self, extension_name):
                self.extension_name = extension_name

            def __call__(self, sorting_analyzer, load_if_exists=None, *args, **kwargs):
                from .waveforms_extractor_backwards_compatibility import MockWaveformExtractor

                if isinstance(sorting_analyzer, MockWaveformExtractor):
                    # backward compatibility with WaveformsExtractor
                    sorting_analyzer = sorting_analyzer.sorting_analyzer

                if not isinstance(sorting_analyzer, SortingAnalyzer):
                    raise ValueError(f"compute_{self.extension_name}() needs a SortingAnalyzer instance")

                if load_if_exists is not None:
                    # backward compatibility with "load_if_exists"
                    warnings.warn(
                        f"compute_{cls.extension_name}(..., load_if_exists=True/False) is kept for backward compatibility but should not be used anymore"
                    )
                    assert isinstance(load_if_exists, bool)
                    if load_if_exists:
                        ext = sorting_analyzer.get_extension(self.extension_name)
                        return ext

                ext = sorting_analyzer.compute(cls.extension_name, *args, **kwargs)
                return ext.get_data()

        func = FuncWrapper(cls.extension_name)
        func.__doc__ = cls.__doc__
        return func

    @property
    def sorting_analyzer(self):
        # Important : to avoid the SortingAnalyzer referencing a AnalyzerExtension
        # and AnalyzerExtension referencing a SortingAnalyzer we need a weakref.
        # Otherwise the garbage collector is not working properly.
        # and so the SortingAnalyzer + its recording are still alive even after deleting explicitly
        # the SortingAnalyzer which makes it impossible to delete the folder when using memmap.
        sorting_analyzer = self._sorting_analyzer()
        if sorting_analyzer is None:
            raise ValueError(f"The extension {self.extension_name} has lost its SortingAnalyzer")
        return sorting_analyzer

    # some attribuites come from sorting_analyzer
    @property
    def format(self):
        return self.sorting_analyzer.format

    @property
    def sparsity(self):
        return self.sorting_analyzer.sparsity

    @property
    def folder(self):
        return self.sorting_analyzer.folder

    def _get_binary_extension_folder(self):
        extension_folder = self.folder / "extensions" / self.extension_name
        return extension_folder

    def _get_zarr_extension_group(self, mode="r+"):
        zarr_root = self.sorting_analyzer._get_zarr_root(mode=mode)
        extension_group = zarr_root["extensions"][self.extension_name]
        return extension_group

    @classmethod
    def load(cls, sorting_analyzer, lazy=False):
        ext = cls(sorting_analyzer)
        ext.load_params()
        ext.load_run_info()
        if ext.run_info is not None:
            if ext.run_info["run_completed"]:
                ext.load_data(lazy=lazy)
                if cls.need_backward_compatibility_on_load:
                    ext._handle_backward_compatibility_on_load()
                if len(ext.data) > 0:
                    return ext
        else:
            # this is for back-compatibility of old analyzers
            ext.load_data(lazy=lazy)
            if cls.need_backward_compatibility_on_load:
                ext._handle_backward_compatibility_on_load()
            if len(ext.data) > 0:
                return ext
        # If extension run not completed, or data has gone missing,
        # return None to indicate that the extension should be (re)computed.
        return None

    @classmethod
    def get_required_dependencies(cls, **params):
        """
        Return required parent extensions that the extension
        depends on. By default, retuired extensions are the ones in the
        ``cls.depend_on`` attribute and optional extensions are an empty list.
        The behavior can be overridden in sub-classes.

        Returns
        -------
        list
            A list of extension names that this extension depends on.
        """
        return cls.depend_on

    @classmethod
    def get_optional_dependencies(cls, **params):
        """
        Return optional parent extensions that the extension
        depends on. By default, optional extensions are an empty list.
        The behavior can be overridden in sub-classes.

        Returns
        -------
        list
            A list of extension names that this extension optionally depends on.
        """
        return []

    @classmethod
    def get_any_dependencies(cls, **params):
        """
        Return all parent extensions that the extension depends on.
        Dependencies with "|" operator are flattened.

        Returns
        -------
        list
            A list of extension names that this extension depends on.
        """
        required = cls.get_required_dependencies(**params)
        optional = cls.get_optional_dependencies(**params)
        # flatten dependencies with "|"
        all_dependencies = required + optional
        all_dependencies = list(chain.from_iterable([dep.split("|") for dep in all_dependencies]))
        return all_dependencies

    @classmethod
    def get_default_params(cls):
        """
        Get the default params for the extension.

        Returns
        -------
        default_params : dict
            The default parameters for the extension.
        """
        return get_default_analyzer_extension_params(cls.extension_name)

    def load_run_info(self):
        run_info = None
        if self.format == "binary_folder":
            extension_folder = self._get_binary_extension_folder()
            run_info_file = extension_folder / "run_info.json"
            if run_info_file.is_file():
                with open(str(run_info_file), "r") as f:
                    run_info = json.load(f)

        elif self.format == "zarr":
            extension_group = self._get_zarr_extension_group(mode="r")
            run_info = extension_group.attrs.get("run_info", None)

        if run_info is None:
            warnings.warn(f"Found no run_info file for {self.extension_name}, extension should be re-computed.")
        self.run_info = run_info

    def load_params(self):
        if self.format == "binary_folder":
            extension_folder = self._get_binary_extension_folder()
            params_file = extension_folder / "params.json"
            assert params_file.is_file(), f"No params file in extension {self.extension_name} folder"
            with open(str(params_file), "r") as f:
                params = json.load(f)

        elif self.format == "zarr":
            extension_group = self._get_zarr_extension_group(mode="r")
            assert "params" in extension_group.attrs, f"No params file in extension {self.extension_name} folder"
            params = extension_group.attrs["params"]

        self.params = params

    def load_data(self, lazy=False):
        ext_data = None
        if self.format == "binary_folder":
            extension_folder = self._get_binary_extension_folder()
            for ext_data_file in extension_folder.iterdir():
                # patch for https://github.com/SpikeInterface/spikeinterface/issues/3041
                # maybe add a check for version number from the info.json during loading only
                if (
                    ext_data_file.name == "params.json"
                    or ext_data_file.name == "info.json"
                    or ext_data_file.name == "run_info.json"
                    or str(ext_data_file.name).startswith("._")  # ignore AppleDouble format files
                ):
                    continue
                ext_data_name = ext_data_file.stem
                if ext_data_file.suffix == ".json":
                    with ext_data_file.open("r") as f:
                        ext_data = json.load(f)
                elif ext_data_file.suffix == ".npy":
                    # The lazy loading of an extension is complicated because if we compute again
                    # and have a link to the old buffer on windows then it fails.
                    # So, by default, we use full loading, but lazy can be requested on demand.
                    if lazy:
                        ext_data = np.load(ext_data_file, mmap_mode="r")
                    else:
                        ext_data = np.load(ext_data_file)
                elif ext_data_file.suffix == ".csv":
                    import pandas as pd

                    ext_data = pd.read_csv(ext_data_file, index_col=0)
                    # we need to cast the index to the unit id dtype (int or str)
                    unit_ids = self.sorting_analyzer.unit_ids
                    if ext_data.shape[0] == unit_ids.size:
                        # we force dtype to be the same as unit_ids
                        if ext_data.index.dtype != unit_ids.dtype:
                            ext_data.index = ext_data.index.astype(unit_ids.dtype)

                elif ext_data_file.suffix == ".pkl":
                    with ext_data_file.open("rb") as f:
                        ext_data = pickle.load(f)
                else:
                    continue
                self.set_data(ext_data_name, ext_data)
        elif self.format == "zarr":
            extension_group = self._get_zarr_extension_group(mode="r")
            for ext_data_name, ext_data_ in iterate_zarr_group(extension_group):
                if "encoding" in ext_data_.attrs:
                    if lazy and ext_data_.attrs["encoding"] == "pickle":
                        continue
                    ext_data = read_encoded_array(ext_data_)
                elif "dict" in ext_data_.attrs:
                    # legacy json object array (spikeinterface<=0.105)
                    ext_data = read_encoded_array(ext_data_)
                elif "dataframe" in ext_data_.attrs:
                    import pandas as pd

                    index = ext_data_["index"]
                    ext_data = pd.DataFrame(index=index)
                    for col, col_data in iterate_zarr_group(ext_data_):
                        if col != "index":
                            ext_data.loc[:, col] = col_data[:]
                    ext_data = ext_data.convert_dtypes()
                elif "object" in ext_data_.attrs:
                    # legacy pickle object array (spikeinterface<=0.105)
                    if lazy:
                        continue
                    ext_data = read_encoded_array(ext_data_)
                else:
                    ext_data = ext_data_ if lazy else np.array(ext_data_[:])
                self.set_data(ext_data_name, ext_data)

        if len(self.data) == 0:
            warnings.warn(f"Found no data for {self.extension_name}, extension should be re-computed.")

    def copy(self, new_sorting_analyzer, unit_ids=None, channel_ids=None):
        """
        Copy the extension to a new sorting analyzer, optionally selecting a subset of units and channels.
        Only unit_ids or channel_ids can be specified, not both.

        Parameters
        ----------
        new_sorting_analyzer : SortingAnalyzer
            The new sorting analyzer to copy the extension to.
        unit_ids : list, optional
            List of unit IDs to sub-select data for. If None, all units are copied.
        channel_ids : list, optional
            List of channel IDs to sub-select data for. If None, all channels are copied.

        Returns
        -------
        new_extension : Extension
            The copied extension.
        """
        if unit_ids is not None and channel_ids is not None:
            raise ValueError("Cannot select both unit_ids and channel_ids when copying an extension.")
        new_extension = self.__class__(new_sorting_analyzer)
        new_extension.params = self.params.copy()
        if unit_ids is not None:
            new_extension.data = self._select_units_extension_data(unit_ids)
        elif channel_ids is not None:
            new_extension.data = self._select_channels_extension_data(channel_ids)
        else:
            new_extension.data = self.data
        new_extension.run_info = copy(self.run_info)
        new_extension.save()
        return new_extension

    def merge(
        self,
        new_sorting_analyzer,
        merge_unit_groups,
        new_unit_ids,
        keep_mask=None,
        verbose=False,
        **job_kwargs,
    ):
        new_extension = self.__class__(new_sorting_analyzer)
        new_extension.params = self.params.copy()
        new_extension.data = self._merge_extension_data(
            merge_unit_groups, new_unit_ids, new_sorting_analyzer, keep_mask, verbose=verbose, **job_kwargs
        )
        new_extension.run_info = copy(self.run_info)
        new_extension.save()
        return new_extension

    def frame_slice(
        self,
        new_sorting_analyzer,
        start_frame,
        end_frame,
        **job_kwargs,
    ):
        new_extension = self.__class__(new_sorting_analyzer)
        new_extension.params = self.params.copy()
        new_extension.data = self._frame_slice_extension_data(start_frame, end_frame, **job_kwargs)
        new_extension.run_info = copy(self.run_info)
        new_extension.save()
        return new_extension

    def split(
        self,
        new_sorting_analyzer,
        split_units,
        new_unit_ids,
        verbose=False,
        **job_kwargs,
    ):
        new_extension = self.__class__(new_sorting_analyzer)
        new_extension.params = self.params.copy()
        new_extension.data = self._split_extension_data(
            split_units, new_unit_ids, new_sorting_analyzer, verbose=verbose, **job_kwargs
        )
        new_extension.run_info = copy(self.run_info)
        new_extension.save()
        return new_extension

    def run(self, save=True, **kwargs):
        save_to_disk = save and not self.sorting_analyzer.is_read_only()
        if save_to_disk:
            # NB: this call to _save_params() also resets the folder or zarr group
            self._save_params()
            self._save_importing_provenance()

        # let _run() know whether it may gather results directly to the final on-disk location.
        # This is only valid when we actually save to a disk format (the folder/group has just
        # been reset above). Otherwise _run() must gather in memory.
        self._save_to_disk = save_to_disk

        t_start = perf_counter()
        self._run(**kwargs)
        t_end = perf_counter()
        self.run_info["runtime_s"] = t_end - t_start
        self.run_info["run_completed"] = True

        if save_to_disk:
            self._save_run_info()
            self._save_data()
            if self.format == "zarr":
                zarr.consolidate_metadata(self.sorting_analyzer._get_zarr_root(mode="r+").store)

    def save(self):
        self._reset_extension_folder()
        self._save_params()
        self._save_importing_provenance()
        self._save_run_info()
        self._save_data()

        if self.format == "zarr":
            zarr.consolidate_metadata(self.sorting_analyzer._get_zarr_root(mode="r+").store)

    def _save_data(self):
        if self.format == "memory":
            return

        if self.sorting_analyzer.is_read_only():
            raise ValueError(f"The SortingAnalyzer is read-only saving extension {self.extension_name} is not possible")

        try:
            # pandas is a weak dependency for spikeinterface.core
            import pandas as pd

            HAS_PANDAS = True
        except Exception:
            HAS_PANDAS = False

        if self.format == "binary_folder":
            extension_folder = self._get_binary_extension_folder()
            for ext_data_name, ext_data in self.data.items():
                if isinstance(ext_data, dict):
                    ext_data_ = check_json(ext_data)
                    with (extension_folder / f"{ext_data_name}.json").open("w") as f:
                        json.dump(ext_data_, f)
                elif isinstance(ext_data, np.ndarray):
                    data_file = extension_folder / f"{ext_data_name}.npy"
                    if isinstance(ext_data, np.memmap) and data_file.is_file():
                        # important some SortingAnalyzer like ComputeWaveforms already run the computation with memmap
                        # so no need to save theses array
                        pass
                    else:
                        np.save(data_file, ext_data)
                elif HAS_PANDAS and isinstance(ext_data, pd.DataFrame):
                    ext_data.to_csv(extension_folder / f"{ext_data_name}.csv", index=True)
                else:
                    try:
                        with (extension_folder / f"{ext_data_name}.pkl").open("wb") as f:
                            pickle.dump(ext_data, f)
                    except Exception:
                        raise Exception(f"Could not save {ext_data_name} as extension data")
        elif self.format == "zarr":
            saving_options = self.sorting_analyzer._backend_options.get("saving_options", {})
            extension_group = self._get_zarr_extension_group(mode="r+")

            # if compression is not externally given, we use the default
            if "compressors" not in saving_options and "compressor" not in saving_options:
                saving_options["compressors"] = get_default_zarr_compressor()
            if "compressor" in saving_options:
                saving_options["compressors"] = [saving_options["compressor"]]
                del saving_options["compressor"]

            for ext_data_name, ext_data in self.data.items():
                if isinstance(ext_data, zarr.Array):
                    # the data was gathered directly into the extension group (e.g. by the node
                    # pipeline), so it is already in its final location : nothing to copy
                    continue
                if ext_data_name in extension_group:
                    del extension_group[ext_data_name]
                if isinstance(ext_data, (dict, list)):
                    write_json_array(
                        extension_group, ext_data_name, check_json(ext_data), compressors=saving_options["compressors"]
                    )
                elif isinstance(ext_data, np.ndarray):
                    # only save the array if the dataset does not already exist, since it is created directly
                    # by the run_node_pipeline() function in the case of nodepipeline extensions
                    if ext_data_name not in extension_group:
                        extension_group.create_array(name=ext_data_name, data=ext_data, **saving_options)
                elif HAS_PANDAS and isinstance(ext_data, pd.DataFrame):
                    df_group = extension_group.create_group(ext_data_name)
                    # first we save the index
                    indices = ext_data.index.to_numpy()
                    if indices.dtype.kind == "O":
                        indices = indices.astype(str)
                    df_group.create_array(name="index", data=indices)
                    for col in ext_data.columns:
                        col_data = ext_data[col].to_numpy()
                        if col_data.dtype.kind == "O":
                            col_data = col_data.astype(str)
                        df_group.create_array(name=col, data=col_data)
                    df_group.attrs["dataframe"] = True
                else:
                    # any object
                    try:
                        write_pickle_array(
                            extension_group, ext_data_name, ext_data, compressors=saving_options["compressors"]
                        )
                    except Exception:
                        raise Exception(f"Could not save {ext_data_name} as extension data")

    def _reset_extension_folder(self):
        """
        Delete the extension in a folder (binary or zarr) and create an empty one.
        """
        if self.format == "binary_folder":
            # Close any open memmap file handles on a previously registered extension of the same
            # name so that shutil.rmtree below can delete the folder on Windows.  The extension
            # stays in self.sorting_analyzer.extensions and any non-memmap data (e.g. a DataFrame
            # of previously computed metrics) remains in its data dict so the new computation can
            # read it back.  Nulling the memmap entries is safe: the files are about to be deleted
            # so those arrays would be unreadable regardless.
            old_extension = self.sorting_analyzer.extensions.get(self.extension_name, None)
            if old_extension is not None and old_extension is not self:
                old_extension._close_memmaps()

            extension_folder = self._get_binary_extension_folder()
            if extension_folder.is_dir():
                shutil.rmtree(extension_folder)
            extension_folder.mkdir(exist_ok=False, parents=True)

        elif self.format == "zarr":
            zarr_root = self.sorting_analyzer._get_zarr_root(mode="r+")
            _ = zarr_root["extensions"].create_group(self.extension_name, overwrite=True)
            zarr.consolidate_metadata(zarr_root.store)

    def _delete_extension_folder(self):
        """
        Delete the extension in a folder (binary or zarr).
        """
        self.sorting_analyzer._delete_extension_storage(self.extension_name)

    def _remove_dependent_data(self, deleted_parents) -> bool:
        """
        Called when parent extensions are recomputed. Subclasses can override this to drop only the
        data depending on ``deleted_parents`` and keep the rest.

        Parameters
        ----------
        deleted_parents : set[str]
            Names of the recomputed/deleted extensions.

        Returns
        -------
        kept : bool
            True if the extension was kept (possibly pruned), False if it must be deleted.
        """
        return False

    def delete(self):
        """
        Delete the extension from the folder or zarr and reset it.
        """
        # close any memmap handles onto these files first (e.g. from a lazy load) so the
        # folder/files can actually be removed
        self._close_memmaps()
        if not self.sorting_analyzer.is_read_only():
            self._delete_extension_folder()
        self.params = None
        self.run_info = self._default_run_info_dict()
        self.data = dict()

    def reset(self):
        """
        Reset the extension.
        Delete the sub folder and create a new empty one.
        """
        self._reset_extension_folder()
        self.params = None
        self.run_info = self._default_run_info_dict()
        self.data = dict()

    def set_params(self, save=True, **params):
        """
        Set parameters for the extension and
        make it persistent in json.
        """
        # this ensure data is also deleted and corresponds to params
        # this also ensure the group is created
        if save:
            # if a previous instance of this extension is still registered (e.g. loaded lazily),
            # close any memmap handles it holds before we delete/overwrite its on-disk files
            old_extension = self.sorting_analyzer.extensions.get(self.extension_name)
            if old_extension is not None and old_extension is not self:
                old_extension._close_memmaps()
            self._reset_extension_folder()

        params = self._set_params(**params)
        self.params = params

        if self.sorting_analyzer.is_read_only():
            return

        if save:
            self._save_params()
            self._save_importing_provenance()

    def _save_params(self):
        params_to_save = self.params.copy()

        # TODO make sparsity local Result specific
        # if "sparsity" in params_to_save and params_to_save["sparsity"] is not None:
        #     assert isinstance(
        #         params_to_save["sparsity"], ChannelSparsity
        #     ), "'sparsity' parameter must be a ChannelSparsity object!"
        #     params_to_save["sparsity"] = params_to_save["sparsity"].to_dict()

        if self.format == "binary_folder":
            extension_folder = self._get_binary_extension_folder()
            extension_folder.mkdir(exist_ok=True, parents=True)
            param_file = extension_folder / "params.json"
            param_file.write_text(json.dumps(check_json(params_to_save), indent=4), encoding="utf8")
        elif self.format == "zarr":
            extension_group = self._get_zarr_extension_group(mode="r+")
            extension_group.attrs["params"] = check_json(params_to_save)

    def _save_importing_provenance(self):
        # this saves the class info, this is not uselful at the moment but could be useful in future
        # if some class changes the data model and if we need to make backwards compatibility
        # we have the same machanism in base.py for recording and sorting

        info = retrieve_importing_provenance(self.__class__)
        if self.format == "binary_folder":
            extension_folder = self._get_binary_extension_folder()
            extension_folder.mkdir(exist_ok=True, parents=True)
            info_file = extension_folder / "info.json"
            info_file.write_text(json.dumps(info, indent=4), encoding="utf8")
        elif self.format == "zarr":
            extension_group = self._get_zarr_extension_group(mode="r+")
            extension_group.attrs["info"] = info

    def _save_run_info(self):
        if self.run_info is not None:
            run_info = self.run_info.copy()

            if self.format == "binary_folder":
                extension_folder = self._get_binary_extension_folder()
                run_info_file = extension_folder / "run_info.json"
                run_info_file.write_text(json.dumps(run_info, indent=4), encoding="utf8")
            elif self.format == "zarr":
                extension_group = self._get_zarr_extension_group(mode="r+")
                extension_group.attrs["run_info"] = run_info

    def get_pipeline_nodes(self):
        assert self.use_nodepipeline, (
            "AnalyzerExtension.get_pipeline_nodes() must be called only when use_nodepipeline=True"
        )
        return self._get_pipeline_nodes()

    def get_data(self, *args, **kwargs):
        if self.run_info is not None:
            assert self.run_info["run_completed"], (
                f"You must run the extension {self.extension_name} before retrieving data"
            )
        assert len(self.data) > 0, "Extension has been run but no data found."
        return self._get_data(*args, **kwargs)

    def set_data(self, ext_data_name, ext_data):
        self.data[ext_data_name] = ext_data


# this is a hardcoded list to to improve error message and auto_import mechanism
# this is important because extension are registered when the submodule is imported
_builtin_extensions = {
    # from core
    "random_spikes": "spikeinterface.core",
    "waveforms": "spikeinterface.core",
    "templates": "spikeinterface.core",
    # "fast_templates": "spikeinterface.core",
    "noise_levels": "spikeinterface.core",
    # from postprocessing
    "amplitude_scalings": "spikeinterface.postprocessing",
    "correlograms": "spikeinterface.postprocessing",
    "auto_correlograms": "spikeinterface.postprocessing",
    "isi_histograms": "spikeinterface.postprocessing",
    "principal_components": "spikeinterface.postprocessing",
    "spike_amplitudes": "spikeinterface.postprocessing",
    "spike_locations": "spikeinterface.postprocessing",
    "template_similarity": "spikeinterface.postprocessing",
    "unit_locations": "spikeinterface.postprocessing",
    "valid_unit_periods": "spikeinterface.postprocessing",
    # from metrics
    "quality_metrics": "spikeinterface.metrics",
    "template_metrics": "spikeinterface.metrics",
    "spiketrain_metrics": "spikeinterface.metrics",
}
