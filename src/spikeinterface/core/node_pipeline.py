from typing import Type, Literal
import struct
import warnings

from pathlib import Path

import numpy as np
import zarr

from spikeinterface.core.base import base_peak_dtype, spike_peak_dtype
from spikeinterface.core.time_series import TimeSeries
from spikeinterface.core import BaseRecording, get_chunk_with_margin
from spikeinterface.core.job_tools import TimeSeriesChunkExecutor, fix_job_kwargs
from spikeinterface.core import get_channel_distances
from spikeinterface.core.core_tools import ms_to_samples, samples_to_ms

# Ignore Zarr consolidated metadata warning
warnings.filterwarnings(
    "ignore",
    message="Consolidated metadata is currently not part",
    category=UserWarning,
)

compressors_type = (
    zarr.abc.codec.BytesBytesCodec
    | zarr.abc.codec.ArrayBytesCodec
    | list[zarr.abc.codec.BytesBytesCodec | zarr.abc.codec.ArrayBytesCodec]
    | str
    | None
)
filters_type = zarr.abc.codec.ArrayArrayCodec | list[zarr.abc.codec.ArrayArrayCodec] | None


class PipelineNode:
    # If False (general case) then compute(traces_chunk, *node_input_args)
    # If True then compute(traces_chunk, start_frame, end_frame, segment_index, max_margin, *node_input_args)
    name = None
    _compute_has_extended_signature = False

    def __init__(
        self,
        time_series: TimeSeries,
        return_output: bool | tuple[bool] = True,
        parents: list[Type["PipelineNode"]] | None = None,
    ):
        """
        This is a generic object that will make some computation on peaks given a buffer of traces.
        Typically used for exctrating features (amplitudes, localization, ...)

        A Node can optionally connect to other nodes with the parents and receive inputs from them.

        Parameters
        ----------
        time_series : TimeSeries
            The time_series object.
        return_output : bool or tuple[bool], default: True
            Whether or not the output of the node is returned by the pipeline.
            When a Node have several toutputs then this can be a tuple of bool
        parents : list[PipelineNode] | None, default: None
            Pass parents nodes to perform a previous computation.
        """

        self.time_series = time_series
        self.return_output = return_output
        if isinstance(parents, str):
            # only one parents is allowed
            parents = [parents]
        self.parents = parents

        self._kwargs = dict(
            time_series=time_series,
            return_output=return_output,
            parents=parents,
        )

    def get_margin(self):
        # can optionally be overwritten
        return 0

    def get_dtype(self):
        raise NotImplementedError

    def compute(self, chunk, start_frame, end_frame, segment_index, max_margin, *args):
        raise NotImplementedError


# nodes graph must have a PeakSource (PeakDetector or PeakRetriever or SpikeRetriever)
# as first element they play the same role in pipeline : give some peaks (and eventually more)


class PeakSource(PipelineNode):
    # this is an important hack : this force a node.compute() before the machininery is started
    # this trigger eventually some numba jit compilation and avoid compilation racing
    # between processes or threads
    need_first_call_before_pipeline = False

    def get_margin(self):
        raise NotImplementedError

    def get_dtype(self):
        return base_peak_dtype

    def get_peak_slice(
        self,
        segment_index,
        start_frame,
        end_frame,
    ):
        # not needed for PeakDetector
        raise NotImplementedError

    def _first_call_before_pipeline(self):
        # see need_first_call_before_pipeline = True
        margin = self.get_margin()
        traces = self.recording.get_traces(start_frame=0, end_frame=margin * 2 + 1, segment_index=0)
        self.compute(traces, margin, margin + 1, 0, margin)


# this is used in sorting components
class PeakDetector(PeakSource):
    # base class for peak detector or template matching
    pass


class PeakRetriever(PeakSource):
    def __init__(self, recording, peaks):
        PipelineNode.__init__(self, recording, return_output=False)

        self._peaks = peaks

        # precompute segment slice
        if recording.get_num_segments() > 1:
            self.segment_slices = []
            for segment_index in range(recording.get_num_segments()):
                i0, i1 = np.searchsorted(peaks["segment_index"], [segment_index, segment_index + 1])
                self.segment_slices.append(slice(i0, i1))
        else:
            self.segment_slices = None

        self._kwargs.update(dict(peaks=peaks))

    def get_margin(self):
        return 0

    def get_dtype(self):
        return base_peak_dtype

    def get_num_peaks(self):
        return self._peaks.size

    def get_peak_slice(self, segment_index, start_frame, end_frame, max_margin):
        if self.segment_slices is not None:
            sl = self.segment_slices[segment_index]
            peaks_in_segment = self._peaks[sl]
        else:
            peaks_in_segment = self._peaks
        i0, i1 = np.searchsorted(peaks_in_segment["sample_index"], [start_frame, end_frame])
        return i0, i1

    def compute(self, traces, start_frame, end_frame, segment_index, max_margin, peak_slice):
        # get local peaks
        if self.segment_slices is not None:
            sl = self.segment_slices[segment_index]
            peaks_in_segment = self._peaks[sl]
        else:
            peaks_in_segment = self._peaks

        # i0, i1 = np.searchsorted(peaks_in_segment["sample_index"], [start_frame, end_frame])
        i0, i1 = peak_slice
        local_peaks = peaks_in_segment[i0:i1]

        # make sample index local to traces
        local_peaks = local_peaks.copy()
        local_peaks["sample_index"] -= start_frame - max_margin

        return (local_peaks,)


class SpikeRetriever(PeakSource):
    """
    This class is useful to inject a sorting object in the node pipepline mechanism.
    It allows to compute some post-processing steps with the same machinery used for sorting components.
    This is used by:
      * compute_spike_locations()
      * compute_amplitude_scalings()
      * compute_spike_amplitudes()
      * compute_principal_components()

    Parameters
    ----------

    sorting : BaseSorting
        The sorting object.
    recording : BaseRecording
        The recording object.
    channel_from_template : bool, default: True
        If True, then the channel_index is taken from the sorting object.
        If False, the max channel is computed for each spike given a radius around the template max channel.
    extremum_channel_inds : dict of int | None, default: None
        Deprecated, sorting.get_property("main_channel_id") is used instead.
    radius_um : float, default: 50
        The radius to find the real max channel.
        Used only when channel_from_template=False
    peak_sign : "neg" | "pos" | "both", default: "neg"
        Peak sign to find the max channel.
        Used only when channel_from_template=False
    include_spikes_in_margin : bool, default False
        If not None then spikes in margin are added and an extra filed in dtype is added
    """

    def __init__(
        self,
        sorting,
        recording,
        channel_from_template=True,
        extremum_channel_inds=None,
        radius_um=50,
        peak_sign="neg",
        include_spikes_in_margin=False,
    ):
        PipelineNode.__init__(self, recording, return_output=False)

        self.channel_from_template = channel_from_template

        if extremum_channel_inds is not None:
            warnings.warn(
                "`extremum_channel_inds` has been deprecated. The SpikeRetriever will now use `main_channel_ids` "
                "from the given sorting. This will be removed in 0.106.0",
                category=FutureWarning,
                stacklevel=2,
            )
        self._dtype = spike_peak_dtype

        self.include_spikes_in_margin = include_spikes_in_margin
        if include_spikes_in_margin:
            self._dtype = spike_peak_dtype + [("in_margin", "bool")]

        main_channel_ids = sorting.get_property("main_channel_id")
        assert main_channel_ids is not None, "SpikeRetriever needs the sorting to have `main_channel_id`s."
        self.main_channel_indices = recording.ids_to_indices(main_channel_ids)
        self.spike_vector, segment_slices = sorting.to_spike_vector(return_slices=True)
        self.sorting = sorting
        self._peaks = None

        # get_peak_slice() returns positions relative to the segment start
        if sorting.get_num_segments() == 1:
            self.segment_slices = None
        else:
            self.segment_slices = [slice(int(s0), int(s1)) for s0, s1 in segment_slices]

        # build any lazy search index now, in the parent, so forked workers inherit it
        # instead of each building its own
        sorting.search_cached_spikes_sorted([0], segment_index=0)

        if not channel_from_template:
            channel_distance = get_channel_distances(recording)
            self.neighbours_mask = channel_distance <= radius_um
            self.peak_sign = peak_sign

        self._kwargs.update(
            dict(
                sorting=sorting,
                channel_from_template=channel_from_template,
                extremum_channel_inds=extremum_channel_inds,
                radius_um=radius_um,
                peak_sign=peak_sign,
                include_spikes_in_margin=include_spikes_in_margin,
            )
        )

    def get_margin(self):
        return 0

    def get_dtype(self):
        return self._dtype

    def get_num_peaks(self):
        return self.spike_vector.size

    def get_peak_slice(self, segment_index, start_frame, end_frame, max_margin):
        if self.include_spikes_in_margin:
            indices = [start_frame - max_margin, end_frame + max_margin]
        else:
            indices = [start_frame, end_frame]
        return self.sorting.search_cached_spikes_sorted(
            indices=indices,
            segment_index=segment_index,
        )

    def compute(self, traces, start_frame, end_frame, segment_index, max_margin, peak_slice):
        # get local peaks
        i0, i1 = peak_slice
        if self.segment_slices is not None:
            s0 = self.segment_slices[segment_index].start
            spikes = self.spike_vector[s0 + i0 : s0 + i1]
        else:
            spikes = self.spike_vector[i0:i1]

        local_peaks = np.zeros(spikes.size, dtype=self._dtype)
        local_peaks["sample_index"] = spikes["sample_index"]
        local_peaks["channel_index"] = self.main_channel_indices[spikes["unit_index"]]
        local_peaks["amplitude"] = 0.0
        local_peaks["segment_index"] = spikes["segment_index"]
        local_peaks["unit_index"] = spikes["unit_index"]

        # make sample index local to traces
        local_peaks["sample_index"] -= start_frame - max_margin

        # handle flag for margin
        if self.include_spikes_in_margin:
            local_peaks["in_margin"][:] = False
            mask = local_peaks["sample_index"] < max_margin
            local_peaks["in_margin"][mask] = True
            mask = local_peaks["sample_index"] >= traces.shape[0] - max_margin
            local_peaks["in_margin"][mask] = True

        if not self.channel_from_template:
            # handle channel spike per spike
            for i, peak in enumerate(local_peaks):
                chans = np.flatnonzero(self.neighbours_mask[peak["channel_index"]])
                sparse_wfs = traces[peak["sample_index"], chans]
                if self.peak_sign == "neg":
                    local_peaks[i]["channel_index"] = chans[np.argmin(sparse_wfs)]
                elif self.peak_sign == "pos":
                    local_peaks[i]["channel_index"] = chans[np.argmax(sparse_wfs)]
                elif self.peak_sign == "both":
                    local_peaks[i]["channel_index"] = chans[np.argmax(np.abs(sparse_wfs))]

        # handle amplitude
        for i, peak in enumerate(local_peaks):
            local_peaks["amplitude"][i] = traces[peak["sample_index"], peak["channel_index"]]

        return (local_peaks,)


def sorting_to_peaks(sorting, main_channel_indices, dtype=spike_peak_dtype):
    spikes = sorting.to_spike_vector()
    peaks = np.zeros(spikes.size, dtype=dtype)
    peaks["sample_index"] = spikes["sample_index"]
    peaks["channel_index"] = main_channel_indices[spikes["unit_index"]]
    peaks["amplitude"] = 0.0
    peaks["segment_index"] = spikes["segment_index"]
    peaks["unit_index"] = spikes["unit_index"]
    return peaks


class WaveformsNode(PipelineNode):
    """
    Base class for waveforms in a node pipeline.

    Nodes that output waveforms either extracting them from the traces
    (e.g., ExtractDenseWaveforms/ExtractSparseWaveforms)or modifying existing
    waveforms (e.g., Denoisers) need to inherit from this base class.
    """

    def __init__(
        self,
        recording: BaseRecording,
        ms_before: float | None = None,
        ms_after: float | None = None,
        nbefore: int | None = None,
        nafter: int | None = None,
        parents: list[PipelineNode] | None = None,
        return_output: bool = False,
    ):
        """
        Base class for waveform extractor. Contains logic to handle the temporal interval in which to extract the
        waveforms.

        Parameters
        ----------
        recording : BaseRecording
            The recording object.
        ms_before : float
            The number of milliseconds to include before the peak of the spike
        ms_after : float
            The number of milliseconds to include after the peak of the spike
        parents : list[PipelineNode] | None, default: None
            Pass parents nodes to perform a previous computation
        return_output : bool, default: False
            Whether or not the output of the node is returned by the pipeline
        """
        if ms_before is None and nbefore is None:
            raise ValueError("Either ms_before or nbefore must be provided.")
        if ms_after is None and nafter is None:
            raise ValueError("Either ms_after or nafter must be provided.")
        if ms_before is not None and nbefore is not None:
            raise ValueError("Only one of ms_before or nbefore should be provided.")
        if ms_after is not None and nafter is not None:
            raise ValueError("Only one of ms_after or nafter should be provided.")

        PipelineNode.__init__(self, recording, parents=parents, return_output=return_output)
        self.recording = recording
        sampling_frequency = recording.sampling_frequency
        if nbefore is not None:
            self.nbefore = nbefore
            self.ms_before = samples_to_ms(nbefore, sampling_frequency)
        else:
            self.ms_before = ms_before
            self.nbefore = ms_to_samples(ms_before, sampling_frequency)
        if nafter is not None:
            self.nafter = nafter
            self.ms_after = samples_to_ms(nafter, sampling_frequency)
        else:
            self.ms_after = ms_after
            self.nafter = ms_to_samples(ms_after, sampling_frequency)
        self.neighbours_mask = None
        self.sparse_waveforms = False

        self._kwargs.update(
            dict(
                ms_before=ms_before,
                ms_after=ms_after,
                nbefore=nbefore,
                nafter=nafter,
            )
        )


class ExtractDenseWaveforms(WaveformsNode):
    def __init__(
        self,
        recording: BaseRecording,
        ms_before: float | None = None,
        ms_after: float | None = None,
        nbefore: int | None = None,
        nafter: int | None = None,
        parents: list[PipelineNode] | None = None,
        return_output: bool = False,
    ):
        """
        Extract dense waveforms from a recording. This is the default waveform extractor which extracts the waveforms
        for further cmoputation on them.


        Parameters
        ----------
        recording : BaseRecording
            The recording object.
        ms_before : float | None
            The number of milliseconds to include before the peak of the spike
        ms_after : float | None
            The number of milliseconds to include after the peak of the spike
        nbefore : int | None, default: None
            The number of samples to include before the peak of the spike
        nafter : int | None, default: None
            The number of samples to include after the peak of the spike
        parents : list[PipelineNode] | None, default: None
            Pass parents nodes to perform a previous computation
        return_output : bool, default: False
            Whether or not the output of the node is returned by the pipeline

        """

        WaveformsNode.__init__(
            self,
            recording,
            parents=parents,
            ms_before=ms_before,
            ms_after=ms_after,
            nbefore=nbefore,
            nafter=nafter,
            return_output=return_output,
        )

    def get_margin(self):
        return max(self.nbefore, self.nafter)

    def compute(self, traces, peaks):
        waveforms = traces[peaks["sample_index"][:, None] + np.arange(-self.nbefore, self.nafter)]
        return waveforms


class ExtractSparseWaveforms(WaveformsNode):
    def __init__(
        self,
        recording: BaseRecording,
        ms_before: float | None = None,
        ms_after: float | None = None,
        nbefore: int | None = None,
        nafter: int | None = None,
        parents: list[PipelineNode] | None = None,
        return_output: bool = False,
        radius_um: float = 100.0,
        sparsity_mask: np.ndarray = None,
    ):
        """
        Extract sparse waveforms from a recording. The strategy in this specific node is to reshape the waveforms
        to eliminate their inactive channels. This is achieved by changing thei shape from
        (num_waveforms, num_time_samples, num_channels) to (num_waveforms, num_time_samples, max_num_active_channels).

        Where max_num_active_channels is the max number of active channels in the waveforms. This is done by selecting
        the max number of non-zeros entries in the sparsity neighbourhood mask.

        Note that not all waveforms will have the same number of active channels. Even in the reduced form some of
        the channels will be inactive and are filled with zeros.

        Parameters
        ----------
        recording : BaseRecording
            The recording object
        ms_before : float | None
            The number of milliseconds to include before the peak of the spike
        ms_after : float | None
            The number of milliseconds to include after the peak of the spike
        nbefore : int | None, default: None
            The number of samples to include before the peak of the spike
        nafter : int | None, default: None
            The number of samples to include after the peak of the spike
        parents : list[PipelineNode] | None, default: None
            Pass parents nodes to perform a previous computation
        return_output : bool, default: False
            Whether or not the output of the node is returned by the pipeline
        radius_um : float, default: 100.0
            The radius to determine the neighborhood of channels to extract waveforms from.
        sparsity_mask : np.ndarray, default: None
            Optional mask to specify the sparsity of the waveforms. If provided, it should be a boolean array of shape
            (num_channels, num_channels) where True indicates that the channel is active in the neighborhood.
        """
        WaveformsNode.__init__(
            self,
            recording,
            parents=parents,
            ms_before=ms_before,
            ms_after=ms_after,
            nbefore=nbefore,
            nafter=nafter,
            return_output=return_output,
        )

        self.contact_locations = recording.get_channel_locations()
        self.channel_distance = get_channel_distances(recording)

        if sparsity_mask is not None:
            self.neighbours_mask = sparsity_mask
            self.radius_um = None
        else:
            self.radius_um = radius_um
            self.neighbours_mask = self.channel_distance <= radius_um
        self.max_num_chans = np.max(np.sum(self.neighbours_mask, axis=1))
        self.sparse_waveforms = True

        self._kwargs.update(
            dict(
                radius_um=radius_um,
                sparsity_mask=sparsity_mask,
            )
        )

    def get_margin(self):
        return max(self.nbefore, self.nafter)

    def compute(self, traces, peaks):
        sparse_wfs = np.zeros((peaks.shape[0], self.nbefore + self.nafter, self.max_num_chans), dtype=traces.dtype)

        for i, peak in enumerate(peaks):
            (chans,) = np.nonzero(self.neighbours_mask[peak["channel_index"]])
            sparse_wfs[i, :, : len(chans)] = traces[
                peak["sample_index"] - self.nbefore : peak["sample_index"] + self.nafter, :
            ][:, chans]

        return sparse_wfs


def find_parent_of_type(list_of_parents, parent_type):
    """
    Find a single parent of a given type(s) in a list of parents.
    If multiple parents of the given type are found, the first parent is returned.

    Parameters
    ----------
    list_of_parents : list of PipelineNode
        List of parents to search through.
    parent_type : type | tuple of types
        The type of parent to search for.

    Returns
    -------
    parent : PipelineNode or None
        The parent of the given type. Returns None if no parent of the given type is found.
    """
    if list_of_parents is None:
        return None

    parents = find_parents_of_type(list_of_parents, parent_type)

    if len(parents) > 0:
        return parents[0]
    else:
        return None


def find_parents_of_type(list_of_parents, parent_type):
    """
    Find all parents of a given type(s) in a list of parents.

    Parameters
    ----------
    list_of_parents : list of PipelineNode
        List of parents to search through.
    parent_type : type | tuple of types
        The type(s) of parents to search for.

    Returns
    -------
    parents : list of PipelineNode
        List of parents of the given type(s). Returns an empty list if no parents of the given type(s) are found.
    """
    if list_of_parents is None:
        return []

    parents = []
    for parent in list_of_parents:
        if isinstance(parent, parent_type):
            parents.append(parent)

    return parents


def check_graph(nodes, check_for_peak_source=True):
    """
    Check that node list is ordered in a good (parents are before children)
    """

    node0 = nodes[0]
    if not isinstance(node0, PeakSource) and check_for_peak_source:
        raise ValueError(
            "Peak pipeline graph must have as first element a PeakSource (PeakDetector or PeakRetriever or SpikeRetriever"
        )

    for i, node in enumerate(nodes):
        assert isinstance(node, PipelineNode), f"Node {node} is not an instance of PipelineNode"
        # check that parents exists and are before in chain
        node_parents = node.parents if node.parents else []
        for parent in node_parents:
            assert parent in nodes, f"Node {node} has parent {parent} that was not passed in nodes"
            assert nodes.index(parent) < i, (
                f"Nodes are ordered incorrectly: {node} before {parent} in the pipeline definition."
            )

    return nodes


def run_node_pipeline(
    time_series: TimeSeries,
    nodes: list[PipelineNode],
    job_kwargs: dict,
    job_name: str = "pipeline",
    gather_mode: Literal["memory", "npy", "zarr"] = "memory",
    gather_kwargs: dict = {},
    squeeze_output: bool = True,
    dest: str | Path | list | None = None,
    names: list[str] | None = None,
    verbose: bool = False,
    skip_after_n_peaks: int | None = None,
    slices: list[tuple] | None = None,
    check_for_peak_source: bool = False,
    folder=None,
):
    """
    Machinery to compute in parallel operations on peaks and traces.

    This useful in several use cases:
    * in sortingcomponents : detect peaks and make some computation on then (localize, pca, ...)
    * in sortingcomponents : replay some peaks and make some computation on then (localize, pca, ...)
    * postprocessing : replay some spikes and make some computation on then (localize, pca, ...)

    Here a "peak" is a spike without any labels just a "detected".
    Here a "spike" is a spike with any a label so already sorted.

    The main idea is to have a graph of nodes.
    Every node is doing a computaion of some peaks and related traces.
    The first node is PeakSource so either a peak detector PeakDetector or peak/spike replay (PeakRetriever/SpikeRetriever)

    Every node can have one or several output that can be directed to other nodes (aka nodes have parents).

    Every node can optionally have a global output that will be gathered by the main process.
    This is controlled by return_output = True.

    The gather consists of concatenating features related to peaks (localization, pca, scaling, ...) into a single big vector.
    These vectors can be in "memory" or in files ("npy")


    Parameters
    ----------
    time_series: TimeSeries
        The time_series object to run the pipeline on. This is typically a recording but it can be anything that have the
        same interface for getting chunks with margin.
    nodes: a list of PipelineNode
        The list of nodes to run in the pipeline. The order of the nodes is important as it defines
        the order of computation.
    job_kwargs: dict
        The classical job_kwargs
    job_name : str
        The name of the pipeline used for the progress_bar
    gather_mode : "memory" | "npy" | "zarr"
        How to gather the output of the nodes.
    gather_kwargs : dict
        Options to control the "gather engine". See GatherToMemory, GatherToNpy or GatherToZarr.
    squeeze_output : bool, default True
        If only one output node then squeeze the tuple
    dest : str | Path | list[str | Path] | None
        Used for gather_mode="npy" or gather_mode="zarr". Either a single folder (one file/array
        per name is created inside it) or a list of explicit per-output destinations
        (see GatherToNpy and GatherToZarr). For "zarr" the `dest` must contain a ".zarr" suffix.
    names : list of str
        Names of outputs.
    verbose : bool, default False
        Verbosity.
    skip_after_n_peaks : None | int
        Skip the computation after n_peaks.
        This is not an exact because internally this skip is done per worker in average.
    slices : None | list[tuple]
        Optionally give a list of slices to run the pipeline only on some chunks of the recording.
        It must be a list of (segment_index, frame_start, frame_stop).
        If None (default), the function iterates over the entire duration of the recording.
    check_for_peak_source : bool, default False
        Whether to check the graph of PeakSource nodes.
    folder: deprecated, use `dest` instead.

    Returns
    -------
    outputs: tuple of np.ndarray | np.ndarray
        a tuple of vector for the output of nodes having return_output=True.
        If squeeze_output=True and only one output then directly np.array.
    """
    check_graph(nodes, check_for_peak_source=check_for_peak_source)

    job_kwargs = fix_job_kwargs(job_kwargs)
    assert all(isinstance(node, PipelineNode) for node in nodes)

    if skip_after_n_peaks is not None:
        skip_after_n_peaks_per_worker = skip_after_n_peaks / job_kwargs["n_jobs"]
    else:
        skip_after_n_peaks_per_worker = None

    if folder is not None:
        warnings.warn(
            "`folder` is deprecated and will be removed in 0.106.0. Use `dest` instead.", FutureWarning, stacklevel=2
        )
        if dest is None:
            dest = folder

    if gather_mode == "memory":
        gather_func = GatherToMemory()
    elif gather_mode == "npy":
        gather_func = GatherToNpy(dest, names, **gather_kwargs)
    elif gather_mode == "zarr":
        gather_func = GatherToZarr(dest, names, **gather_kwargs)
    else:
        raise ValueError(f"wrong gather_mode : {gather_mode}")

    node0 = nodes[0]
    if isinstance(node0, PeakSource) and node0.need_first_call_before_pipeline:
        # See need_first_call_before_pipeline : this trigger numba compilation before the run
        node0._first_call_before_pipeline()

    init_args = (time_series, nodes, skip_after_n_peaks_per_worker)

    processor = TimeSeriesChunkExecutor(
        time_series,
        _compute_peak_pipeline_chunk,
        _init_peak_pipeline,
        init_args,
        gather_func=gather_func,
        job_name=job_name,
        verbose=verbose,
        **job_kwargs,
    )

    processor.run(slices=slices)

    outs = gather_func.finalize_buffers(squeeze_output=squeeze_output)
    return outs


def _init_peak_pipeline(time_series, nodes, skip_after_n_peaks_per_worker):
    # create a local dict per worker
    worker_ctx = {}
    worker_ctx["time_series"] = time_series
    worker_ctx["nodes"] = nodes
    worker_ctx["max_margin"] = max(node.get_margin() for node in nodes)
    worker_ctx["skip_after_n_peaks_per_worker"] = skip_after_n_peaks_per_worker
    worker_ctx["num_peaks"] = 0
    # e.g. a sorting with no units
    peak_retrievers = find_parents_of_type(nodes, (SpikeRetriever, PeakRetriever))
    worker_ctx["no_peaks"] = len(peak_retrievers) > 0 and all(r.get_num_peaks() == 0 for r in peak_retrievers)
    return worker_ctx


def _compute_peak_pipeline_chunk(segment_index, start_frame, end_frame, worker_ctx):
    time_series = worker_ctx["time_series"]
    max_margin = worker_ctx["max_margin"]
    nodes = worker_ctx["nodes"]
    skip_after_n_peaks_per_worker = worker_ctx["skip_after_n_peaks_per_worker"]

    chunkable_segment = time_series.segments[segment_index]
    retrievers = find_parents_of_type(nodes, (SpikeRetriever, PeakRetriever))
    # get peak slices once for all retrievers
    peak_slice_by_retriever = {}
    for retriever in retrievers:
        peak_slice = retriever.get_peak_slice(segment_index, start_frame, end_frame, max_margin)
        peak_slice_by_retriever[retriever] = peak_slice

    if len(peak_slice_by_retriever) > 0:
        # in this case the retrievers could have no peaks, so we test if any spikes are in the chunk
        load_trace_and_compute = any(i0 < i1 for i0, i1 in peak_slice_by_retriever.values())
        if worker_ctx["no_peaks"] and segment_index == 0 and start_frame == 0:
            # an empty sorting would skip every chunk and the extension data would never be created,
            # the first chunk is enough to get the empty arrays
            load_trace_and_compute = True
    else:
        # PeakDetector always need traces
        load_trace_and_compute = True

    if skip_after_n_peaks_per_worker is not None:
        if worker_ctx["num_peaks"] > skip_after_n_peaks_per_worker:
            load_trace_and_compute = False

    if load_trace_and_compute:
        traces_chunk, left_margin, right_margin = get_chunk_with_margin(
            chunkable_segment, start_frame, end_frame, None, max_margin, add_zeros=True
        )
        # compute the graph
        pipeline_outputs = {}
        for node in nodes:
            node_parents = node.parents if node.parents else list()
            node_input_args = tuple()
            for parent in node_parents:
                parent_output = pipeline_outputs[parent]
                parent_outputs_tuple = parent_output if isinstance(parent_output, tuple) else (parent_output,)
                node_input_args += parent_outputs_tuple
            if isinstance(node, PeakDetector):
                # to handle compatibility peak detector is a special case
                # with specific margin
                #  TODO later when in master: change this later
                extra_margin = max_margin - node.get_margin()
                if extra_margin:
                    trace_detection = traces_chunk[extra_margin:-extra_margin]
                else:
                    trace_detection = traces_chunk
                node_output = node.compute(trace_detection, start_frame, end_frame, segment_index, max_margin)
                # set sample index to local
                node_output[0]["sample_index"] += extra_margin
            elif isinstance(node, (PeakRetriever, SpikeRetriever)):
                peak_slice = peak_slice_by_retriever[node]
                node_output = node.compute(traces_chunk, start_frame, end_frame, segment_index, max_margin, peak_slice)
            else:
                # TODO later when in master: change the signature of all nodes (or maybe not!)
                if not node._compute_has_extended_signature:
                    node_output = node.compute(traces_chunk, *node_input_args)
                else:
                    node_output = node.compute(
                        traces_chunk, start_frame, end_frame, segment_index, max_margin, *node_input_args
                    )

            pipeline_outputs[node] = node_output

            if skip_after_n_peaks_per_worker is not None and isinstance(node, PeakSource):
                worker_ctx["num_peaks"] += node_output[0].size

        # propagate the output
        pipeline_outputs_tuple = tuple()
        for node in nodes:
            # handle which buffer are given to the output
            # this is controlled by node.return_output being a bool or tuple of bool
            out = pipeline_outputs[node]
            if isinstance(out, tuple):
                if isinstance(node.return_output, bool) and node.return_output:
                    pipeline_outputs_tuple += out
                elif isinstance(node.return_output, tuple):
                    for flag, e in zip(node.return_output, out):
                        if flag:
                            pipeline_outputs_tuple += (e,)
            else:
                if isinstance(node.return_output, bool) and node.return_output:
                    pipeline_outputs_tuple += (out,)
                elif isinstance(node.return_output, tuple):
                    # this should not apppend : maybe a checker somewhere before ?
                    pass

        if isinstance(nodes[0], PeakDetector):
            # the first out element is the peak vector
            # we need to go back to absolut sample index
            pipeline_outputs_tuple[0]["sample_index"] += start_frame - left_margin

        return pipeline_outputs_tuple

    else:
        # the gather will skip this output and not concatenate it
        return


class GatherToMemory:
    """
    Gather output of nodes into list and then demultiplex and np.concatenate
    """

    def __init__(self):
        self.outputs = []
        self.tuple_mode = None

    def __call__(self, res):
        if res is None:
            return

        if self.tuple_mode is None:
            # first loop only
            self.tuple_mode = isinstance(res, tuple)

        # res is a tuple
        self.outputs.append(res)

    def finalize_buffers(self, squeeze_output=False):
        # concatenate
        if self.tuple_mode:
            # list of tuple of numpy array
            outs_concat = ()
            for output_step in zip(*self.outputs):
                outs_concat += (np.concatenate(output_step, axis=0),)

            if len(outs_concat) == 1 and squeeze_output:
                # when tuple size ==1  then remove the tuple
                return outs_concat[0]
            else:
                # always a tuple even of size 1
                return outs_concat
        else:
            # list of numpy array
            return np.concatenate(self.outputs)


class GatherToNpy:
    """
    Gather output of nodes into npy file and then open them as memmap.


    The trick is:
      * speculate on a header length (1024)
      * accumulate in C order the buffer
      * create the npy v1.0 header at the end with the correct shape and dtype

    Parameters
    ----------
    dest : str | Path | list of (str | Path) | None
        Where to write the npy files. Two modes:

        * a single folder (str | Path) : one ``<name>.npy`` file is created per name inside it.
        * a list of file paths : explicit destination ``.npy`` file per output. This is useful
          to gather directly to a final location (e.g. an extension folder). When `names` is
          None, they are derived from the file stems.
    names : list of str | None
        Names of the outputs. Can be None when `dest` is a list of file paths.
    npy_header_size : int, default: 1024
        The reserved header size for the npy files.
    exist_ok : bool, default: False
        Whether the `folder` is allowed to already exist. Only used when `folder` is a single folder.
    """

    def __init__(
        self,
        dest: str | Path | list[str | Path] | None = None,
        names: list[str] | None = None,
        npy_header_size: int = 1024,
        exist_ok: bool = False,
    ):
        self.npy_header_size = npy_header_size

        if isinstance(dest, (list, tuple)):
            # explicit destination file per output
            self.file_paths = [Path(p) for p in dest]
            if names is None:
                names = [file_path.stem for file_path in self.file_paths]
            assert len(self.file_paths) == len(names), "`dest` (list of files) must have the same length as `names`"
            self.names = names
            self.folder = None
            # make sure parent folders exist
            for file_path in self.file_paths:
                file_path.parent.mkdir(parents=True, exist_ok=True)
        else:
            assert dest is not None, "`dest` must be given"
            assert names is not None, "`names` must be given when `dest` is a single folder"
            self.folder = Path(dest)
            self.folder.mkdir(parents=True, exist_ok=exist_ok)
            self.names = names
            self.file_paths = [self.folder / (name + ".npy") for name in names]

        self.tuple_mode = None

        self.files = []
        self.dtypes = []
        self.shapes0 = []
        self.final_shapes = []
        for file_path in self.file_paths:
            f = open(file_path, "wb+")
            f.seek(npy_header_size)
            self.files.append(f)
            self.dtypes.append(None)
            self.shapes0.append(0)
            self.final_shapes.append(None)

    def __call__(self, res):
        if res is None:
            return

        if self.tuple_mode is None:
            # first loop only
            self.tuple_mode = isinstance(res, tuple)
            if self.tuple_mode:
                assert len(self.names) == len(res)
            else:
                assert len(self.names) == 1

        # distribute binary buffer to npy files
        for i in range(len(self.names)):
            f = self.files[i]
            buf = res[i]
            buf = np.require(buf, requirements="C")
            if self.dtypes[i] is None:
                # first loop only
                self.dtypes[i] = buf.dtype
                if buf.ndim > 1:
                    self.final_shapes[i] = buf.shape[1:]
            f.write(buf.tobytes())
            self.shapes0[i] += buf.shape[0]

    def finalize_buffers(self, squeeze_output=False):
        # close and post write header to files
        for f in self.files:
            f.close()

        for i, name in enumerate(self.names):
            filename = self.file_paths[i]

            shape = (self.shapes0[i],)
            if self.final_shapes[i] is not None:
                shape += self.final_shapes[i]

            # create header npy v1.0 in bytes
            # see https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html#module-numpy.lib.format
            # magic
            header = b"\x93NUMPY"
            # version npy 1.0
            header += b"\x01\x00"
            # size except 10 first bytes
            header += struct.pack("<H", self.npy_header_size - 10)
            # dict as reps
            d = dict(descr=np.lib.format.dtype_to_descr(self.dtypes[i]), fortran_order=False, shape=shape)
            header += repr(d).encode("latin1")
            # header += ("{" + "".join("'%s': %s, " % (k, repr(v)) for k, v in d.items()) + "}").encode('latin1')
            # pad with space
            header += b"\x20" * (self.npy_header_size - len(header) - 1) + b"\n"

            # write it to the file
            with open(filename, mode="r+b") as f:
                f.seek(0)
                f.write(header)

        # open back the npy files in mmap mode read only
        if self.tuple_mode:
            outs = ()
            for i, name in enumerate(self.names):
                filename = self.file_paths[i]
                outs += (np.load(filename, mmap_mode="r"),)

            if len(outs) == 1 and squeeze_output:
                # when tuple size ==1  then remove the tuple
                return outs[0]
            else:
                # always a tuple even of size 1
                return outs
        else:
            # only one file
            filename = self.file_paths[0]
            return np.load(filename, mmap_mode="r")


class GatherToZarr:
    """
    Gather output of nodes into a zarr folder and then open them back as zarr arrays.

    Each returned output ("name") is stored as a zarr array in the root group. Buffers
    are appended chunk by chunk along the first axis as the pipeline runs, so the full
    result never has to be held in memory. This is the on-disk equivalent of
    GatherToNpy but with chunking and compression.

    Parameters
    ----------
    dest : str | Path | list of (str | Path | zarr.Array) | None
        Where to write the zarr arrays. Two modes:

        * a single destination (str | Path) : a fresh zarr store is created there and one zarr
          array is created per name in its root.
        * a list of explicit destinations : buffers are appended directly to these datasets
          instead of creating a fresh store. This is useful to gather directly to a final
          location (e.g. a SortingAnalyzer extension group). Each item can be:

          - a path pointing inside a zarr store, e.g.
            ``"my-analyzer.zarr/extensions/spike_amplitudes/amplitudes"``. The store root
            (the ``.zarr`` part) is opened in append mode and the dataset is created on the
            fly (with the right dtype and trailing shape) once the first buffer arrives, or
          - a pre-created (and resizable) ``zarr.Array``, empty on the first axis
            (shape ``(0, *trailing)``) with the correct trailing shape and dtype.

          When `names` is None, they are derived from the datasets' basenames.
          Note that in both modes the `dest` must contain a ".zarr" suffix.
    names : list of str | None
        Names of the outputs. Can be None when `dest` is a list of explicit destinations.
    compressors : zarr.abc.codec.BytesBytesCodec | zarr.abc.codec.ArrayBytesCodec | list of them | str, or None, default: "default"
        The compressors used for every array. If "default", the SpikeInterface default
        zarr compressor is used (Blosc-zstd, level 5, bitshuffle). If None, no compression.
        Ignored for destinations that are already a ``zarr.Array`` (they keep their own compressor).
    filters : zarr.abc.codec.ArrayArrayCodec | list[zarr.abc.codec.ArrayArrayCodec] or None, default: None
        The filters used for every array. If None, no filters are applied.
        Ignored for destinations that are already a ``zarr.Array`` (they keep their own filters).
    zarr_target_chunk_bytes : int | dict[str, int], default: 10485760 (10 MiB)
        Target (uncompressed) size in bytes of one zarr chunk, used to compute the number of
        rows per chunk. An int applies the same target to every array, a dict sets it per array
        name (all names must have an entry).
        Ignored for destinations that are already a ``zarr.Array``.
    """

    def __init__(
        self,
        dest: str | Path | list[str | Path | zarr.Array] | None = None,
        names: list[str] | None = None,
        compressors: compressors_type = "default",
        filters: filters_type = None,
        zarr_target_chunk_bytes: int | dict[str, int] = 10 * 1024 * 1024,
    ):
        from spikeinterface.core.zarrextractors import get_default_zarr_compressor
        from spikeinterface.core.zarr_tools import build_codec_pipeline

        if compressors == "default":
            compressors = get_default_zarr_compressor()
        self.codec_kwargs = build_codec_pipeline(filters=filters, compressors=compressors)

        if isinstance(dest, (list, tuple)):
            # append to explicit destinations (paths inside a store or pre-created zarr.Arrays)
            num_datasets = len(dest)
            self.arrays = [None] * num_datasets
            # per output : (root_group, internal_path) used to lazily create the dataset,
            # or None when the dataset is already a zarr.Array
            self._create_specs = [None] * num_datasets
            derived_names = []
            root_cache = {}
            for i, dataset in enumerate(dest):
                if isinstance(dataset, (str, Path)):
                    if ".zarr" not in str(dataset):
                        raise ValueError("When `dest` is a list of paths, each path must contain a '.zarr' suffix")
                    store_path, internal_path = _split_zarr_store_path(dataset)
                    store_path = str(store_path)
                    if store_path not in root_cache:
                        # append mode : do not wipe an existing store (e.g. an analyzer)
                        root_cache[store_path] = zarr.open(store_path, mode="a")
                    self._create_specs[i] = (root_cache[store_path], internal_path)
                    derived_names.append(internal_path.split("/")[-1])
                else:
                    # already a zarr.Array
                    self.arrays[i] = dataset
                    derived_names.append(dataset.basename)
            if names is None:
                names = derived_names
            assert num_datasets == len(names), "`folder` (list of datasets) must have the same length as `names`"
            self.names = names
            self.folder = None
            self.zarr_root = None
            # we do not own the store so we must not consolidate/close it
            self._owns_store = False
        else:
            assert dest is not None, "`dest` must be given"
            assert names is not None, "`names` must be given when `dest` is a single folder"
            assert str(dest).endswith(".zarr"), "`dest` must contain a '.zarr' suffix"
            self.names = names
            self.folder = Path(dest)
            self.zarr_root = zarr.open(str(self.folder), mode="w")
            # arrays are created lazily on the first buffer so we know dtype and trailing shape
            self.arrays = [None] * len(names)
            self._create_specs = [(self.zarr_root, name) for name in names]
            self._owns_store = True

        self.tuple_mode = None
        if isinstance(zarr_target_chunk_bytes, (int, np.integer)):
            self.zarr_target_chunk_bytes = {name: int(zarr_target_chunk_bytes) for name in self.names}
        elif isinstance(zarr_target_chunk_bytes, dict):
            missing = [name for name in self.names if name not in zarr_target_chunk_bytes]
            if len(missing) > 0:
                raise ValueError(f"`zarr_target_chunk_bytes` is missing an entry for: {missing}")
            self.zarr_target_chunk_bytes = {name: int(zarr_target_chunk_bytes[name]) for name in self.names}
        else:
            raise ValueError("`zarr_target_chunk_bytes` must be an int or a dict[str, int]")

    def __call__(self, res):
        if res is None:
            return

        if self.tuple_mode is None:
            # first loop only
            self.tuple_mode = isinstance(res, tuple)
            if self.tuple_mode:
                assert len(self.names) == len(res)
            else:
                assert len(self.names) == 1

        if not self.tuple_mode:
            res = (res,)

        # distribute buffers to zarr arrays
        for i_name, name in enumerate(self.names):
            buf = np.require(res[i_name], requirements="C")
            if self.arrays[i_name] is None:
                # first loop only : create the array with the right dtype and trailing shape
                root, internal_path = self._create_specs[i_name]
                trailing_shape = buf.shape[1:]
                # pick the number of rows per chunk to target ~zarr_target_chunk_bytes per chunk
                row_nbytes = int(np.prod(trailing_shape, dtype="int64")) * buf.dtype.itemsize
                chunk0 = max(1, self.zarr_target_chunk_bytes[name] // max(1, row_nbytes))
                self.arrays[i_name] = root.create_array(
                    name=internal_path,
                    shape=(0,) + trailing_shape,
                    chunks=(chunk0,) + trailing_shape,
                    dtype=buf.dtype,
                    overwrite=True,
                    **self.codec_kwargs,
                )
            self.arrays[i_name].append(buf, axis=0)

    def finalize_buffers(self, squeeze_output=False):
        import zarr

        if self._owns_store:
            # consolidate metadata for faster/cleaner re-opening
            zarr.consolidate_metadata(self.zarr_root.store)

        if self.tuple_mode:
            outs = tuple(self.arrays)

            if len(outs) == 1 and squeeze_output:
                # when tuple size == 1 then remove the tuple
                return outs[0]
            else:
                # always a tuple even of size 1
                return outs
        else:
            # only one array
            return self.arrays[0]


def _split_zarr_store_path(dataset_path):
    """
    Split a path pointing inside a zarr store into (store_path, internal_path).

    The store is the portion of the path up to and including the component ending with
    ``.zarr``. The remaining components form the internal (group/dataset) path.

    Example
    -------
    >>> _split_zarr_store_path("a/b/my-analyzer.zarr/extensions/spike_amplitudes/amplitudes")
    (PosixPath('a/b/my-analyzer.zarr'), 'extensions/spike_amplitudes/amplitudes')
    """
    parts = Path(dataset_path).parts
    zarr_index = None
    for index, part in enumerate(parts):
        if part.endswith(".zarr"):
            zarr_index = index
            break
    if zarr_index is None:
        raise ValueError(
            f"Could not find a '.zarr' store in path '{dataset_path}'. "
            "Provide a path like '<store>.zarr/<internal/dataset/path>'."
        )
    internal_parts = parts[zarr_index + 1 :]
    if len(internal_parts) == 0:
        raise ValueError(
            f"No dataset path inside the zarr store found in '{dataset_path}'. "
            "Provide a path like '<store>.zarr/<internal/dataset/path>'."
        )
    store_path = Path(*parts[: zarr_index + 1])
    internal_path = "/".join(internal_parts)
    return store_path, internal_path
