import warnings
from typing import Literal
import numpy as np

from spikeinterface.core.core_tools import define_function_handling_dict_from_class

from .basepreprocessor import BasePreprocessor, BasePreprocessorSegment
from spikeinterface.core import get_closest_channels
from spikeinterface.core.baserecording import BaseRecording

from .filter import fix_dtype

NUM_SAMPLES_PER_BLOCK = 1024


def _median_reference(traces, axis=1, keepdims=False):
    """Compute a median along a short channel axis using NumPy's faster sort path."""
    num_channels = traces.shape[axis]
    if traces.dtype.kind in "fiu" and num_channels in (1, 2):
        return np.mean(traces, axis=axis, keepdims=keepdims)
    if num_channels < 4 or traces.dtype.kind not in "fiu" or (traces.dtype.kind == "f" and np.isnan(traces).any()):
        return np.median(traces, axis=axis, keepdims=keepdims)

    sorted_traces = np.sort(traces, axis=axis)
    midpoint = num_channels // 2
    middle = [slice(None)] * traces.ndim
    if num_channels % 2:
        middle[axis] = slice(midpoint, midpoint + 1)
    else:
        middle[axis] = slice(midpoint - 1, midpoint + 1)
    return np.mean(sorted_traces[tuple(middle)], axis=axis, keepdims=keepdims)


class CommonReferenceRecording(BasePreprocessor):
    """
    Re-references the recording extractor traces. That is, the value of the traces are
    shifted so the there is a new zero (reference).

    The new reference can be estimated either by using a common median reference (CMR) or
    a common average reference (CAR).

    The new reference can be set three ways:
         * "global": the median/average of all channels is set as the new reference.
            In this case, the 'global' median/average is subtracted from all channels.
         * "single": In the simplest case, a single channel from the recording is set as the new reference.
            This channel is subtracted from all other channels. To use this option, the `ref_channel_ids` argument
            is used with a single channel id. Note that this option will zero out the reference channel.
            A collection of channels can also be used as the new reference. In this case, the median/average of the
            selected channels is subtracted from all other channels. To use this option, pass the group of channels as
            a list in `ref_channel_ids`.
         * "local": the median/average within an annulus is set as the new reference.
            The parameters of the annulus are specified using the `local_radius` argument. With this option, both
            channels which are too close and channels which are too far are excluded from the median/average. Note
            that setting the `local_radius` to (0, exclude_radius)  will yield a simple circular local region.


    Parameters
    ----------
    recording : RecordingExtractor
        The recording extractor to be re-referenced
    reference : "global" | "single" | "local", default: "global"
        If "global" the reference is the average or median across all the channels. To select a subset of channels,
        you can use the `ref_channel_ids` parameter.
        If "single", the reference is a single channel or a list of channels that need to be set with the `ref_channel_ids`.
        If "local", the reference is the set of channels within an annulus that must be set with the `local_radius` parameter.
    operator : "median" | "average", default: "median"
        If "median", a common median reference (CMR) is implemented (the median of
            the selected channels is removed for each timestamp).
        If "average", common average reference (CAR) is implemented (the mean of the selected channels is removed
            for each timestamp).
    groups : list or None, default: None
        List of lists containing the channel ids for splitting the reference. The CMR, CAR, or referencing with respect to
        single channels are applied group-wise. However, this is not applied for the local CAR.
        It is useful when dealing with different channel groups, e.g. multiple tetrodes.
    ref_channel_ids : list | str | int | None, default: None
        If "global" reference, a list of channels to be used as reference.
        If "single" reference, a list of one channel or a single channel id is expected.
        If "groups" is provided with "single" reference, a list with one reference channel id
        per group is expected.
        If "groups" is provided with "global" reference, a list with one *list* of reference
        channel ids per group is expected: the reference subtracted from each group is the
        operator (median/average) over that group's reference set. The reference set may contain
        channels outside the group, enabling cross-group referencing (e.g. referencing each
        tetrode to the median of all channels on the other tetrodes). If None, each group is
        referenced to its own channels.
        As a shortcut for that cross-group case, pass the string "out_of_group" (with "global"
        reference and "groups"): each group is then referenced to all channels NOT in it,
        i.e. ref_channel_ids is auto-built as each group's complement (its out-of-group channels).
    local_radius : tuple(int, int), default: (30, 55)
        Use in the local CAR implementation as the selecting annulus with the following format:

        `(exclude radius, include radius)`

        Where the exlude radius is the inner radius of the annulus and the include radius is the outer radius of the
        annulus. The exclude radius is used to exclude channels that are too close to the reference channel and the
        include radius delineates the outer boundary of the annulus whose role is to exclude channels
        that are too far away.
    min_local_neighbors : int, default: 5
        Use in the local CAR implementation to set a minimum number of neighbors. If the number of neighbors within the
        annulus is less than this number, then the closest neighbors are used until this number is reached.
        If a channel has no other channel beyond the exclude radius at all, it is left unreferenced and a
        warning is raised at init.
    dtype : None or dtype, default: None
        If None the parent dtype is kept.

    Returns
    -------
    referenced_recording : CommonReferenceRecording
        The re-referenced recording extractor object

    """

    def __init__(
        self,
        recording: BaseRecording,
        reference: Literal["global", "single", "local"] = "global",
        operator: Literal["median", "average"] = "median",
        groups: list | None = None,
        ref_channel_ids: list | str | int | None = None,
        local_radius: tuple[float, float] = (30.0, 55.0),
        min_local_neighbors: int = 5,
        dtype: str | np.dtype | None = None,
    ):
        num_chans = recording.get_num_channels()
        local_kernel = None
        # some checks
        if reference not in ("global", "single", "local"):
            raise ValueError("'reference' must be either 'global', 'single', or 'local'")
        if operator not in ("median", "average"):
            raise ValueError("'operator' must be either 'median', 'average'")

        if reference == "global":
            if ref_channel_ids == "out_of_group":
                # Convenience: reference each group to all channels NOT in it (its out-of-group channels).
                if groups is None:
                    raise ValueError("ref_channel_ids='out_of_group' requires 'groups' to be set")
                all_ids = list(recording.channel_ids)
                ref_channel_ids = [[c for c in all_ids if c not in set(group)] for group in groups]
            if ref_channel_ids is not None:
                if not isinstance(ref_channel_ids, list):
                    raise ValueError("With 'global' reference, provide 'ref_channel_ids' as a list")
                if groups is not None:
                    # Per-group reference sets: one list of channel ids per group. The reference
                    # subtracted from each group is the operator over that group's reference set
                    # (which may be channels outside the group, e.g. for cross-group referencing).
                    assert len(ref_channel_ids) == len(groups), (
                        "With 'global' reference and 'groups', 'ref_channel_ids' must be a list "
                        "with one channel-id list per group"
                    )
                    assert all(isinstance(r, (list, np.ndarray)) for r in ref_channel_ids), (
                        "With 'global' reference and 'groups', each element of 'ref_channel_ids' "
                        "must itself be a list of channel ids (the reference set for that group)"
                    )
        elif reference == "single":
            assert ref_channel_ids is not None, "With 'single' reference, provide 'ref_channel_ids'"
            if groups is not None:
                assert len(ref_channel_ids) == len(groups), "'ref_channel_ids' and 'groups' must have the same length"
            else:
                if np.isscalar(ref_channel_ids):
                    ref_channel_ids = [ref_channel_ids]
                else:
                    assert len(ref_channel_ids) == 1, (
                        "'ref_channel_ids' with no 'groups' must be a single channel id or a list of one element"
                    )
                ref_channel_ids = np.asarray(ref_channel_ids)
                assert np.all([ch in recording.channel_ids for ch in ref_channel_ids]), (
                    "Some 'ref_channel_ids' are wrong!"
                )
        elif reference == "local":
            assert groups is None, "With 'local' CAR, the group option should not be used."
            closest_inds, dist = get_closest_channels(recording)
            # The neighbor kernel is a matrix that will be used to calculate the local reference.
            # It has shape (num_chans, num_chans) and is filled with zeros except for the columns corresponding to the
            # neighbors of each channel, which are filled with 1 / number of neighbors. This way, when we do a dot
            # product between the traces and the neighbor kernel, we get the local average reference for each channel.
            # For the median operator, the neighbors are extracted from the kernel on-the-fly via nonzero.
            local_kernel = np.zeros((num_chans, num_chans))
            not_enough_channels = []
            no_neighbor_channels = []
            for i in range(num_chans):
                annulus_mask = (dist[i, :] > local_radius[0]) & (dist[i, :] <= local_radius[1])
                if np.sum(annulus_mask) >= min_local_neighbors:
                    neighbors_i = closest_inds[i, annulus_mask]
                else:
                    # Not enough channels in the annulus, take the closest ones beyond the inner radius
                    beyond_inner = dist[i, :] > local_radius[0]
                    neighbors_i = closest_inds[i, beyond_inner][:min_local_neighbors]
                    if len(neighbors_i) == 0:
                        # No channel at all lies beyond the inner radius, so there is nothing to build a
                        # reference from. The kernel row is left at zero, which keeps the channel unreferenced.
                        no_neighbor_channels.append(str(recording.channel_ids[i]))
                        continue
                    not_enough_channels.append(str(recording.channel_ids[i]))
                local_kernel[i, neighbors_i] = 1 / len(neighbors_i)
            if len(not_enough_channels) > 0:
                warnings.warn(
                    f"The following channels did not have enough neighbors in the annulus and used the closest "
                    f"{min_local_neighbors} channels beyond the inner radius instead: {', '.join(not_enough_channels)}"
                )
            if len(no_neighbor_channels) > 0:
                warnings.warn(
                    f"The following channels have no channel beyond the exclude radius of "
                    f"{local_radius[0]} and are left unreferenced: {', '.join(no_neighbor_channels)}. "
                    f"Consider lowering the exclude radius of 'local_radius'."
                )
        dtype_ = fix_dtype(recording, dtype)
        BasePreprocessor.__init__(self, recording, dtype=dtype_)

        # tranforms groups (ids) to groups (indices)
        if groups is not None:
            group_indices = [self.ids_to_indices(g) for g in groups]
        else:
            group_indices = None
        if ref_channel_ids is not None:
            if reference == "global" and groups is not None:
                # one reference-channel index array per group
                ref_channel_indices = [self.ids_to_indices(r) for r in ref_channel_ids]
            else:
                ref_channel_indices = self.ids_to_indices(ref_channel_ids)
        else:
            ref_channel_indices = None

        for parent_segment in recording.segments:
            rec_segment = CommonReferenceRecordingSegment(
                parent_segment,
                reference,
                operator,
                group_indices,
                ref_channel_indices,
                local_kernel,
                dtype_,
            )
            self.add_recording_segment(rec_segment)

        self._kwargs = dict(
            recording=recording,
            reference=reference,
            groups=groups,
            operator=operator,
            ref_channel_ids=ref_channel_ids,
            local_radius=local_radius,
            min_local_neighbors=min_local_neighbors,
            dtype=dtype_.str,
        )


class CommonReferenceRecordingSegment(BasePreprocessorSegment):
    def __init__(
        self,
        parent_recording_segment,
        reference,
        operator,
        group_indices,
        ref_channel_indices,
        local_kernel,
        dtype,
    ):
        BasePreprocessorSegment.__init__(self, parent_recording_segment)

        self.reference = reference
        self.operator = operator
        self.group_indices = group_indices
        self.ref_channel_indices = ref_channel_indices
        self.local_kernel = local_kernel
        self.temp = None
        self.dtype = dtype
        self.operator_func = np.mean if self.operator == "average" else _median_reference

    def get_traces(self, start_frame, end_frame, channel_indices):
        # We need all the channels to calculate the reference
        traces = self.parent_recording_segment.get_traces(start_frame, end_frame, slice(None))

        # The reference of a sample only uses the channels at that sample, so the samples can be processed in
        # blocks. This keeps the float copies made while re-referencing the size of a block instead of the chunk.
        num_channels = np.arange(traces.shape[1])[channel_indices].size
        re_referenced_traces = np.empty((traces.shape[0], num_channels), dtype=self.dtype)
        for block_start in range(0, traces.shape[0], NUM_SAMPLES_PER_BLOCK):
            block = slice(block_start, block_start + NUM_SAMPLES_PER_BLOCK)
            re_referenced_traces[block] = self._re_reference(traces[block], channel_indices)
        return re_referenced_traces

    def _re_reference(self, traces, channel_indices):
        # Let's do the case with group_indices equal None as that is easy
        if self.group_indices is None:
            if self.reference == "global":
                if self.ref_channel_indices is None:
                    shift = self.operator_func(traces, axis=1, keepdims=True)
                else:
                    shift = self.operator_func(traces[:, self.ref_channel_indices], axis=1, keepdims=True)
                re_referenced_traces = traces[:, channel_indices] - shift
            elif self.reference == "single":
                # single channel -> no need of operator
                shift = traces[:, self.ref_channel_indices]
                re_referenced_traces = traces[:, channel_indices] - shift
            else:  # then it must be local
                if self.operator == "median":
                    channel_indices_array = np.arange(traces.shape[1])[channel_indices]
                    re_referenced_traces = np.zeros((traces.shape[0], len(channel_indices_array)), dtype="float32")
                    for i, channel_index in enumerate(channel_indices_array):
                        channel_neighborhood = np.nonzero(self.local_kernel[channel_index])[0]
                        if channel_neighborhood.size == 0:
                            # No neighbor was found at init time, the channel is left unreferenced
                            re_referenced_traces[:, i] = traces[:, channel_index]
                            continue
                        channel_shift = self.operator_func(traces[:, channel_neighborhood], axis=1)
                        re_referenced_traces[:, i] = traces[:, channel_index] - channel_shift
                else:  # then it must be local average, use local_kernel
                    re_referenced_traces = (
                        traces[:, channel_indices] - traces.dot(self.local_kernel.T)[:, channel_indices]
                    )
            if np.issubdtype(self.dtype, np.integer):
                np.round(re_referenced_traces, out=re_referenced_traces)
            return re_referenced_traces.astype(self.dtype, copy=False)

        # Then the old implementation for backwards compatibility that supports grouping
        else:
            sliced_channel_indices = np.arange(traces.shape[1])
            if channel_indices is not None:
                sliced_channel_indices = sliced_channel_indices[channel_indices]

            re_referenced_traces = np.zeros((traces.shape[0], sliced_channel_indices.size))
            for group_index, selected_indices_in_group, all_group_indices in self.slice_groups(sliced_channel_indices):
                (out_indices,) = np.nonzero(np.isin(sliced_channel_indices, selected_indices_in_group))
                in_group_traces = traces[:, selected_indices_in_group]

                if self.reference == "global":
                    if self.ref_channel_indices is None:
                        ref_indices = all_group_indices  # reference each group to its own channels
                    else:
                        ref_indices = self.ref_channel_indices[group_index]  # per-group reference set
                    shift = self.operator_func(traces[:, ref_indices], axis=1, keepdims=True)
                    re_referenced_traces[:, out_indices] = in_group_traces - shift
                else:
                    # single (as local is not allowed for groups)
                    shift = self.operator_func(
                        traces[:, [self.ref_channel_indices[group_index]]], axis=1, keepdims=True
                    )
                    re_referenced_traces[:, out_indices] = in_group_traces - shift

            return re_referenced_traces.astype(self.dtype, copy=False)

    def slice_groups(self, channel_indices):
        """
        Slice the channel indices into groups. This is used to apply the common reference to groups of channels.

        Parameters
        ----------
        channel_indices : array-like
            The channel indices to be sliced

        Returns
        -------
        zip with:
            * group_index: The index of the group
            * selected_channels: The selected channel indices in the group
            * group_channels: The channels indices in the group
        """
        selected_channels = []
        group_channels = []
        group_indices = []

        assert self.group_indices is not None, "No groups to slice"
        for group_index, chanel_indices in enumerate(self.group_indices):
            selected_indices = [ind for ind in channel_indices if ind in chanel_indices]
            # if no channels are in a group, do not return the group
            if len(selected_indices) > 0:
                group_channels.append(chanel_indices)
                selected_channels.append(selected_indices)
                group_indices.append(group_index)
        return zip(group_indices, selected_channels, group_channels)


common_reference = define_function_handling_dict_from_class(
    source_class=CommonReferenceRecording, name="common_reference"
)
