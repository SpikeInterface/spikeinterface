import numpy as np

from probeinterface import ProbeGroup
from .baserecording import BaseRecording, BaseRecordingSegment


class ChannelsAggregationRecording(BaseRecording):
    """
    Class that handles aggregating channels from different recordings, e.g. from different channel groups.

    Annotations shared by all the recordings, meaning present in every recording and with the same value
    everywhere, are propagated to the aggregated recording. All other annotations are dropped.

    Do not use this class directly but use `si.aggregate_channels(...)`

    Parameters
    ----------
    recording_list_or_dict : list or dict
        The list or dictionary of recordings to aggregate.
    renamed_channel_ids : list, optional
        The new channel ids for the aggregated recording. If None, default unique consecutive ids are used.

    """

    def __init__(self, recording_list_or_dict=None, renamed_channel_ids=None):
        if isinstance(recording_list_or_dict, dict):
            recording_list = list(recording_list_or_dict.values())
            recording_ids = list(recording_list_or_dict.keys())
        elif isinstance(recording_list_or_dict, list):
            recording_list = recording_list_or_dict
            recording_ids = range(len(recording_list))
        else:
            raise TypeError(
                "`aggregate_channels` only accepts a list of recordings or a dict whose values are all recordings."
            )

        self._recordings = recording_list
        aggregation_key = np.concatenate(
            [
                np.asarray([recording_id] * recording.get_num_channels())
                for recording_id, recording in zip(recording_ids, recording_list)
            ]
        )

        self._perform_consistency_checks()
        sampling_frequency = recording_list[0].get_sampling_frequency()
        dtype = recording_list[0].get_dtype()
        num_segments = recording_list[0].get_num_segments()

        # Generate a default list of channel ids that are unique and consecutive numbers as strings.
        num_all_channels = sum(rec.get_num_channels() for rec in recording_list)
        if renamed_channel_ids is not None:
            assert len(np.unique(renamed_channel_ids)) == num_all_channels, (
                "'renamed_channel_ids' doesn't have the right size or has duplicates!"
            )
            channel_ids = list(renamed_channel_ids)
        else:
            # Explicitly check if all channel_ids arrays are either all integers or all strings.
            all_ids_are_int_dtype = all(np.issubdtype(rec.channel_ids.dtype, np.integer) for rec in recording_list)
            all_ids_are_str_dtype = all(np.issubdtype(rec.channel_ids.dtype, np.str_) for rec in recording_list)

            all_ids_have_same_dtype = all_ids_are_int_dtype or all_ids_are_str_dtype
            if all_ids_have_same_dtype:
                combined_ids = np.concatenate([rec.channel_ids for rec in recording_list])
                all_channel_ids_are_unique = np.unique(combined_ids).size == num_all_channels

            if all_ids_have_same_dtype and all_channel_ids_are_unique:
                channel_ids = combined_ids
            else:
                # If IDs are not unique or not of the same type, use default as stringify IDs
                default_channel_ids = [str(i) for i in range(num_all_channels)]
                channel_ids = default_channel_ids

        BaseRecording.__init__(self, sampling_frequency, channel_ids, dtype)

        property_keys = recording_list[0].get_property_keys()
        property_dict = {}
        for prop_name in property_keys:
            if all([prop_name in rec.get_property_keys() for rec in recording_list]):
                for i_r, rec in enumerate(recording_list):
                    prop_value = rec.get_property(prop_name)
                    if i_r == 0:
                        property_dict[prop_name] = prop_value
                    else:
                        try:
                            property_dict[prop_name] = np.concatenate(
                                (property_dict[prop_name], rec.get_property(prop_name))
                            )
                        except Exception:
                            print(f"Skipping property '{prop_name}' for shape inconsistency")
                            del property_dict[prop_name]
                            break

        property_dict["aggregation_key"] = aggregation_key
        for prop_name, prop_values in property_dict.items():
            self.set_property(key=prop_name, values=prop_values)

        # Propagate the annotations that are shared by the recordings. An annotation is shared when every
        # recording carries it and all of them agree on its value. Anything else is dropped, which is the
        # same rule used by `UnitsAggregationSorting` in unitsaggregationsorting.py.
        for annotation_name in recording_list[0].get_annotation_keys():
            if not all(annotation_name in rec.get_annotation_keys() for rec in recording_list):
                continue
            values = [rec.get_annotation(annotation_name, copy=False) for rec in recording_list]
            try:
                # `np.array_equal` gives a single bool for scalars, strings and arrays alike. Values it
                # cannot compare (e.g. ragged object arrays) raise, and are then treated as not shared.
                all_values_are_equal = all(np.array_equal(value, values[0]) for value in values[1:])
            except Exception:
                all_values_are_equal = False
            if all_values_are_equal:
                # take a copy so the aggregate does not share mutable state with its first child
                self.set_annotation(annotation_name, recording_list[0].get_annotation(annotation_name), overwrite=True)

        # Aggregate probe information
        all_probegroups = [rec.get_probegroup() for rec in recording_list if rec.has_probe()]
        if len(all_probegroups) == len(recording_list):
            # Now make a new probegroup with all probes and set global device channel indices
            probegroup_agg = ProbeGroup()
            for probegroup in all_probegroups:
                for probe in probegroup.probes:
                    probegroup_agg.add_probe(probe.copy())
            probegroup_agg.set_global_device_channel_indices(np.arange(num_all_channels))
            # contact positions are already checked to be unique above; probe bounding
            # boxes may overlap when aggregating channels split from a single probe
            self.set_probegroup(probegroup_agg, check_overlap=False)
        elif len(all_probegroups) > 0 and len(all_probegroups) < len(recording_list):
            raise ValueError(
                "Some recordings have probes while others do not. Cannot aggregate recordings with inconsistent probe information."
            )

        # finally add segments, we need a channel mapping
        ch_id = 0
        channel_map = {}
        for r_i, recording in enumerate(recording_list):
            single_channel_ids = recording.get_channel_ids()
            single_channel_indices = recording.ids_to_indices(single_channel_ids)
            for chan_id, chan_idx in zip(single_channel_ids, single_channel_indices):
                channel_map[ch_id] = {"recording_id": r_i, "channel_index": chan_idx}
                ch_id += 1

        for i_seg in range(num_segments):
            parent_segments = [rec.segments[i_seg] for rec in recording_list]
            sub_segment = ChannelsAggregationRecordingSegment(channel_map, parent_segments)
            self.add_recording_segment(sub_segment)

        self._kwargs = {"recording_list_or_dict": recording_list, "renamed_channel_ids": renamed_channel_ids}

    @classmethod
    def _handle_kwargs_backward_compatibility(cls, old_kwargs, full_dict):
        """
        Fix backward compatibility issues with `recording_list' argument,
        which is renamed to `recording_list_or_dict'.
        """
        if "recording_list" in old_kwargs:
            new_kwargs = old_kwargs.copy()
            new_kwargs["recording_list_or_dict"] = new_kwargs.pop("recording_list")
        else:
            new_kwargs = old_kwargs
        return new_kwargs

    @property
    def recordings(self):
        return self._recordings

    def _perform_consistency_checks(self):

        # Check for consistent sampling frequency across recordings
        sampling_frequencies = [rec.get_sampling_frequency() for rec in self.recordings]
        sampling_frequency = sampling_frequencies[0]
        consistent_sampling_frequency = all(sampling_frequency == sf for sf in sampling_frequencies)
        if not consistent_sampling_frequency:
            raise ValueError(f"Inconsistent sampling frequency among recordings: {sampling_frequencies}")

        # Check for consistent number of segments across recordings
        num_segments_list = [rec.get_num_segments() for rec in self.recordings]
        num_segments = num_segments_list[0]
        consistent_num_segments = all(num_segments == ns for ns in num_segments_list)
        if not consistent_num_segments:
            raise ValueError(f"Inconsistent number of segments among recordings: {num_segments_list}")

        # Check for consistent data type across recordings
        data_types = [rec.get_dtype() for rec in self.recordings]
        dtype = data_types[0]
        consistent_dtype = all(dtype == dt for dt in data_types)
        if not consistent_dtype:
            raise ValueError(f"Inconsistent data type among recordings: {data_types}")

        # Check for consistent number of samples across recordings for each segment
        for segment_index in range(num_segments):
            num_samples_list = [rec.get_num_samples(segment_index=segment_index) for rec in self.recordings]
            num_samples = num_samples_list[0]
            consistent_num_samples = all(num_samples == ns for ns in num_samples_list)
            if not consistent_num_samples:
                raise ValueError(
                    f"Inconsistent number of samples in segment {segment_index} among recordings: {num_samples_list}"
                )


class ChannelsAggregationRecordingSegment(BaseRecordingSegment):
    """
    Class to return a aggregated segment traces.
    """

    def __init__(self, channel_map, parent_segments):
        parent_segment0 = parent_segments[0]
        times_kargs0 = parent_segment0.get_times_kwargs()
        if times_kargs0["time_vector"] is None:
            for ps in parent_segments:
                assert ps.get_times_kwargs()["time_vector"] is None, "All segments should not have times set"
        else:
            for ps in parent_segments:
                assert ps.get_times_kwargs()["t_start"] == times_kargs0["t_start"], (
                    "All segments should have the same t_start"
                )

        BaseRecordingSegment.__init__(self, **times_kargs0)
        self._channel_map = channel_map
        self._parent_segments = parent_segments

    def get_num_samples(self) -> int:
        # num samples are all the same
        return self._parent_segments[0].get_num_samples()

    def get_traces(
        self,
        start_frame: int | None = None,
        end_frame: int | None = None,
        channel_indices: list | slice | None = None,
    ) -> np.ndarray:
        return_all_channels = False
        if channel_indices is None:
            return_all_channels = True
        elif isinstance(channel_indices, slice):
            if channel_indices == slice(None, None, None):
                return_all_channels = True

        traces = []
        if not return_all_channels:
            if isinstance(channel_indices, slice):
                # in case channel_indices is slice, it has step 1
                step = channel_indices.step if channel_indices.step is not None else 1
                channel_indices = list(range(channel_indices.start, channel_indices.stop, step))
            recording_id_channels_map = {}
            recording_id_positions_map = {}
            for position, channel_idx in enumerate(channel_indices):
                recording_id = self._channel_map[channel_idx]["recording_id"]
                channel_index_recording = self._channel_map[channel_idx]["channel_index"]
                if recording_id not in recording_id_channels_map:
                    recording_id_channels_map[recording_id] = []
                    recording_id_positions_map[recording_id] = []
                recording_id_channels_map[recording_id].append(channel_index_recording)
                recording_id_positions_map[recording_id].append(position)
            for recording_id, channel_indices_recording in recording_id_channels_map.items():
                segment = self._parent_segments[recording_id]
                traces_recording = segment.get_traces(
                    channel_indices=channel_indices_recording, start_frame=start_frame, end_frame=end_frame
                )
                traces.append(traces_recording)
            # traces are grouped by source recording: put the columns back in the requested order
            positions = np.concatenate(list(recording_id_positions_map.values()))
            if np.any(positions[1:] < positions[:-1]):
                return np.concatenate(traces, axis=1)[:, np.argsort(positions)]
        else:
            for segment in self._parent_segments:
                traces_all_recording = segment.get_traces(
                    channel_indices=channel_indices, start_frame=start_frame, end_frame=end_frame
                )
                traces.append(traces_all_recording)
        return np.concatenate(traces, axis=1)


def aggregate_channels(
    recording_list_or_dict=None,
    renamed_channel_ids=None,
):
    """
    Aggregates channels of multiple recording into a single recording object

    Parameters
    ----------
    recording_list_or_dict: list | dict
        List or dict of BaseRecording objects to aggregate.
    renamed_channel_ids: array-like
        If given, channel ids are renamed as provided.

    Returns
    -------
    aggregate_recording: ChannelsAggregationRecording
        The aggregated recording object

    Notes
    -----
    Annotations are propagated only when they are shared by all the recordings, meaning present in every
    recording and with the same value everywhere. Annotations missing from one recording, or with differing
    values, are dropped.
    """

    return ChannelsAggregationRecording(recording_list_or_dict, renamed_channel_ids)
