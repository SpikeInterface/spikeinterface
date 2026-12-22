import warnings
import importlib.util
from typing import Literal

import numpy as np

from spikeinterface.core.base import BaseExtractor, unit_period_dtype
from spikeinterface.core.basesorting import BaseSorting
from spikeinterface.core.numpyextractors import NumpySorting

numba_spec = importlib.util.find_spec("numba")
if numba_spec is not None:
    HAVE_NUMBA = True
    # Instead of importing numba directly at the module level
    # like we do in lazily imported submodules, here in `core`
    # we defer the import of numba until the very last moment,
    # to keep the import time of `spikeinterface.core` low.
else:
    HAVE_NUMBA = False


def spike_vector_to_spike_trains(spike_vector: list[np.array], unit_ids: np.array) -> dict[dict[str, np.array]]:
    """
    Computes all spike trains for all units/segments from a spike vector list.

    Internally calls numba if numba is installed.

    Parameters
    ----------
    spike_vector: list[np.ndarray]
        List of spike vectors optained with sorting.to_spike_vector(concatenated=False)
    unit_ids: np.array
        Unit ids

    Returns
    -------
    spike_trains: dict[dict]:
        A dict containing, for each segment, the spike trains of all units
        (as a dict: unit_id --> spike_train).
    """

    if HAVE_NUMBA:
        vector_to_list_of_spiketrain = get_numba_vector_to_list_of_spiketrain()
    else:
        vector_to_list_of_spiketrain = vector_to_list_of_spiketrain_numpy

    num_units = unit_ids.size
    spike_trains = {}
    for segment_index, spikes in enumerate(spike_vector):
        sample_indices = np.array(spikes["sample_index"]).astype(np.int64, copy=False)
        unit_indices = np.array(spikes["unit_index"]).astype(np.int64, copy=False)
        list_of_spiketrains = vector_to_list_of_spiketrain(sample_indices, unit_indices, num_units)
        spike_trains[segment_index] = dict(zip(unit_ids, list_of_spiketrains))

    return spike_trains


def spike_vector_to_indices(spike_vector: list[np.array], unit_ids: np.array, absolute_index: bool = False):
    """
    Similar to spike_vector_to_spike_trains but instead having the spike_trains (aka spike times) return
    spike indices by segment and units.

    This is useful to split back other unique vector like "spike_amplitudes", "spike_locations" into dict of dict
    Internally calls numba if numba is installed.

    Parameters
    ----------
    spike_vector: list[np.ndarray]
        List of spike vectors optained with sorting.to_spike_vector(concatenated=False)
    unit_ids: np.array
        Unit ids
    absolute_index: bool, default False
        It True, return absolute spike indices. If False, spike indices are relative to the segment.
        When a unique spike vector is used,  then absolute_index should be True.
        When a list of spikes per segment is used, then absolute_index should be False.

    Returns
    -------
    spike_indices: dict[dict]:
        A dict containing, for each segment, the spike indices of all units
        (as a dict: unit_id --> index).
    """

    if HAVE_NUMBA:
        vector_to_list_of_spiketrain = get_numba_vector_to_list_of_spiketrain()
    else:
        vector_to_list_of_spiketrain = vector_to_list_of_spiketrain_numpy

    num_units = unit_ids.size
    spike_indices = {}

    total_spikes = 0
    for segment_index, spikes in enumerate(spike_vector):
        indices = np.arange(spikes.size, dtype=np.int64)
        if absolute_index:
            indices += total_spikes
            total_spikes += spikes.size
        unit_indices = np.array(spikes["unit_index"]).astype(np.int64, copy=False)
        list_of_spike_indices = vector_to_list_of_spiketrain(indices, unit_indices, num_units)

        spike_indices[segment_index] = dict(zip(unit_ids, list_of_spike_indices))

    return spike_indices


def vector_to_list_of_spiketrain_numpy(sample_indices, unit_indices, num_units):
    """
    Slower implementation of vetor_to_dict using numpy boolean mask.
    This is for one segment.
    """
    spike_trains = []
    for u in range(num_units):
        spike_trains.append(sample_indices[unit_indices == u])
    return spike_trains


def get_numba_vector_to_list_of_spiketrain():
    if hasattr(get_numba_vector_to_list_of_spiketrain, "_cached_numba_function"):
        return get_numba_vector_to_list_of_spiketrain._cached_numba_function

    from numba import jit

    @jit(nopython=True, nogil=True, cache=False)
    def vector_to_list_of_spiketrain_numba(sample_indices, unit_indices, num_units):
        """
        Fast implementation of vector_to_dict using numba loop.
        This is for one segment.
        """
        num_spikes = sample_indices.size
        num_spike_per_units = np.zeros(num_units, dtype=np.int32)
        for s in range(num_spikes):
            num_spike_per_units[unit_indices[s]] += 1

        spike_trains = []
        for u in range(num_units):
            spike_trains.append(np.empty(num_spike_per_units[u], dtype=np.int64))

        current_x = np.zeros(num_units, dtype=np.int64)
        for s in range(num_spikes):
            unit_index = unit_indices[s]
            spike_trains[unit_index][current_x[unit_index]] = sample_indices[s]
            current_x[unit_index] += 1

        return spike_trains

    # Cache the compiled function
    get_numba_vector_to_list_of_spiketrain._cached_numba_function = vector_to_list_of_spiketrain_numba

    return vector_to_list_of_spiketrain_numba


def _numba_can_reorder(dtype: np.dtype) -> bool:
    """
    Whether the numba counting sort can handle this spike-vector dtype.

    The kernel moves each record as raw bytes, so any field works except Python objects, whose references
    can't be safely copied except through the Python interpreter. It reads `unit_index` and `segment_index`,
    so these must be integers in native byte order.
    """
    names = dtype.names
    if names is None or dtype.hasobject:
        return False
    return all(
        name in names and dtype.fields[name][0].kind in "iu" and dtype.fields[name][0].isnative
        for name in ("unit_index", "segment_index")
    )


def reorder_spike_vector_by_unit_and_segment(
    spike_vector: np.ndarray,
    num_units: int,
    num_segments: int,
    unit_major: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Stable reorder of a spike vector so that each (unit_index, segment_index) group is contiguous.

    Each spike is assigned to one of `num_units * num_segments` buckets, and the spikes are stably
    sorted by bucket. `unit_major` selects which of the two nestings to use:

      * True  -> bucket = unit_index * num_segments + segment_index, i.e. each unit's spiketrain is
                 compact in memory, and within a unit each segment is compact.
      * False -> bucket = segment_index * num_units + unit_index, i.e. each segment is compact, and
                 within a segment each unit is compact.

    The sort is stable, so any ordering already present in `spike_vector` carries over to each
    bucket. In particular, since a spike vector is sample_index-ascending within each segment, and
    every bucket lies inside a single segment, every bucket of the output is sample_index-ascending.

    Internally calls numba if numba is installed, in which case this is a counting sort running in
    O(num_spikes), adapted from Cormen, Leiserson, Rivest and Stein (CLRS) chapter 8.2. The numpy
    fallback is a stable (radix) argsort on the bucket.

    Parameters
    ----------
    spike_vector : np.ndarray or array-like
        Structured array with integer "unit_index" and "segment_index" fields, in any order and of
        any width. Any other fields (e.g. the "channel_index" that
        `to_spike_vector(main_channel_indices=...)` adds) are carried through to the output.
        Object fields force the slower numpy path.
        Anything array-like is accepted and materialised with `np.asarray`, so lazily-backed spike
        vectors work, at the cost of being read into memory.
    num_units : int
        The number of units. Every `unit_index` must be in [0, num_units).
    num_segments : int
        The number of segments. Every `segment_index` must be in [0, num_segments).
    unit_major : bool, default: True
        Whether unit_index or segment_index is the major key. See above.

    Returns
    -------
    ordered_spike_vector : np.ndarray
        Structured array of the same dtype and length as `spike_vector`, with the spikes grouped
        by bucket.
    order : np.ndarray
        1d int64 array such that `spike_vector[order]` equals `ordered_spike_vector`.
    counts : np.ndarray
        1d int64 array of length `num_units * num_segments`, the number of spikes in each bucket,
        in bucket order.
    """
    # Materialise anything array-like (e.g. a lazily zarr-backed spike vector).
    spike_vector = np.asarray(spike_vector)

    num_units, num_segments = int(num_units), int(num_segments)
    if num_units < 0 or num_segments < 0:
        raise ValueError(f"`num_units` and `num_segments` must not be negative; got {num_units} and {num_segments}.")
    num_buckets = num_units * num_segments

    # Both nestings are just a linear combination of unit_index and segment_index:
    # bucket = unit_index * unit_stride + segment_index * segment_stride
    unit_stride, segment_stride = (num_segments, 1) if unit_major else (1, num_units)

    num_spikes = spike_vector.size
    if num_spikes == 0:
        return (
            np.empty(0, dtype=spike_vector.dtype),
            np.empty(0, dtype=np.int64),
            np.zeros(num_buckets, dtype=np.int64),
        )

    out_of_range_error = (
        f"`spike_vector` has a unit_index outside [0, {num_units}) or a segment_index outside [0, {num_segments})."
    )

    # If the spike vector has object fields, or unit_index and segment_index fields
    # that aren't native-order integers, we have to use numpy.
    # Otherwise, we can use the numba kernel.
    if HAVE_NUMBA and _numba_can_reorder(spike_vector.dtype):
        reorder_spike_vector = get_numba_reorder_spike_vector()

        spike_vector = np.ascontiguousarray(spike_vector)
        ordered_spike_vector = np.empty(num_spikes, dtype=spike_vector.dtype)
        order = np.empty(num_spikes, dtype=np.int64)
        counts = np.empty(num_buckets, dtype=np.int64)

        # The kernel only moves whole records, so it gets them as opaque bytes and never has to
        # understand the other fields (numba can't compile some of them, e.g. float16).
        record_bytes = np.dtype([("bytes", "uint8", (spike_vector.dtype.itemsize,))])
        in_range = reorder_spike_vector(
            spike_vector.view(record_bytes),
            spike_vector["unit_index"],
            spike_vector["segment_index"],
            unit_stride,
            segment_stride,
            num_buckets,
            ordered_spike_vector.view(record_bytes),
            order,
            counts,
        )
        if not in_range:
            raise ValueError(out_of_range_error)
        return ordered_spike_vector, order, counts

    # numpy fallback: a stable argsort by bucket is equivalent to the counting sort above.
    # Widen to int64 first so narrow index fields (e.g. int8) don't overflow when multiplied by the stride.
    unit_index = spike_vector["unit_index"].astype(np.int64, copy=False)
    segment_index = spike_vector["segment_index"].astype(np.int64, copy=False)
    bucket_index = unit_index * unit_stride + segment_index * segment_stride

    # Must be checked before narrowing: a negative or oversized bucket would silently wrap.
    if bucket_index.min() < 0 or bucket_index.max() >= num_buckets:
        raise ValueError(out_of_range_error)

    counts = np.bincount(bucket_index, minlength=num_buckets).astype(np.int64, copy=False)

    # Narrow the bucket to the smallest dtype that fits. This saves memory but also time:
    # The cost of the radix sort that follows scales with the width of the key,
    bucket_index = bucket_index.astype(np.min_scalar_type(num_buckets - 1), copy=False)

    order = np.argsort(bucket_index, kind="stable")  # radix sort, because of integer key
    ordered_spike_vector = spike_vector[order]
    return ordered_spike_vector, order, counts


def get_numba_reorder_spike_vector():
    if hasattr(get_numba_reorder_spike_vector, "_cached_numba_function"):
        return get_numba_reorder_spike_vector._cached_numba_function

    from numba import jit

    @jit(nopython=True, nogil=True, cache=False)
    def reorder_spike_vector_numba(
        spike_vector,
        unit_index,
        segment_index,
        unit_stride,
        segment_stride,
        num_buckets,
        ordered_spike_vector,
        order,
        counts,
    ):
        """
        Stable counting-sort of a structured spike vector by (unit, segment).

        `spike_vector` and `ordered_spike_vector` hold each record as opaque bytes, so the kernel is the same
        whatever the fields. `unit_index` and `segment_index` are the field views (i.e., zero-copy, strided)
        of the spike vector. They can be of any integer dtype, so they are widened to int64 to keep narrow
        fields from overflowing the bucket arithmetic.
        Rows move as whole records (`ordered_spike_vector[pos] = spike_vector[i]`), so every field travels
        with its spike.

        Each spike's bucket is derived on the fly as
        `unit_index * unit_stride + segment_index * segment_stride`, so no bucket array is needed.

        Two O(N) passes:
          1. histogram the buckets into `counts`,
          2. cumulative-sum to per-bucket write positions, then scatter each
             record of `spike_vector` to its destination in `ordered_spike_vector` and record the
             source index in `order` so that ``spike_vector[order] == ordered_spike_vector``.

        `ordered_spike_vector`, `order` and `counts` are filled in place.

        Stability: within each bucket, rows keep their input order, so any
        ordering already present in `spike_vector` (e.g. ascending sample_index
        within a (segment, unit) group) carries over to `ordered_spike_vector`.

        Returns False if any spike falls outside [0, num_buckets),
        in which case the outputs are meaningless; True otherwise.
        """
        num_spikes = spike_vector.shape[0]

        # Pass 1: histogram the buckets and do bounds-check (free! we already have to make the pass)
        for b in range(num_buckets):
            counts[b] = 0
        for i in range(num_spikes):
            bucket = np.int64(unit_index[i]) * unit_stride + np.int64(segment_index[i]) * segment_stride
            if bucket < 0 or bucket >= num_buckets:
                return False
            counts[bucket] += 1

        # Exclusive prefix sum, giving the write cursor of each bucket. This is kept in a separate
        # buffer so that `counts` survives as the per-bucket sizes, which the caller needs.
        write_pos = np.empty(num_buckets, dtype=np.int64)
        running = 0
        for b in range(num_buckets):
            write_pos[b] = running
            running += counts[b]

        # Pass 2: scatter each spike into its bucket, recording where it came from.
        for i in range(num_spikes):
            bucket = np.int64(unit_index[i]) * unit_stride + np.int64(segment_index[i]) * segment_stride
            pos = write_pos[bucket]
            ordered_spike_vector[pos] = spike_vector[i]
            order[pos] = i
            write_pos[bucket] = pos + 1

        return True

    # Cache the compiled function
    get_numba_reorder_spike_vector._cached_numba_function = reorder_spike_vector_numba

    return reorder_spike_vector_numba


# stratified sampling (isi / amplitude / pca distance ? )
def random_spikes_selection(
    sorting: BaseSorting,
    num_samples: list[int] | None = None,
    method: Literal["uniform", "all", "percentage", "maximum_rate"] = "uniform",
    max_spikes_per_unit: int = 500,
    margin_size: int | None = None,
    seed: int | None = None,
    percentage: float | None = None,
    maximum_rate: float | None = None,
):
    """
    This replaces `select_random_spikes_uniformly()`.
    Random spikes selection of spike across per units.
    Can optionally avoid spikes on segment borders if
    margin_size is not None.

    Parameters
    ----------
    sorting: BaseSorting
        The sorting object
    num_samples: list[int] | None, default: None
        The number of samples per segment.
        Can be retrieved from recording with
        num_samples = [recording.get_num_samples(seg_index) for seg_index in range(recording.get_num_segments())]
    method: "uniform" | "percentage" | "maximum_rate" | "all" , default: "uniform"
        Method to select spikes: "uniform" randomly up to max_spikes_per_unit, "percentage" selects a fraction of spikes, and "maximum_rate" limits selection by spike rate over time.
    max_spikes_per_unit: int, default: 500
        The maximum number of spikes per units
    margin_size: None | int, default: None
        A margin on each border of segments to avoid border spikes
    seed: None | int, default: None
        A seed for random generator
    percentage: float | None, default: None
        In case of `percentage` method. The proportion of spikes per units.
    maximum_rate: float | None, default: None
        In case of `maximum_rate` method. The cap rate per units.

    Returns
    -------
    random_spikes_indices: np.array
        Selected spike indices corresponding to the sorting spike vector.
    """
    rng_methods = ("uniform", "percentage", "maximum_rate")

    if method == "all":
        spikes = sorting.to_spike_vector()
        random_spikes_indices = np.arange(spikes.size)

    elif method in rng_methods:
        rng = np.random.default_rng(seed=seed)

        # since un concatenated
        # spikes = [ [ (sample_index, unit_index, segment_index), (), ... ], [ (), ... ]]
        spikes = sorting.to_spike_vector(concatenated=False)
        cum_sizes = np.cumsum([0] + [s.size for s in spikes])

        # this is fast when numba is installed
        spike_indices = spike_vector_to_indices(spikes, sorting.unit_ids, absolute_index=False)

        random_spikes_indices = []
        for unit_index, unit_id in enumerate(sorting.unit_ids):
            all_unit_indices = []
            for segment_index in range(sorting.get_num_segments()):
                # this is local segment index
                inds_in_seg = spike_indices[segment_index][unit_id]
                if margin_size is not None:
                    if num_samples is None:
                        raise ValueError("num_samples must be provided when margin_size is used")

                    local_spikes = spikes[segment_index][inds_in_seg]
                    mask = (local_spikes["sample_index"] >= margin_size) & (
                        local_spikes["sample_index"] < (num_samples[segment_index] - margin_size)
                    )
                    inds_in_seg = inds_in_seg[mask]
                # go back to absolut index
                inds_in_seg_abs = inds_in_seg + cum_sizes[segment_index]
                all_unit_indices.append(inds_in_seg_abs)
            all_unit_indices = np.concatenate(all_unit_indices)

            if method == "uniform":
                rng_size = min(max_spikes_per_unit, all_unit_indices.size)
                selected_unit_indices = rng.choice(all_unit_indices, size=rng_size, replace=False, shuffle=False)

            elif method == "percentage":
                if percentage is None or not (0 < percentage <= 1):
                    raise ValueError("percentage must be in the interval (0, 1]")

                rng_size = min(max_spikes_per_unit, int(all_unit_indices.size * percentage))
                selected_unit_indices = rng.choice(all_unit_indices, size=rng_size, replace=False, shuffle=False)

            elif method == "maximum_rate":
                if maximum_rate is None:
                    raise ValueError("maximum_rate must be defined")

                t_duration = np.sum(get_segment_durations(sorting)[0])
                rng_size = min(int(t_duration * maximum_rate), max_spikes_per_unit, all_unit_indices.size)
                selected_unit_indices = rng.choice(all_unit_indices, size=rng_size, replace=False, shuffle=False)

            random_spikes_indices.append(selected_unit_indices)

        if len(random_spikes_indices) > 0:
            random_spikes_indices = np.concatenate(random_spikes_indices)
        else:
            # a sorting with no unit is valid, np.concatenate would raise on the empty list
            random_spikes_indices = np.zeros(0, dtype="int64")
        random_spikes_indices = np.sort(random_spikes_indices)

    else:
        raise ValueError(f"random_spikes_selection(): method must be 'all' or any in {', '.join(rng_methods)}")

    return random_spikes_indices


def select_sorting_periods_mask(sorting: BaseSorting, periods):
    """
    Returns a boolean mask for the spikes in the sorting object, restricted to the given periods of dtype unit_period_dtype.

    Parameters
    ----------
    sorting : BaseSorting
        The sorting object.
    periods : numpy.array of unit_period_dtype
        Periods (segment_index, start_sample_index, end_sample_index, unit_index)
        on which to restrict the sorting.

    Returns
    -------
    numpy.array
        A boolean mask of the spikes in the sorting object, with True for spikes within the specified periods.
    """
    spike_vector = sorting.to_spike_vector()
    keep_mask = np.zeros(len(spike_vector), dtype=bool)
    all_global_indices = sorting.get_spike_vector_to_indices()
    for segment_index in range(sorting.get_num_segments()):
        global_indices_segment = all_global_indices[segment_index]
        # filter periods by segment
        periods_in_segment = periods[periods["segment_index"] == segment_index]
        for unit_index, unit_id in enumerate(sorting.unit_ids):
            # filter by unit index
            periods_for_unit = periods_in_segment[periods_in_segment["unit_index"] == unit_index]
            if len(periods_for_unit) == 0:
                continue
            global_indices = global_indices_segment[unit_id]
            spiketrain = spike_vector["sample_index"][global_indices]
            # the spike train is sorted, so the spikes in [start, end) of each period are one slice of it
            starts = np.searchsorted(spiketrain, periods_for_unit["start_sample_index"])
            ends = np.searchsorted(spiketrain, periods_for_unit["end_sample_index"])
            for start, end in zip(starts, ends):
                keep_mask[global_indices[start:end]] = True
    return keep_mask


def merge_overlapping_periods(periods):
    """
    Merge each unit's overlapping or abutting periods within a segment, so that its periods are disjoint.

    Parameters
    ----------
    periods : numpy.array of unit_period_dtype
        The periods to merge.

    Returns
    -------
    numpy.array of unit_period_dtype
        The input itself if no periods overlap or abut, otherwise the merged periods,
        sorted by segment, unit and start.
    """
    num_periods = len(periods)
    segment_index = np.concatenate([periods["segment_index"]] * 2)
    unit_index = np.concatenate([periods["unit_index"]] * 2)
    sample_index = np.concatenate([periods["start_sample_index"], periods["end_sample_index"]])
    steps = np.repeat([1, -1], num_periods)
    # count the periods covering each start and end; a start sorts before an end at the same sample
    order = np.lexsort((-steps, sample_index, unit_index, segment_index))
    steps = steps[order]
    coverage = np.cumsum(steps)
    # a merged period starts where the count rises from 0 and ends where it falls back to 0
    is_start = (steps == 1) & (coverage == 1)
    is_end = coverage == 0
    num_merged = np.count_nonzero(is_start)
    if num_merged == num_periods:
        return periods
    merged_periods = np.zeros(num_merged, dtype=unit_period_dtype)
    merged_periods["segment_index"] = segment_index[order][is_start]
    merged_periods["unit_index"] = unit_index[order][is_start]
    merged_periods["start_sample_index"] = sample_index[order][is_start]
    merged_periods["end_sample_index"] = sample_index[order][is_end]
    return merged_periods


def cast_periods_to_unit_period_dtype(periods):
    """
    Return periods as an array of unit_period_dtype, with each unit's overlapping or abutting
    periods within a segment merged (see `merge_overlapping_periods`).
    """
    if not periods.dtype == unit_period_dtype:
        if periods.ndim != 2 or periods.shape[1] != 4:
            raise ValueError(
                "If periods is not of dtype unit_period_dtype, it must be a 2D array with shape (num_periods, 4)"
            )
        warnings.warn(
            "periods is not of dtype unit_period_dtype. Assuming fields are in order: "
            "(segment_index, start_sample_index, end_sample_index, unit_index).",
            UserWarning,
        )
        # convert to structured array
        periods_converted = np.empty(periods.shape[0], dtype=unit_period_dtype)
        periods_converted["segment_index"] = periods[:, 0]
        periods_converted["start_sample_index"] = periods[:, 1]
        periods_converted["end_sample_index"] = periods[:, 2]
        periods_converted["unit_index"] = periods[:, 3]
        periods = periods_converted
    else:
        required = set(np.dtype(unit_period_dtype).names)
        if not required.issubset(periods.dtype.names):
            raise ValueError(f"Period must have the following fields: {required}")
    return merge_overlapping_periods(periods)


def select_sorting_periods(sorting: BaseSorting, periods) -> BaseSorting:
    """
    Returns a new sorting object, restricted to the given periods of dtype unit_period_dtype.

    Parameters
    ----------
    periods : numpy.ndarray
        Periods (segment_index, start_sample_index, end_sample_index, unit_index)
        on which to restrict the sorting. Periods can be either a numpy array of unit_period_dtype
        or an array with (num_periods, 4) shape. In the latter case, the fields are assumed to be
        in the order: segment_index, start_sample_index, end_sample_index, unit_index.

    Returns
    -------
    BaseSorting
        A new sorting object with only samples between start_sample_index and end_sample_index
        for the given segment_index. It has the same segments, properties, annotations, registered
        recording and times as the input sorting.
    """
    from spikeinterface.core.numpyextractors import NumpySorting

    if periods is not None:
        if not isinstance(periods, np.ndarray):
            raise ValueError("periods must be a numpy array")
        periods = cast_periods_to_unit_period_dtype(periods)

        spike_vector = sorting.to_spike_vector()
        keep_mask = select_sorting_periods_mask(sorting, periods)
        sliced_spike_vector = spike_vector[keep_mask]

        # important: we keep the original unit ids so the unit_index field in spike vector is still valid
        # we also keep the number of segments, because the last ones can be left without spikes
        new_sorting = NumpySorting(
            sliced_spike_vector,
            sampling_frequency=sorting.sampling_frequency,
            unit_ids=sorting.unit_ids,
            num_segments=sorting.get_num_segments(),
        )
        sorting.copy_metadata(new_sorting)
        # not register_recording(): it resets the start times, which would discard a shift_times() of the sorting
        if sorting.has_recording():
            new_sorting._recording = sorting._recording
        for segment, new_segment in zip(sorting.segments, new_sorting.segments):
            new_segment._t_start = segment._t_start
            new_segment._native_t_start = segment._native_t_start
        return new_sorting
    else:
        return sorting


### MERGING ZONE ###
def apply_merges_to_sorting(
    sorting: BaseSorting,
    merge_unit_groups: list[list[int | str]] | list[tuple[int | str]],
    new_unit_ids: list[int | str] | None = None,
    censor_ms: float | None = None,
    return_extra: bool = False,
    new_id_strategy: str = "append",
) -> NumpySorting | tuple[NumpySorting, np.ndarray, list[int | str]]:
    """
    Apply a resolved representation of the merges to a sorting object.

    This function is not lazy and creates a new NumpySorting with a compact spike_vector as fast as possible.

    If `censor_ms` is not None, duplicated spikes violating the `censor_ms` refractory period are removed.

    Optionally, the boolean mask of kept spikes is returned.

    Parameters
    ----------
    sorting : BaseSorting
        The Sorting object to apply merges.
    merge_unit_groups : list of lists/tuples
        A list of lists for every merge group. Each element needs to have at least two elements (two units to merge),
        but it can also have more (merge multiple units at once).
    new_unit_ids : list | None, default: None
        A new unit_ids for merged units. If given, it needs to have the same length as `merge_unit_groups`. If None,
        merged units will have the first unit_id of every lists of merges.
    censor_ms: float | None, default: None
        When applying the merges, should be discard consecutive spikes violating a given refractory per
    return_extra : bool, default: False
        If True, also return also a boolean mask of kept spikes and new_unit_ids.
    new_id_strategy : "append" | "take_first", default: "append"
        The strategy that should be used, if `new_unit_ids` is None, to create new unit_ids.

            * "append" : new_units_ids will be added at the end of max(sorging.unit_ids)
            * "take_first" : new_unit_ids will be the first unit_id of every list of merges

    Returns
    -------
    sorting :  The new Sorting object
        The newly create sorting with the merged units
    keep_mask : numpy.array
        Only returned if return_extra is True. A boolean mask telling which spike from the
        original spike vector has been kept. All True if censor_ms is None, otherwise False
        for spikes removed for violating the refractory period.
    """

    spikes = sorting.to_spike_vector().copy()

    new_unit_ids = generate_unit_ids_for_merge_group(
        sorting.unit_ids, merge_unit_groups, new_unit_ids=new_unit_ids, new_id_strategy=new_id_strategy
    )

    rename_ids = {}
    for i, merge_group in enumerate(merge_unit_groups):
        for unit_id in merge_group:
            rename_ids[unit_id] = new_unit_ids[i]

    all_unit_ids = _get_ids_after_merging(sorting.unit_ids, merge_unit_groups, new_unit_ids)
    all_unit_ids = list(all_unit_ids)

    # The existing remap helper cannot collapse several old unit ids into one new id.
    new_unit_id_to_index = {unit_id: unit_index for unit_index, unit_id in enumerate(all_unit_ids)}
    old_to_new_unit_indices = np.fromiter(
        (new_unit_id_to_index[rename_ids.get(unit_id, unit_id)] for unit_id in sorting.unit_ids),
        dtype=spikes["unit_index"].dtype,
        count=sorting.unit_ids.size,
    )

    if censor_ms is not None:
        keep_mask = np.ones(len(spikes), dtype=bool)
        num_seg = sorting.get_num_segments()
        segment_slices = sorting._get_spike_vector_segment_slices()
        spike_vector_list = [spikes[s0:s1] for s0, s1 in segment_slices]
        spike_indices = spike_vector_to_indices(spike_vector_list, sorting.unit_ids, absolute_index=True)

        rpv = int(sorting.sampling_frequency * censor_ms / 1000.0)
        for group_old_ids in merge_unit_groups:
            for segment_index in range(num_seg):
                group_indices = []
                for unit_id in group_old_ids:
                    group_indices.append(spike_indices[segment_index][unit_id])
                group_indices = np.concatenate(group_indices)
                group_indices = np.sort(group_indices)
                inds = np.flatnonzero(np.diff(spikes["sample_index"][group_indices]) < rpv)
                keep_mask[group_indices[inds + 1]] = False

        spikes = spikes[keep_mask]
    elif return_extra:
        keep_mask = np.ones(len(spikes), dtype=bool)
    else:
        keep_mask = None

    spikes["unit_index"] = old_to_new_unit_indices[spikes["unit_index"]]
    merge_sorting = NumpySorting(spikes, sorting.sampling_frequency, all_unit_ids)
    set_properties_after_merging(merge_sorting, sorting, merge_unit_groups, new_unit_ids=new_unit_ids)

    if return_extra:
        return merge_sorting, keep_mask, new_unit_ids
    else:
        return merge_sorting


def set_properties_after_merging(
    sorting_post_merge: BaseSorting,
    sorting_pre_merge: BaseSorting,
    merge_unit_groups: list[list[int | str]],
    new_unit_ids: list[int | str],
):
    """
    Add properties to the merge sorting object after merging units.
    The properties of the merged units are propagated only if they are the same
    for all units in the merge group.

    Parameters
    ----------
    sorting_post_merge : BaseSorting
        The Sorting object after merging units.
    sorting_pre_merge : BaseSorting
        The Sorting object before merging units.
    merge_unit_groups : list
        The groups of unit ids that were merged.
    new_unit_ids : list
        A list of new unit_ids for each merge.
    """
    prop_keys = sorting_pre_merge.get_property_keys()
    pre_unit_ids = sorting_pre_merge.unit_ids
    post_unit_ids = sorting_post_merge.unit_ids

    untouched_unit_ids = post_unit_ids[np.isin(post_unit_ids, pre_unit_ids) & ~np.isin(post_unit_ids, new_unit_ids)]
    keep_pre_inds = sorting_pre_merge.ids_to_indices(untouched_unit_ids)
    keep_post_inds = sorting_post_merge.ids_to_indices(untouched_unit_ids)

    default_missing_values = BaseExtractor.default_missing_property_values

    for key in prop_keys:
        parent_values = sorting_pre_merge.get_property(key)

        # propagate keep values
        shape = (len(sorting_post_merge.unit_ids),) + parent_values.shape[1:]
        new_values = np.empty(shape=shape, dtype=parent_values.dtype)
        new_values[keep_post_inds] = parent_values[keep_pre_inds]

        skip_property = False
        for new_id, merge_group in zip(new_unit_ids, merge_unit_groups):
            merged_indices = sorting_pre_merge.ids_to_indices(merge_group)
            merge_values = parent_values[merged_indices]
            same_property_values = np.all([np.array_equal(m, merge_values[0]) for m in merge_values[1:]])
            new_index = sorting_post_merge.id_to_index(new_id)
            if same_property_values:
                # and new values only if they are all similar
                new_values[new_index] = merge_values[0]
            elif (not same_property_values) and key == "main_channel_id":
                # Main channel id is special. For now, if there is a disagreement, we take the value of the unit
                # with the most spikes. TODO: overwrite this for analyzer if templates exist.
                num_spikes_per_unit = sorting_pre_merge.count_num_spikes_per_unit(unit_ids=merge_group)
                spike_counts_in_merge_group_order = [num_spikes_per_unit[unit_id] for unit_id in merge_group]
                max_unit_index = np.argmax(spike_counts_in_merge_group_order)
                new_values[new_index] = merge_values[max_unit_index]
            else:
                if parent_values.dtype.kind not in default_missing_values:
                    # if the property doesn't have a default missing value and it is not the same
                    # for all merged units, we skip it
                    skip_property = True
                    break
                else:
                    new_values[new_index] = default_missing_values[parent_values.dtype.kind]
        if not skip_property:
            sorting_post_merge.set_property(key, new_values)

    # set is_merged property
    is_merged = np.ones(len(sorting_post_merge.unit_ids), dtype=bool)
    is_merged[keep_post_inds] = False
    sorting_post_merge.set_property("is_merged", is_merged)


def _get_ids_after_merging(old_unit_ids, merge_unit_groups, new_unit_ids):
    """
    Function to get the list of unique unit_ids after some merges, with given new_units_ids would
    be provided.

    Every new unit_id will be added at the end if not already present.

    Parameters
    ----------
    old_unit_ids : np.array
        The old unit_ids.
    merge_unit_groups : list/tuple of lists/tuples
        A list of lists for every merge group. Each element needs to have at least two elements (two units to merge),
        but it can also have more (merge multiple units at once).
    new_unit_ids : list | None
        A new unit_ids for merged units. If given, it needs to have the same length as `merge_unit_groups`.

    Returns
    -------

    all_unit_ids :  The unit ids in the merged sorting
        The units_ids that will be present after merges

    """
    old_unit_ids = np.asarray(old_unit_ids)
    dtype = old_unit_ids.dtype
    if dtype.kind == "U":
        # the new dtype can be longer
        dtype = "U"

    assert len(new_unit_ids) == len(merge_unit_groups), "new_unit_ids should have the same len as merge_unit_groups"

    all_unit_ids = list(old_unit_ids.copy())
    for new_unit_id, group_ids in zip(new_unit_ids, merge_unit_groups):
        assert len(group_ids) > 1, "A merge should have at least two units"
        for unit_id in group_ids:
            assert unit_id in old_unit_ids, "Merged ids should be in the sorting"
        for unit_id in group_ids:
            if unit_id != new_unit_id:
                # new_unit_id can be inside group_ids
                all_unit_ids.remove(unit_id)
        if new_unit_id not in all_unit_ids:
            all_unit_ids.append(new_unit_id)
    return np.array(all_unit_ids, dtype=dtype)


def generate_unit_ids_for_merge_group(old_unit_ids, merge_unit_groups, new_unit_ids=None, new_id_strategy="append"):
    """
    Function to generate new units ids during a merging procedure. If `new_units_ids`
    are provided, it will return these unit ids, checking that they have the the same
    length as `merge_unit_groups`.

    Parameters
    ----------
    old_unit_ids : np.array
        The old unit_ids.
    merge_unit_groups : list/tuple of lists/tuples
        A list of lists for every merge group. Each element needs to have at least two elements (two units to merge),
        but it can also have more (merge multiple units at once).
    new_unit_ids : list | None, default: None
        Optional new unit_ids for merged units. If given, it needs to have the same length as `merge_unit_groups`.
        If None, new ids will be generated.
    new_id_strategy : "append" | "take_first" | "join", default: "append"
        The strategy that should be used, if `new_unit_ids` is None, to create new unit_ids.

            * "append" : new_units_ids will be added at the end of max(sorging.unit_ids)
            * "take_first" : new_unit_ids will be the first unit_id of every list of merges
            * "join" : new_unit_ids will join unit_ids of groups with a "-".
                       Only works if unit_ids are str otherwise switch to "append"

    Returns
    -------
    new_unit_ids :  The new unit ids
        The new units_ids associated with the merges.
    """
    old_unit_ids = np.asarray(old_unit_ids)

    if new_unit_ids is not None:
        # then only doing a consistency check
        assert len(new_unit_ids) == len(merge_unit_groups), "new_unit_ids should have the same len as merge_unit_groups"
        # new_unit_ids can also be part of old_unit_ids only inside the same group:
        for i, new_unit_id in enumerate(new_unit_ids):
            if new_unit_id in old_unit_ids:
                assert new_unit_id in merge_unit_groups[i], "new_unit_ids already exists but outside the merged groups"
    else:
        dtype = old_unit_ids.dtype
        num_merge = len(merge_unit_groups)
        # select new_unit_ids greater that the max id, event greater than the numerical str ids
        if new_id_strategy == "take_first":
            new_unit_ids = [to_be_merged[0] for to_be_merged in merge_unit_groups]
        elif new_id_strategy == "append":
            if np.issubdtype(dtype, np.character):
                # dtype str
                if all(p.isdigit() for p in old_unit_ids):
                    # All str are digit : we can generate a max
                    m = max(int(p) for p in old_unit_ids) + 1
                    new_unit_ids = [str(m + i) for i in range(num_merge)]
                else:
                    # we cannot automatically find new names
                    new_unit_ids = [f"merge{i}" for i in range(num_merge)]
            else:
                # dtype int
                new_unit_ids = list(max(old_unit_ids) + 1 + np.arange(num_merge, dtype=dtype))
        elif new_id_strategy == "join":
            if np.issubdtype(dtype, np.character):
                new_unit_ids = ["-".join(group) for group in merge_unit_groups]
            else:
                # dtype int
                new_unit_ids = list(max(old_unit_ids) + 1 + np.arange(num_merge, dtype=dtype))
        else:
            raise ValueError("wrong new_id_strategy")

    return new_unit_ids


### SPLITTING ZONE ###
def apply_splits_to_sorting(
    sorting: BaseSorting,
    unit_splits: dict[int | str, list[list[int | str]]],
    new_unit_ids: list[list[int | str]] | None = None,
    return_extra: bool = False,
    new_id_strategy: str = "append",
):
    """
    Apply a the splits to a sorting object.

    This function is not lazy and creates a new NumpySorting with a compact spike_vector as fast as possible.
    The `unit_splits` should be a dict with the unit ids as keys and a list of lists of spike indices as values.
    For each split, the list of spike indices should contain the indices of the spikes to be assigned to each split and
    it should be complete (i.e. the sum of the lengths of the sublists must equal the number of spikes in the unit).
    If `new_unit_ids` is not None, it will use these new unit ids for the split units.
    If `new_unit_ids` is None, it will generate new unit ids according to `new_id_strategy`.

    Parameters
    ----------
    sorting : BaseSorting
        The Sorting object to apply splits.
    unit_splits : dict
        A dictionary with the split unit id as key and a list of lists of spike indices for each split.
        The split indices for each unit MUST be a list of lists, where each sublist (at least two) contains the
        indices of the spikes to be assigned to the each split. The sum of the lengths of the sublists must equal
        the number of spikes in the unit.
    new_unit_ids : list | None, default: None
        List of new unit_ids for each split. If given, it needs to have the same length as `unit_splits`.
        and each element must have the same length as the corresponding list of split indices.
        If None, new ids will be generated.
    return_extra : bool, default: False
        If True, also return the new_unit_ids.
    new_id_strategy : "append" | "split", default: "append"
        The strategy that should be used, if `new_unit_ids` is None, to create new unit_ids.

            * "append" : new_units_ids will be added at the end of max(sorging.unit_ids)
            * "split" : new_unit_ids will be the created as {split_unit_id]-{split_number}
                        (e.g. when splitting unit "13" in 2: "13-0" / "13-1").
                        Only works if unit_ids are str otherwise switch to "append"

    Returns
    -------
    sorting : NumpySorting
        The newly create sorting with the split units.
    """
    check_unit_splits_consistency(unit_splits, sorting)
    spikes = sorting.to_spike_vector().copy()

    # here we assume that unit_splits split_indices are already full.
    # this is true when running via apply_curation

    new_unit_ids = generate_unit_ids_for_split(
        sorting.unit_ids, unit_splits, new_unit_ids=new_unit_ids, new_id_strategy=new_id_strategy
    )
    all_unit_ids = _get_ids_after_splitting(sorting.unit_ids, unit_splits, new_unit_ids)
    all_unit_ids = list(all_unit_ids)

    num_seg = sorting.get_num_segments()
    seg_lims = np.searchsorted(spikes["segment_index"], np.arange(0, num_seg + 2))
    segment_slices = [(seg_lims[i], seg_lims[i + 1]) for i in range(num_seg)]

    # using this function vaoid to use the mask approach and simplify a lot the algo
    spike_vector_list = [spikes[s0:s1] for s0, s1 in segment_slices]
    spike_indices = spike_vector_to_indices(spike_vector_list, sorting.unit_ids, absolute_index=True)

    for unit_id in sorting.unit_ids:
        if unit_id in unit_splits:
            split_indices = unit_splits[unit_id]
            new_split_ids = new_unit_ids[list(unit_splits.keys()).index(unit_id)]

            for split, new_unit_id in zip(split_indices, new_split_ids):
                new_unit_index = all_unit_ids.index(new_unit_id)
                # split_indices are a concatenation across segments with absolute indices
                # so we need to concatenate the spike indices across segments
                spike_indices_unit = np.concatenate(
                    [spike_indices[segment_index][unit_id] for segment_index in range(num_seg)]
                )
                spikes["unit_index"][spike_indices_unit[split]] = new_unit_index
        else:
            new_unit_index = all_unit_ids.index(unit_id)
            for segment_index in range(num_seg):
                spike_inds = spike_indices[segment_index][unit_id]
                spikes["unit_index"][spike_inds] = new_unit_index
    split_sorting = NumpySorting(spikes, sorting.sampling_frequency, all_unit_ids)
    set_properties_after_splits(
        split_sorting,
        sorting,
        list(unit_splits.keys()),
        new_unit_ids=new_unit_ids,
    )

    if return_extra:
        return split_sorting, new_unit_ids
    else:
        return split_sorting


def set_properties_after_splits(
    sorting_post_split: BaseSorting,
    sorting_pre_split: BaseSorting,
    split_unit_ids: list[int | str],
    new_unit_ids: list[list[int | str]],
):
    """
    Add properties to the split sorting object after splitting units.
    The properties of the split units are propagated to the new split units.

    Parameters
    ----------
    sorting_post_split : BaseSorting
        The Sorting object after splitting units.
    sorting_pre_split : BaseSorting
        The Sorting object before splitting units.
    split_unit_ids : list
        The unit ids that were split.
    new_unit_ids : list
        A list of new unit_ids for each split.
    """
    prop_keys = sorting_pre_split.get_property_keys()
    pre_unit_ids = sorting_pre_split.unit_ids
    post_unit_ids = sorting_post_split.unit_ids

    all_new_split_unit_ids = [uid for group in new_unit_ids for uid in group]
    untouched_unit_ids = post_unit_ids[
        np.isin(post_unit_ids, pre_unit_ids) & ~np.isin(post_unit_ids, all_new_split_unit_ids)
    ]
    keep_pre_inds = sorting_pre_split.ids_to_indices(untouched_unit_ids)
    keep_post_inds = sorting_post_split.ids_to_indices(untouched_unit_ids)

    for key in prop_keys:
        parent_values = sorting_pre_split.get_property(key)

        # propagate keep values
        shape = (len(sorting_post_split.unit_ids),) + parent_values.shape[1:]
        new_values = np.empty(shape=shape, dtype=parent_values.dtype)
        new_values[keep_post_inds] = parent_values[keep_pre_inds]
        for split_unit, new_split_ids in zip(split_unit_ids, new_unit_ids):
            split_index = sorting_pre_split.id_to_index(split_unit)
            split_value = parent_values[split_index]
            # propagate the split value to all new unit ids
            new_unit_indices = sorting_post_split.ids_to_indices(new_split_ids)
            new_values[new_unit_indices] = split_value
        sorting_post_split.set_property(key, new_values)

    # set is_merged property
    is_split = np.ones(len(sorting_post_split.unit_ids), dtype=bool)
    is_split[keep_post_inds] = False
    sorting_post_split.set_property("is_split", is_split)


def generate_unit_ids_for_split(old_unit_ids, unit_splits, new_unit_ids=None, new_id_strategy="append"):
    """
    Function to generate new units ids during a splitting procedure. If `new_units_ids`
    are provided, it will return these unit ids, checking that they are consistent with
    `unit_splits`.

    Parameters
    ----------
    old_unit_ids : np.array
        The old unit_ids.
    unit_splits : dict

    new_unit_ids : list | None, default: None
        Optional new unit_ids for split units. If given, it needs to have the same length as `merge_unit_groups`.
        If None, new ids will be generated.
    new_id_strategy : "append" | "split", default: "append"
        The strategy that should be used, if `new_unit_ids` is None, to create new unit_ids.

            * "append" : new_units_ids will be added at the end of max(sorging.unit_ids)
            * "split" : new_unit_ids will be the created as {split_unit_id]-{split_number}
                        (e.g. when splitting unit "13" in 2: "13-0" / "13-1").
                        Only works if unit_ids are str otherwise switch to "append"

    Returns
    -------
    new_unit_ids : list of lists
        The new units_ids associated with the merges.
    """
    assert new_id_strategy in ["append", "split"], "new_id_strategy should be 'append' or 'split'"
    old_unit_ids = np.asarray(old_unit_ids)

    if new_unit_ids is not None:
        for split_unit, new_split_ids in zip(unit_splits.values(), new_unit_ids):
            # then only doing a consistency check
            assert len(split_unit) == len(new_split_ids), "new_unit_ids should have the same len as unit_splits.values"
            # new_unit_ids can also be part of old_unit_ids only inside the same group:
            assert all(new_split_id not in old_unit_ids for new_split_id in new_split_ids), (
                "new_unit_ids already exists but outside the split groups"
            )
    else:
        dtype = old_unit_ids.dtype
        if np.issubdtype(dtype, np.integer) and new_id_strategy == "split":
            warnings.warn("new_id_strategy 'split' is not compatible with integer unit_ids. Switching to 'append'.")
            new_id_strategy = "append"

        new_unit_ids = []
        current_unit_ids = old_unit_ids.copy()
        for unit_to_split, split_indices in unit_splits.items():
            num_splits = len(split_indices)
            # select new_unit_ids greater that the max id, event greater than the numerical str ids
            if new_id_strategy == "append":
                if np.issubdtype(dtype, np.character):
                    # dtype str
                    if all(p.isdigit() for p in current_unit_ids):
                        # All str are digit : we can generate a max
                        m = max(int(p) for p in current_unit_ids) + 1
                        new_units_for_split = [str(m + i) for i in range(num_splits)]
                    else:
                        # we cannot automatically find new names
                        new_units_for_split = [f"{unit_to_split}-split{i}" for i in range(num_splits)]
                else:
                    # dtype int
                    new_units_for_split = list(max(current_unit_ids) + 1 + np.arange(num_splits, dtype=dtype))
                # we append the new split unit ids to continue to increment the max id
                current_unit_ids = np.concatenate([current_unit_ids, new_units_for_split])
            elif new_id_strategy == "split":
                # we made sure that dtype is not integer
                new_units_for_split = [f"{unit_to_split}-{i}" for i in np.arange(len(split_indices))]
            new_unit_ids.append(new_units_for_split)

    return new_unit_ids


def check_unit_splits_consistency(unit_splits, sorting):
    """
    Function to check the consistency of unit_splits indices with the sorting object.
    It checks that the split indices for each unit are a list of lists, where each sublist (at least two)
    contains the indices of the spikes to be assigned to each split. The sum of the lengths
    of the sublists must equal the number of spikes in the unit.

    Parameters
    ----------
    unit_splits : dict
        A dictionary with the split unit id as key and a list of numpy arrays or lists of spike indices for each split.
    sorting : BaseSorting
        The sorting object containing spike information.

    Raises
    ------
    ValueError
        If the unit_splits are not in the expected format or if the total number of spikes in the splits does not match
        the number of spikes in the unit.
    """
    num_spikes = sorting.count_num_spikes_per_unit()
    for unit_id, split_indices in unit_splits.items():
        if not isinstance(split_indices, (list, np.ndarray)):
            raise ValueError(f"unit_splits[{unit_id}] should be a list or numpy array, got {type(split_indices)}")
        if not all(isinstance(indices, (list, np.ndarray)) for indices in split_indices):
            raise ValueError(f"unit_splits[{unit_id}] should be a list of lists or numpy arrays")
        if len(split_indices) < 2:
            raise ValueError(f"unit_splits[{unit_id}] should have at least two splits")
        total_spikes_in_split = sum(len(indices) for indices in split_indices)
        if total_spikes_in_split != num_spikes[unit_id]:
            raise ValueError(
                f"Total spikes in unit {unit_id} split ({total_spikes_in_split}) does not match the number of spikes in the unit ({num_spikes[unit_id]})"
            )


def _get_ids_after_splitting(old_unit_ids, split_units, new_unit_ids):
    """
    Function to get the list of unique unit_ids after some splits, with given new_units_ids would
    be provided.

    Every new unit_id will be added at the end if not already present.

    Parameters
    ----------
    old_unit_ids : np.array
        The old unit_ids.
    split_units : dict
        A dict of split units. Each element needs to have at least two elements (two units to split).
    new_unit_ids : list | None
        A new unit_ids for split units. If given, it needs to have the same length as `split_units` values.

    Returns
    -------

    all_unit_ids :  The unit ids in the split sorting
        The units_ids that will be present after splits

    """
    old_unit_ids = np.asarray(old_unit_ids)
    dtype = old_unit_ids.dtype
    if dtype.kind == "U":
        # the new dtype can be longer
        dtype = "U"

    assert len(new_unit_ids) == len(split_units), "new_unit_ids should have the same len as merge_unit_groups"
    for new_unit_in_split, unit_to_split in zip(new_unit_ids, split_units.keys()):
        assert len(new_unit_in_split) == len(split_units[unit_to_split]), (
            "new_unit_ids should have the same len as split_units values"
        )

    all_unit_ids = list(old_unit_ids.copy())
    for split_unit, split_new_units in zip(split_units, new_unit_ids):
        all_unit_ids.remove(split_unit)
        all_unit_ids.extend(split_new_units)
    return np.array(all_unit_ids, dtype=dtype)


def remap_unit_indices_in_vector(vector, all_old_unit_ids, all_new_unit_ids, keep_old_unit_ids=None):
    """
    Remap the "unit_index" field in a spike vector (or period vector) according to new unit ids.

    This is useful for instance when you:
      * select unit and recompute quickly the "unit_index" in the spike vector
      * merging/spliting periods or spikes and update the "unit_index" in the vector


    Parameters
    ----------
    vector : numpy.array
        The spike vector with a "unit_index" field.
    all_old_unit_ids : numpy.array
        The array of all old unit ids.
    all_new_unit_ids : list
        The list of all new unit ids.
    keep_old_unit_ids : list | None, default: None
        The list of old unit ids to keep. If None, all old unit ids are kept.
        This is useful when some units are merged or split during curation,
        since we don't want to keep them in the remapping
    return
    """
    all_old_unit_ids = np.asarray(all_old_unit_ids)
    all_new_unit_ids = np.asarray(all_new_unit_ids)
    assert all_old_unit_ids.size == np.unique(all_old_unit_ids).size, (
        "remap_unit_indices_in_vector: all_old_unit_ids not unique"
    )
    assert all_new_unit_ids.size == np.unique(all_new_unit_ids).size, (
        "remap_unit_indices_in_vector: all_new_unit_ids not unique"
    )

    if keep_old_unit_ids is None:
        keep_old_unit_ids = all_old_unit_ids

    # this mask has shape all_old_unit_ids.shape
    mask_keep_unit = np.isin(all_old_unit_ids, keep_old_unit_ids) & np.isin(all_old_unit_ids, all_new_unit_ids)

    all_new_unit_ids = list(all_new_unit_ids)
    mapping = np.zeros(all_old_unit_ids.size, dtype=int)
    mapping[:] = -1
    # keep = np.zeros(all_old_unit_ids.size, dtype=bool)
    for old_unit_ind, old_unit_id in enumerate(all_old_unit_ids):
        if not mask_keep_unit[old_unit_ind]:
            continue
        new_unit_index = all_new_unit_ids.index(old_unit_id)
        mapping[old_unit_ind] = new_unit_index
        # keep[old_unit_ind] = True

    # this mask has shape vector.shape
    keep_mask_vector = mask_keep_unit[vector["unit_index"]]
    new_vector = vector[keep_mask_vector]
    new_vector["unit_index"] = mapping[new_vector["unit_index"]]

    return new_vector, keep_mask_vector


def get_segment_durations(sorting: BaseSorting, segment_indices: list[int] = None):
    """
    Calculate the duration and start, stop times of each segment in a sorting object.

    Use first/last sample timestamps when a recording is available; otherwise
    estimate from spikes.

    Parameters
    ----------
    sorting : BaseSorting
        The sorting object containing spike data
    segment_indices : list[int] | None
        List of the segment indices to process. Default to None.

    Returns
    -------
    durations : np.ndarray
        Segment durations in seconds, ordered like ``segment_indices``.
    segment_start_stop_times : dict[int, tuple[float, float]]
        Start and stop times of each segment, where the dict key is segment index.
    """
    if segment_indices is None:
        segment_indices = range(sorting.get_num_segments())

    if sorting.has_recording():
        segment_start_stop_times = {
            seg: (sorting.get_start_time(seg), sorting.get_end_time(seg)) for seg in segment_indices
        }
        ts = 1 / sorting.get_sampling_frequency()
        durations = np.array([stop - start + ts for start, stop in segment_start_stop_times.values()])

        return durations, segment_start_stop_times

    spikes = sorting.to_spike_vector()

    segment_t_starts = [sorting.get_start_time(seg_idx) for seg_idx in segment_indices]

    return estimate_segment_durations_from_spike_vector(
        spikes, segment_indices, sorting.get_sampling_frequency(), segment_t_starts
    )


def estimate_segment_durations_from_spike_vector(
    spike_vector: np.ndarray,
    segment_indices: list[int],
    sampling_frequency: float,
    segment_t_starts: list[float] | None = None,
):
    """
    When we don't have the true segment times, we can estimate the
    start and stop times for each segment from the spike times.

    Starts are supplied or default to zero. Durations include the final sample interval.
    Empty segments have zero duration and placeholder bounds from their start to one sample interval later.
    """
    segment_start_stop_times = {}
    durations = []
    ts = 1 / sampling_frequency
    for i, seg_idx in enumerate(segment_indices):
        if segment_t_starts is None:
            segment_start = 0.0
        else:
            segment_start = segment_t_starts[i]

        seg_end_idx = np.searchsorted(spike_vector["segment_index"], seg_idx + 1)

        if seg_end_idx == 0 or spike_vector["segment_index"][seg_end_idx - 1] != seg_idx:
            segment_start_stop_times[seg_idx] = (segment_start, segment_start + ts)
            durations.append(0.0)
            continue

        segment_end = spike_vector["sample_index"][seg_end_idx - 1] / sampling_frequency + segment_start

        segment_start_stop_times[seg_idx] = (segment_start, segment_end)
        durations.append(segment_end - segment_start + ts)

    durations = np.array(durations)

    return durations, segment_start_stop_times
