"""Various cluster quality metrics.

Some of then come from or the old implementation:
* https://github.com/AllenInstitute/ecephys_spike_sorting/tree/master/ecephys_spike_sorting/modules/quality_metrics
* https://github.com/SpikeInterface/spikemetrics

Implementations here have been refactored to support the multi-segment API of spikeinterface.
"""

from collections import namedtuple
import math
import warnings
import importlib.util

import numpy as np

from spikeinterface.core.analyzer_extension_core import BaseMetric
from spikeinterface.core import SortingAnalyzer
from spikeinterface.core.base import minimum_spike_dtype
from spikeinterface.core.template_tools import (
    get_template_amplitude_on_main_channel,
    get_dense_templates_array,
)
from spikeinterface.metrics.spiketrain.metrics import NumSpikes, FiringRate
from spikeinterface.metrics.utils import (
    compute_bin_edges_per_unit,
    compute_total_durations_per_unit,
    compute_total_samples_per_unit,
    count_num_spikes_per_unit_batched,
    group_by_unit,
    iter_spike_batches,
)

numba_spec = importlib.util.find_spec("numba")
if numba_spec is not None:
    HAVE_NUMBA = True
else:
    HAVE_NUMBA = False


def _get_num_spikes_dict(sorting_analyzer, periods, max_spikes_per_batch):
    counts = count_num_spikes_per_unit_batched(sorting_analyzer, periods, max_spikes_per_batch)
    return dict(zip(sorting_analyzer.unit_ids, counts))


def _bin_indices(edges, times):
    """Bin index of each time, as np.histogram: bin i is [edges[i], edges[i + 1]), the last bin includes its right edge."""
    bins = np.searchsorted(edges, times, side="right") - 1
    bins[times == edges[-1]] = edges.size - 2
    return bins


def _histogram_spikes_per_unit(sorting_analyzer, bin_edges_per_unit, periods, max_spikes_per_batch):
    """
    Spike counts of each unit in its (concatenated across segments) bins, accumulated batch by batch.
    The cost is per spike (searchsorted), not per bin, so it stays linear in the recording duration.
    """
    unit_ids = sorting_analyzer.unit_ids
    num_units = len(unit_ids)
    segment_offsets = np.cumsum(
        [0] + [sorting_analyzer.get_num_samples(i) for i in range(sorting_analyzer.get_num_segments())]
    )
    if periods is None:
        # same edges for every unit: bin all spikes of a batch at once
        edges = np.asarray(bin_edges_per_unit[unit_ids[0]], dtype="int64")
        num_bins = max(edges.size - 1, 0)
        counts = np.zeros((num_units, num_bins), dtype="int32")
        if num_bins > 0:
            flat_counts = counts.reshape(-1)
            for segment_index, sample_index, unit_index, _ in iter_spike_batches(
                sorting_analyzer, max_spikes_per_batch
            ):
                bins = _bin_indices(edges, sample_index + segment_offsets[segment_index])
                keep = (bins >= 0) & (bins < num_bins)
                np.add.at(flat_counts, unit_index[keep].astype("int64") * num_bins + bins[keep], 1)
        return dict(zip(unit_ids, counts))

    edges = {unit_id: np.asarray(bin_edges_per_unit[unit_id], dtype="int64") for unit_id in unit_ids}
    counts = {unit_id: np.zeros(max(edges[unit_id].size - 1, 0), dtype="int32") for unit_id in unit_ids}
    for segment_index, sample_index, unit_index, _ in iter_spike_batches(
        sorting_analyzer, max_spikes_per_batch, periods
    ):
        order, bounds = group_by_unit(unit_index, num_units)
        for u in np.flatnonzero(np.diff(bounds)):
            unit_counts = counts[unit_ids[u]]
            if unit_counts.size == 0:
                continue
            spike_train = sample_index[order[bounds[u] : bounds[u + 1]]] + segment_offsets[segment_index]
            bins = _bin_indices(edges[unit_ids[u]], spike_train)
            np.add.at(unit_counts, bins[(bins >= 0) & (bins < unit_counts.size)], 1)
    return counts


def _iter_unit_trains_with_context(sorting_analyzer, window, periods, max_spikes_per_batch):
    """
    Yield `(unit_index, spike_train, num_context)` for each unit with spikes in each batch.

    `spike_train` starts with the `num_context` spikes of the unit, from the previous batches of the same segment,
    that are within `window` samples of the batch. Pair statistics over lags <= `window` are then exact:
    count them on `spike_train` and subtract the count on `spike_train[:num_context]`.
    """
    num_units = len(sorting_analyzer.unit_ids)
    context_samples = context_units = np.zeros(0, dtype="int64")
    current_segment = None
    for segment_index, sample_index, unit_index, _ in iter_spike_batches(
        sorting_analyzer, max_spikes_per_batch, periods
    ):
        if segment_index != current_segment:
            context_samples = context_units = np.zeros(0, dtype="int64")
            current_segment = segment_index
        num_context = context_samples.size
        all_samples = np.concatenate([context_samples, sample_index])
        all_units = np.concatenate([context_units, unit_index])
        order, bounds = group_by_unit(all_units, num_units)
        for u in np.flatnonzero(np.diff(bounds)):
            inds = order[bounds[u] : bounds[u + 1]]
            # the sort is stable, so the context spikes of the unit come first
            num_context_unit = int(np.searchsorted(inds, num_context))
            if num_context_unit < inds.size:
                yield u, all_samples[inds], num_context_unit
        if all_samples.size > 0:
            keep = all_samples >= all_samples[-1] - window
            context_samples, context_units = all_samples[keep], all_units[keep]


def _get_spike_data_array(sorting_analyzer, extension_name):
    """The raw spike-level data of an extension (not materialized if lazy), aligned with the spike vector."""
    extension = sorting_analyzer.get_extension(extension_name)
    return extension.data[extension.nodepipeline_variables[0]]


def _get_values_by_unit(sorting_analyzer, values_array, periods, max_spikes_per_unit, max_spikes_per_batch):
    """
    Time-ordered values (e.g. amplitudes) of each unit, read in batches. If a unit has more than
    `max_spikes_per_unit` spikes, only every k-th spike is kept, with k = ceil(num_spikes / max_spikes_per_unit).
    """
    unit_ids = sorting_analyzer.unit_ids
    num_spikes = count_num_spikes_per_unit_batched(sorting_analyzer, periods, max_spikes_per_batch)
    if max_spikes_per_unit is None:
        steps = np.ones(len(unit_ids), dtype="int64")
    else:
        steps = np.maximum(1, -(-num_spikes // int(max_spikes_per_unit)))
    seen = np.zeros(len(unit_ids), dtype="int64")
    chunks = [[] for _ in unit_ids]
    for _, _, unit_index, data in iter_spike_batches(
        sorting_analyzer, max_spikes_per_batch, periods, extension_arrays={"values": values_array}
    ):
        order, bounds = group_by_unit(unit_index, len(unit_ids))
        for u in np.flatnonzero(np.diff(bounds)):
            inds = order[bounds[u] : bounds[u + 1]]
            ranks = seen[u] + np.arange(inds.size)
            chunks[u].append(data["values"][inds[ranks % steps[u] == 0]])
            seen[u] += inds.size
    empty = np.zeros(0, dtype=values_array.dtype)
    return {unit_id: np.concatenate(chunks[u]) if chunks[u] else empty for u, unit_id in enumerate(unit_ids)}


def _reduce_values_per_bin(
    sorting_analyzer, values_array, bin_edges, func, min_count, periods, max_spikes_per_batch, field=None
):
    """
    Apply `func` to the values of the spikes of each (unit, segment, time bin), reading spikes in batches.

    Parameters
    ----------
    values_array : array-like
        Spike-level values aligned with the spike vector (e.g. extension data).
    bin_edges : list of list of np.ndarray
        `bin_edges[unit_index][segment_index]` are the sorted bin edges (in samples). Bin `i` holds the spikes
        in `[edges[i], edges[i + 1])`; spikes outside the edges are ignored.
    func : callable
        Reduction applied to the values of one bin.
    min_count : int
        Bins with fewer spikes are set to NaN.
    field : str | None
        If given, the field of a structured `values_array` to use.

    Returns
    -------
    results : list of list of np.ndarray
        `results[unit_index][segment_index][i]` is `func` of the values in bin `i`.
    sums, counts : np.ndarray
        Sum and count of the values of each (unit_index, segment_index), over all spikes (also out of bins).
    """
    num_units = len(sorting_analyzer.unit_ids)
    num_segments = sorting_analyzer.get_num_segments()
    results = [[np.full(max(len(edges) - 1, 0), np.nan) for edges in bin_edges[u]] for u in range(num_units)]
    sums = np.zeros((num_units, num_segments))
    counts = np.zeros((num_units, num_segments), dtype="int64")

    def reduce_complete_bins(segment_index, samples, units, values, last_sample):
        # bins with a right edge <= last_sample cannot get more spikes; returns the mask of spikes to carry
        carry = np.zeros(samples.size, dtype=bool)
        order, bounds = group_by_unit(units, num_units)
        for u in np.flatnonzero(np.diff(bounds)):
            edges = bin_edges[u][segment_index]
            if len(edges) < 2:
                continue
            inds = order[bounds[u] : bounds[u + 1]]
            bins = np.searchsorted(edges, samples[inds], side="right") - 1
            valid = (bins >= 0) & (bins < len(edges) - 1)
            inds, bins = inds[valid], bins[valid]
            open_bin = np.searchsorted(edges, last_sample, side="right") - 1
            num_complete = np.searchsorted(bins, open_bin, side="left")
            carry[inds[num_complete:]] = True
            inds, bins = inds[:num_complete], bins[:num_complete]
            starts = np.flatnonzero(np.diff(bins, prepend=-1))
            for i0, i1 in zip(starts, np.append(starts[1:], bins.size)):
                if i1 - i0 >= min_count:
                    results[u][segment_index][bins[i0]] = func(values[inds[i0:i1]])
        return carry

    carry_samples = carry_units = carry_values = None
    current_segment = None
    for segment_index, sample_index, unit_index, data in iter_spike_batches(
        sorting_analyzer, max_spikes_per_batch, periods, extension_arrays={"values": values_array}
    ):
        values = data["values"] if field is None else data["values"][field]
        if segment_index != current_segment:
            if current_segment is not None:
                reduce_complete_bins(current_segment, carry_samples, carry_units, carry_values, np.inf)
            carry_samples = carry_units = np.zeros(0, dtype="int64")
            carry_values = values[:0]
            current_segment = segment_index
        sums[:, segment_index] += np.bincount(unit_index, weights=values, minlength=num_units)
        counts[:, segment_index] += np.bincount(unit_index, minlength=num_units)
        samples = np.concatenate([carry_samples, sample_index])
        units = np.concatenate([carry_units, unit_index])
        values = np.concatenate([carry_values, values])
        if samples.size > 0:
            carry = reduce_complete_bins(segment_index, samples, units, values, samples[-1])
            carry_samples, carry_units, carry_values = samples[carry], units[carry], values[carry]
    if current_segment is not None:
        reduce_complete_bins(current_segment, carry_samples, carry_units, carry_values, np.inf)
    return results, sums, counts


def compute_presence_ratios(
    sorting_analyzer,
    unit_ids=None,
    periods=None,
    bin_duration_s=60.0,
    mean_fr_ratio_thresh=0.0,
    max_spikes_per_batch=1_000_000,
):
    """
    Calculate the presence ratio, the fraction of time the unit is firing above a certain threshold.

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        A SortingAnalyzer object.
    unit_ids : list or None
        The list of unit ids to compute the presence ratio. If None, all units are used.
    periods : array of unit_period_dtype | None, default: None
        Periods (segment_index, start_sample_index, end_sample_index, unit_index)
        on which to compute the metric. If None, the entire recording duration is used.
    bin_duration_s : float, default: 60
        The duration of each bin in seconds. If the duration is less than this value,
        presence_ratio is set to NaN.
    mean_fr_ratio_thresh : float, default: 0
        The unit is considered active in a bin if its firing rate during that bin.
        is strictly above `mean_fr_ratio_thresh` times its mean firing rate throughout the recording.
    max_spikes_per_batch : int, default: 1_000_000
        Maximum number of spikes loaded in memory at once.

    Returns
    -------
    presence_ratio : dict of floats
        The presence ratio for each unit ID.

    Notes
    -----
    The total duration, across all segments, is divided into "num_bins".
    To do so, spike trains across segments are concatenated to mimic a continuous segment.
    """
    sorting = sorting_analyzer.sorting
    if unit_ids is None:
        unit_ids = sorting_analyzer.unit_ids
    num_segs = sorting_analyzer.get_num_segments()
    num_spikes = _get_num_spikes_dict(sorting_analyzer, periods, max_spikes_per_batch)

    segment_samples = [sorting_analyzer.get_num_samples(i) for i in range(num_segs)]
    total_durations = compute_total_durations_per_unit(sorting_analyzer, periods=periods)
    total_samples = np.sum(segment_samples)
    bin_duration_samples = int((bin_duration_s * sorting_analyzer.sampling_frequency))
    bin_edges_per_unit = compute_bin_edges_per_unit(
        sorting,
        segment_samples=segment_samples,
        periods=periods,
        bin_duration_s=bin_duration_s,
    )

    mean_fr_ratio_thresh = float(mean_fr_ratio_thresh)
    if mean_fr_ratio_thresh < 0:
        raise ValueError(
            f"Expected positive float for `mean_fr_ratio_thresh` param.Provided value: {mean_fr_ratio_thresh}"
        )
    if mean_fr_ratio_thresh > 1:
        warnings.warn("`mean_fr_ratio_thres` parameter above 1 might lead to low presence ratios.")

    presence_ratios = {}
    if total_samples < bin_duration_samples:
        warnings.warn(
            f"Bin duration of {bin_duration_s}s is larger than recording duration. Presence ratios are set to NaN."
        )
        presence_ratios = {unit_id: np.nan for unit_id in unit_ids}
    else:
        spike_counts = _histogram_spikes_per_unit(sorting_analyzer, bin_edges_per_unit, periods, max_spikes_per_batch)
        for unit_id in unit_ids:
            if num_spikes[unit_id] == 0:
                presence_ratios[unit_id] = np.nan
                continue
            if len(bin_edges_per_unit[unit_id]) < 2:
                presence_ratios[unit_id] = 0.0
                continue
            unit_fr = num_spikes[unit_id] / total_durations[unit_id]
            bin_n_spikes_thres = math.floor(unit_fr * bin_duration_s * mean_fr_ratio_thresh)
            presence_ratios[unit_id] = np.sum(spike_counts[unit_id] > bin_n_spikes_thres) / spike_counts[unit_id].size

    return presence_ratios


class PresenceRatio(BaseMetric):
    metric_name = "presence_ratio"
    metric_function = compute_presence_ratios
    metric_params = {"bin_duration_s": 60, "mean_fr_ratio_thresh": 0.0}
    metric_columns = {"presence_ratio": float}
    metric_descriptions = {"presence_ratio": "Fraction of time the unit is active."}
    supports_periods = True
    supports_spike_batches = True


def compute_snrs(sorting_analyzer, unit_ids=None, method="extremum"):
    """
    Compute signal to noise ratio.

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        A SortingAnalyzer object.
    unit_ids : list or None
        The list of unit ids to compute the SNR. If None, all units are used.
    method : "extremum" | "at_index" | "peak_to_peak", default: "extremum"
        How to compute the amplitude:
          - "extremum" takes the abs of the extremal value
          - "at_index" takes the value at t=sorting_analyzer.nbefore
          - "peak_to_peak" takes the difference between the maximum and minimum
    operator : "median" | "average", default: "median"
        The operator to apply to retrieve templates and amplitudes.

    Returns
    -------
    snrs : dict
        Computed signal to noise ratio for each unit.
    """
    check_has_required_extensions("snr", sorting_analyzer)

    if unit_ids is None:
        unit_ids = sorting_analyzer.unit_ids

    noise_levels = sorting_analyzer.get_extension("noise_levels").get_data()

    main_channel_indices = sorting_analyzer.get_main_channels(outputs="index", with_dict=False)
    unit_amplitudes = get_template_amplitude_on_main_channel(sorting_analyzer, with_dict=False, peak_mode=method)

    snrs = {}
    for unit_id in unit_ids:
        unit_index = sorting_analyzer.sorting.id_to_index(unit_id)
        chan_ind = main_channel_indices[unit_index]
        noise = noise_levels[chan_ind]
        amplitude = unit_amplitudes[unit_index]
        snrs[unit_id] = np.abs(amplitude) / noise

    return snrs


class SNR(BaseMetric):
    metric_name = "snr"
    metric_function = compute_snrs
    metric_params = {"method": "extremum"}
    metric_columns = {"snr": float}
    metric_descriptions = {"snr": "Signal to noise ratio for each unit."}
    depend_on = ["noise_levels", "templates"]


# This is from Bombcell, but the "default" SNR metric adapted using median + peak_sign="both" gives more robust results,
# so we are not including this metric for now. We can add it in the future if there is interest.

# def compute_snrs_versus_baseline(
#     sorting_analyzer,
#     unit_ids=None,
#     peak_sign: str = "neg",
#     baseline_window_ms: float = 0.5,
# ):
#     """
#     Compute signal to noise ratio versus baseline.

#     This differs from the standard SNR by using:
#     - Signal: Max absolute value of the median waveform on peak channel
#     - Noise: MAD (Median Absolute Deviation) of baseline samples from waveforms

#     Parameters
#     ----------
#     sorting_analyzer : SortingAnalyzer
#         A SortingAnalyzer object.
#     unit_ids : list or None
#         The list of unit ids to compute the SNR. If None, all units are used.
#     peak_sign : "neg" | "pos" | "both", default: "neg"
#         The sign of the template to compute best channels.
#     baseline_window_ms : float, default: 0.5
#         Duration in ms at the start of the waveform to use as baseline for noise calculation.

#     Returns
#     -------
#     snrs : dict
#         Computed signal to noise ratio for each unit.

#     Notes
#     -----
#     This implementation follows the bombcell methodology [1]:
#     - Signal is the maximum absolute amplitude of the median waveform on the peak channel
#     - Noise is computed as MAD of baseline samples (first N samples of each waveform)

#     Requires the "waveforms" extension to be computed.

#     References
#     ----------
#     [1] https://github.com/Julie-Fabre/bombcell
#     """
#     if not sorting_analyzer.has_extension("waveforms"):
#         raise ValueError(
#             "The 'waveforms' extension is required for compute_snrs_versus_baseline. "
#             "Please compute it first with: analyzer.compute('waveforms')"
#         )

#     if unit_ids is None:
#         unit_ids = sorting_analyzer.unit_ids

#     waveforms_ext = sorting_analyzer.get_extension("waveforms")
#     nbefore = waveforms_ext.nbefore
#     sampling_frequency = sorting_analyzer.sampling_frequency

#     # Calculate baseline samples from ms
#     baseline_samples = int(baseline_window_ms / 1000 * sampling_frequency)
#     baseline_samples = min(baseline_samples, nbefore)  # Can't exceed nbefore

#     # Get peak channel for each unit from templates
#     extremum_channels_ids = sorting_analyzer.get_main_channels()

#     snrs = {}
#     for unit_id in unit_ids:
#         # Get waveforms for this unit (num_spikes, num_samples, num_channels)
#         waveforms = waveforms_ext.get_waveforms_one_unit(unit_id, force_dense=False)

#         if waveforms is None or len(waveforms) == 0:
#             snrs[unit_id] = np.nan
#             continue

#         # Get peak channel index
#         peak_chan_id = extremum_channels_ids[unit_id]
#         if sorting_analyzer.is_sparse():
#             chan_ids = sorting_analyzer.sparsity.unit_id_to_channel_ids[unit_id]
#             if peak_chan_id not in chan_ids:
#                 snrs[unit_id] = np.nan
#                 continue
#             peak_chan_idx = np.where(chan_ids == peak_chan_id)[0][0]
#         else:
#             peak_chan_idx = sorting_analyzer.channel_ids_to_indices([peak_chan_id])[0]

#         # Extract waveforms on peak channel
#         waveforms_peak = waveforms[:, :, peak_chan_idx]  # (num_spikes, num_samples)

#         # Signal: max absolute value of the median waveform
#         median_waveform = np.median(waveforms_peak, axis=0)  # median across spikes
#         signal = np.max(np.abs(median_waveform))

#         # Noise: MAD of baseline samples (first N samples of each waveform)
#         baseline_samples_all = waveforms_peak[:, :baseline_samples].flatten()
#         median_baseline = np.median(baseline_samples_all)
#         noise = np.median(np.abs(baseline_samples_all - median_baseline))

#         # Calculate SNR (avoid division by zero)
#         if noise > 0:
#             snrs[unit_id] = signal / noise
#         else:
#             snrs[unit_id] = np.nan

#     return snrs


# class SNRBaseline(BaseMetric):
#     metric_name = "snr_baseline"
#     metric_function = compute_snrs_versus_baseline
#     metric_params = {"peak_sign": "neg", "baseline_window_ms": 0.5}
#     metric_columns = {"snr_baseline": float}
#     metric_descriptions = {
#         "snr_baseline": "Signal to noise ratio versus baseline (median waveform max / baseline MAD). Based on bombcell."
#     }
#     depend_on = ["waveforms", "templates"]


def compute_isi_violations(
    sorting_analyzer, unit_ids=None, periods=None, isi_threshold_ms=1.5, min_isi_ms=0, max_spikes_per_batch=1_000_000
):
    """
    Calculate Inter-Spike Interval (ISI) violations.

    It computes several metrics related to isi violations:
        * isi_violations_ratio: the relative firing rate of the hypothetical neurons that are
                                generating the ISI violations. See Notes.
        * isi_violation_count: number of ISI violations

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        The SortingAnalyzer object.
    unit_ids : list or None
        List of unit ids to compute the ISI violations. If None, all units are used.
    periods : array of unit_period_dtype | None, default: None
        Periods (segment_index, start_sample_index, end_sample_index, unit_index)
        on which to compute the metric. If None, the entire recording duration is used.
    isi_threshold_ms : float, default: 1.5
        Threshold for classifying adjacent spikes as an ISI violation, in ms.
        This is the biophysical refractory period.
    min_isi_ms : float, default: 0
        Minimum possible inter-spike interval, in ms.
        This is the artificial refractory period enforced.
        by the data acquisition system or post-processing algorithms.
    max_spikes_per_batch : int, default: 1_000_000
        Maximum number of spikes loaded in memory at once.

    Returns
    -------
    isi_violations_ratio : dict
        The isi violation ratio.
    isi_violation_count : dict
        Number of violations.

    Notes
    -----
    The returned ISI violations ratio approximates the fraction of spikes in each
    unit which are contaminted. The formulation assumes that the contaminating spikes
    are statistically independent from the other spikes in that cluster. This
    approximation can break down in reality, especially for highly contaminated units.
    See the discussion in Section 4.1 of [Llobet]_ for more details.

    This method counts the number of spikes whose isi is violated. If there are three
    spikes within `isi_threshold_ms`, the first and second are violated. Hence there are two
    spikes which have been violated.  This is is contrast to `compute_refrac_period_violations`,
    which counts the number of violations.

    References
    ----------
    Based on metrics originally implemented in Ultra Mega Sort [UMS]_.

    This implementation is based on one of the original implementations written in Matlab by Nick Steinmetz
    (https://github.com/cortex-lab/sortingQuality) and converted to Python by Daniel Denman.
    """
    res = namedtuple("isi_violation", ["isi_violations_ratio", "isi_violations_count"])

    if unit_ids is None:
        unit_ids = sorting_analyzer.unit_ids

    total_durations = compute_total_durations_per_unit(sorting_analyzer, periods=periods)
    num_spikes = _get_num_spikes_dict(sorting_analyzer, periods, max_spikes_per_batch)
    fs = sorting_analyzer.sampling_frequency

    isi_threshold_s = isi_threshold_ms / 1000
    min_isi_s = min_isi_ms / 1000

    num_violations = np.zeros(len(sorting_analyzer.unit_ids), dtype="int64")
    window = int(np.ceil(isi_threshold_s * fs)) + 1  # +1: isis are compared in seconds
    for u, spike_train, num_context in _iter_unit_trains_with_context(
        sorting_analyzer, window, periods, max_spikes_per_batch
    ):
        # isis ending on a spike of the batch
        isis = np.diff(spike_train / fs)[max(num_context - 1, 0) :]
        num_violations[u] += np.sum(isis < isi_threshold_s)

    isi_violations_count = {}
    isi_violations_ratio = {}

    for unit_id in unit_ids:
        if num_spikes[unit_id] == 0:
            isi_violations_ratio[unit_id] = np.nan
            isi_violations_count[unit_id] = -1
            continue
        count = num_violations[sorting_analyzer.sorting.id_to_index(unit_id)]
        # same formula as isi_violations()
        violation_time = 2 * num_spikes[unit_id] * (isi_threshold_s - min_isi_s)
        total_rate = num_spikes[unit_id] / total_durations[unit_id]
        isi_violations_ratio[unit_id] = (count / violation_time) / total_rate
        isi_violations_count[unit_id] = count

    return res(isi_violations_ratio, isi_violations_count)


class ISIViolation(BaseMetric):
    metric_name = "isi_violation"
    metric_function = compute_isi_violations
    metric_params = {"isi_threshold_ms": 1.5, "min_isi_ms": 0}
    metric_columns = {"isi_violations_ratio": float, "isi_violations_count": int}
    metric_descriptions = {
        "isi_violations_ratio": "Ratio of ISI violations for each unit.",
        "isi_violations_count": "Count of ISI violations for each unit.",
    }
    supports_periods = True
    supports_spike_batches = True


def compute_refrac_period_violations(
    sorting_analyzer,
    unit_ids=None,
    periods=None,
    refractory_period_ms: float = 1.0,
    censored_period_ms: float = 0.0,
    max_spikes_per_batch=1_000_000,
):
    """
    Calculate the number of refractory period violations.

    This is similar (but slightly different) to the ISI violations.

    This is required for some formulas (e.g. the ones from Llobet & Wyngaard 2022).

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        The SortingAnalyzer object.
    unit_ids : list or None
        List of unit ids to compute the refractory period violations. If None, all units are used.
    periods : array of unit_period_dtype | None, default: None
        Periods (segment_index, start_sample_index, end_sample_index, unit_index)
        on which to compute the metric. If None, the entire recording duration is used.
    refractory_period_ms : float, default: 1.0
        The period (in ms) where no 2 good spikes can occur.
    censored_period_ms : float, default: 0.0
        The period (in ms) where no 2 spikes can occur (because they are not detected, or
        because they were removed by another mean).

    Returns
    -------
    rp_contamination : dict
        The refactory period contamination described in [Llobet]_.
    rp_violations : dict
        Number of refractory period violations.

    Notes
    -----
    Requires "numba" package

    This method counts the number of violations which occur during the refactory period.
    For example, if there are three spikes within `refractory_period_ms`, the second and third spikes
    violate the first spike and the third spike violates the second spike. Hence there
    are three violations. This is in contrast to `compute_isi_violations`, which
    computes the number of spikes which have been violated.

    References
    ----------
    Based on metrics described in [Llobet]_
    """
    res = namedtuple("rp_violations", ["rp_contamination", "rp_violations"])

    if unit_ids is None:
        unit_ids = sorting_analyzer.unit_ids

    if not HAVE_NUMBA:
        warnings.warn("Error: numba is not installed.")
        warnings.warn("compute_refrac_period_violations cannot run without numba.")
        return res({unit_id: np.nan for unit_id in unit_ids}, {unit_id: 0 for unit_id in unit_ids})

    num_spikes = _get_num_spikes_dict(sorting_analyzer, periods, max_spikes_per_batch)

    fs = sorting_analyzer.sampling_frequency
    t_c = int(round(censored_period_ms * fs * 1e-3))
    t_r = int(round(refractory_period_ms * fs * 1e-3))

    total_samples = compute_total_samples_per_unit(sorting_analyzer, periods=periods)

    all_nb_violations = np.zeros(len(sorting_analyzer.unit_ids), dtype="int64")
    for u, spike_train, num_context in _iter_unit_trains_with_context(
        sorting_analyzer, t_r, periods, max_spikes_per_batch
    ):
        all_nb_violations[u] += _compute_rp_violations_numba(spike_train, t_c, t_r) - _compute_rp_violations_numba(
            spike_train[:num_context], t_c, t_r
        )

    nb_violations = {}
    rp_contamination = {}
    for unit_id in unit_ids:
        if num_spikes[unit_id] == 0:
            rp_contamination[unit_id] = np.nan
            nb_violations[unit_id] = -1
            continue

        nb_violations[unit_id] = int(all_nb_violations[sorting_analyzer.sorting.id_to_index(unit_id)])
        total_samples_unit = total_samples[unit_id]

        rp_contamination[unit_id] = _compute_rp_contamination_one_unit(
            nb_violations[unit_id],
            num_spikes[unit_id],
            total_samples_unit,
            t_c,
            t_r,
        )

    return res(rp_contamination, nb_violations)


class RPViolation(BaseMetric):
    metric_name = "rp_violation"
    metric_function = compute_refrac_period_violations
    metric_params = {"refractory_period_ms": 1.0, "censored_period_ms": 0.0}
    metric_columns = {"rp_contamination": float, "rp_violations": int}
    metric_descriptions = {
        "rp_contamination": "Refractory period contamination described in Llobet & Wyngaard 2022.",
        "rp_violations": "Number of refractory period violations.",
    }
    supports_periods = True
    supports_spike_batches = True


def compute_sliding_rp_violations(
    sorting_analyzer,
    unit_ids=None,
    periods=None,
    min_spikes=0,
    bin_size_ms=0.25,
    window_size_s=1,
    exclude_ref_period_below_ms=0.5,
    max_ref_period_ms=10,
    contamination_values=None,
    max_spikes_per_batch=1_000_000,
):
    """
    Compute sliding refractory period violations, a metric developed by IBL which computes
    contamination by using a sliding refractory period.
    This metric computes the minimum contamination with at least 90% confidence.

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        A SortingAnalyzer object.
    unit_ids : list or None
        List of unit ids to compute the sliding RP violations. If None, all units are used.
    periods : array of unit_period_dtype | None, default: None
        Periods (segment_index, start_sample_index, end_sample_index, unit_index)
        on which to compute the metric. If None, the entire recording duration is used.
    min_spikes : int, default: 0
        Contamination  is set to np.nan if the unit has less than this many
        spikes across all segments.
    bin_size_ms : float, default: 0.25
        The size of binning for the autocorrelogram in ms.
    window_size_s : float, default: 1
        Window in seconds to compute correlogram.
    exclude_ref_period_below_ms : float, default: 0.5
        Refractory periods below this value are excluded.
    max_ref_period_ms : float, default: 10
        Maximum refractory period to test in ms.
    contamination_values : 1d array or None, default: None
        The contamination values to test, If None, it is set to np.arange(0.5, 35.5, 0.5).
    max_spikes_per_batch : int, default: 1_000_000
        Maximum number of spikes loaded in memory at once.

    Returns
    -------
    contamination : dict of floats
        The minimum contamination at 90% confidence.

    References
    ----------
    Based on metrics described in [IBL]_
    This code was adapted from:
    https://github.com/SteinmetzLab/slidingRefractory/blob/1.0.0/python/slidingRP/metrics.py
    """
    from spikeinterface.postprocessing.correlograms import _make_bins

    total_durations = compute_total_durations_per_unit(sorting_analyzer, periods=periods)
    num_spikes = _get_num_spikes_dict(sorting_analyzer, periods, max_spikes_per_batch)

    if unit_ids is None:
        unit_ids = sorting_analyzer.unit_ids

    # same bins as the autocorrelogram computed by slidingRP_violations(); only lags < max_ref_period_ms are used
    bins, _, bin_size = _make_bins(sorting_analyzer.sorting, 2 * window_size_s * 1000, bin_size_ms)
    positive_bin_edges_s = bins[len(bins) // 2 :] / 1000
    num_rp_bins = int(max_ref_period_ms / 1000 / (positive_bin_edges_s[1] - positive_bin_edges_s[0]))
    correlograms = np.zeros((len(sorting_analyzer.unit_ids), num_rp_bins), dtype="int64")
    for u, spike_train, num_context in _iter_unit_trains_with_context(
        sorting_analyzer, num_rp_bins * bin_size, periods, max_spikes_per_batch
    ):
        correlograms[u] += _auto_correlogram_positive_lags(spike_train, bin_size, num_rp_bins)
        correlograms[u] -= _auto_correlogram_positive_lags(spike_train[:num_context], bin_size, num_rp_bins)

    contamination = {}
    for unit_id in unit_ids:
        if num_spikes[unit_id] <= min_spikes:
            contamination[unit_id] = np.nan
            continue
        contamination[unit_id] = _sliding_rp_violations_from_correlogram(
            correlograms[sorting_analyzer.sorting.id_to_index(unit_id)],
            positive_bin_edges_s,
            num_spikes[unit_id],
            total_durations[unit_id],
            exclude_ref_period_below_ms,
            max_ref_period_ms,
            contamination_values,
        )

    return contamination


class SlidingRPViolation(BaseMetric):
    metric_name = "sliding_rp_violation"
    metric_function = compute_sliding_rp_violations
    metric_params = {
        "min_spikes": 0,
        "bin_size_ms": 0.25,
        "window_size_s": 1,
        "exclude_ref_period_below_ms": 0.5,
        "max_ref_period_ms": 10,
        "contamination_values": None,
    }
    metric_columns = {"sliding_rp_violation": float}
    metric_descriptions = {
        "sliding_rp_violation": "Minimum contamination at 90% confidence using sliding refractory period method."
    }
    supports_periods = True
    supports_spike_batches = True


def compute_synchrony_metrics(
    sorting_analyzer, unit_ids=None, periods=None, synchrony_sizes=None, max_spikes_per_batch=1_000_000
):
    """
    Compute synchrony metrics. Synchrony metrics represent the rate of occurrences of
    spikes at the exact same sample index, with synchrony sizes 2, 4 and 8.

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        A SortingAnalyzer object.
    unit_ids : list or None, default: None
        List of unit ids to compute the synchrony metrics. If None, all units are used.
    periods : array of unit_period_dtype | None, default: None
        Periods (segment_index, start_sample_index, end_sample_index, unit_index)
        on which to compute the metric. If None, the entire recording duration is used.
    synchrony_sizes: None, default: None
        Deprecated argument. Please use private `_get_synchrony_counts` if you need finer control over number of synchronous spikes.
    max_spikes_per_batch : int, default: 1_000_000
        Maximum number of spikes loaded in memory at once.

    Returns
    -------
    sync_spike_{X} : dict
        The synchrony metric for synchrony size X.

    References
    ----------
    Based on concepts described in [Grün]_
    This code was adapted from `Elephant - Electrophysiology Analysis Toolkit <https://github.com/NeuralEnsemble/elephant/blob/master/elephant/spike_train_synchrony.py#L245>`_
    """

    if synchrony_sizes is not None:
        warning_message = "Custom `synchrony_sizes` is deprecated; the `synchrony_metrics` will be computed using `synchrony_sizes = [2,4,8]`"
        warnings.warn(warning_message, FutureWarning, stacklevel=2)

    synchrony_sizes = np.array([2, 4, 8])

    res = namedtuple("synchrony_metrics", [f"sync_spike_{size}" for size in synchrony_sizes])

    if unit_ids is None:
        unit_ids = sorting_analyzer.unit_ids

    num_spikes = _get_num_spikes_dict(sorting_analyzer, periods, max_spikes_per_batch)
    all_unit_ids = sorting_analyzer.unit_ids

    # batches never split spikes sharing a sample index, so counts can be summed across batches
    synchrony_counts = np.zeros((synchrony_sizes.size, len(all_unit_ids)), dtype=np.int64)
    for segment_index, sample_index, unit_index, _ in iter_spike_batches(
        sorting_analyzer, max_spikes_per_batch, periods
    ):
        spikes = np.zeros(sample_index.size, dtype=minimum_spike_dtype)
        spikes["sample_index"] = sample_index
        spikes["unit_index"] = unit_index
        spikes["segment_index"] = segment_index
        synchrony_counts += _get_synchrony_counts(spikes, synchrony_sizes, all_unit_ids)

    synchrony_metrics_dict = {}
    for sync_idx, synchrony_size in enumerate(synchrony_sizes):
        sync_id_metrics_dict = {}
        for i, unit_id in enumerate(all_unit_ids):
            if unit_id not in unit_ids:
                continue
            if num_spikes[unit_id] != 0:
                sync_id_metrics_dict[unit_id] = synchrony_counts[sync_idx][i] / num_spikes[unit_id]
            else:
                sync_id_metrics_dict[unit_id] = -1
        synchrony_metrics_dict[f"sync_spike_{synchrony_size}"] = sync_id_metrics_dict

    return res(**synchrony_metrics_dict)


class Synchrony(BaseMetric):
    metric_name = "synchrony"
    metric_function = compute_synchrony_metrics
    metric_columns = {"sync_spike_2": float, "sync_spike_4": float, "sync_spike_8": float}
    metric_descriptions = {
        "sync_spike_2": "Fraction of spikes that are synchronous with at least one other spike.",
        "sync_spike_4": "Fraction of spikes that are synchronous with at least three other spikes.",
        "sync_spike_8": "Fraction of spikes that are synchronous with at least seven other spikes.",
    }
    supports_periods = True
    supports_spike_batches = True


def compute_firing_ranges(
    sorting_analyzer, unit_ids=None, periods=None, bin_size_s=5, percentiles=(5, 95), max_spikes_per_batch=1_000_000
):
    """
    Calculate firing range, the range between the 5th and 95th percentiles of the firing rates distribution
    computed in non-overlapping time bins.

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        A SortingAnalyzer object.
    unit_ids : list or None
        List of unit ids to compute the firing range. If None, all units are used.
    periods : array of unit_period_dtype | None, default: None
        Periods (segment_index, start_sample_index, end_sample_index, unit_index)
        on which to compute the metric. If None, the entire recording duration is used.
    bin_size_s : float, default: 5
        The size of the bin in seconds.
    percentiles : tuple, default: (5, 95)
        The percentiles to compute.
    max_spikes_per_batch : int, default: 1_000_000
        Maximum number of spikes loaded in memory at once.

    Returns
    -------
    firing_ranges : dict
        The firing range for each unit.

    Notes
    -----
    Designed by Simon Musall and ported to SpikeInterface by Alessio Buccino.
    """
    sampling_frequency = sorting_analyzer.sampling_frequency
    bin_size_samples = int(bin_size_s * sampling_frequency)
    sorting = sorting_analyzer.sorting
    segment_samples = [
        sorting_analyzer.get_num_samples(segment_index) for segment_index in range(sorting_analyzer.get_num_segments())
    ]

    if unit_ids is None:
        unit_ids = sorting.unit_ids

    num_spikes = _get_num_spikes_dict(sorting_analyzer, periods, max_spikes_per_batch)
    total_samples = compute_total_samples_per_unit(sorting_analyzer, periods=periods)

    # spike trains are concatenated across segments, since bin edges are cumulative
    bin_edges_per_unit = compute_bin_edges_per_unit(
        sorting,
        segment_samples=segment_samples,
        periods=periods,
        bin_duration_s=bin_size_s,
    )
    spike_counts = _histogram_spikes_per_unit(sorting_analyzer, bin_edges_per_unit, periods, max_spikes_per_batch)

    # finally we compute the percentiles
    firing_ranges = {}
    failed_units = []
    for unit_id in unit_ids:
        if num_spikes[unit_id] == 0 or total_samples[unit_id] < bin_size_samples:
            failed_units.append(unit_id)
            firing_ranges[unit_id] = np.nan
            continue
        # percentiles are linear, so take them on the counts and divide once (no float copy of the counts)
        low, high = np.percentile(spike_counts[unit_id], [percentiles[0], percentiles[1]])
        firing_ranges[unit_id] = (high - low) / bin_size_s
    if len(failed_units) > 0:
        warnings.warn(
            f"Firing range could not be computed for units {failed_units} "
            f"because they have no spikes or the total duration is less than bin size."
        )

    return firing_ranges


class FiringRange(BaseMetric):
    metric_name = "firing_range"
    metric_function = compute_firing_ranges
    metric_params = {"bin_size_s": 5, "percentiles": (5, 95)}
    metric_columns = {"firing_range": float}
    metric_descriptions = {
        "firing_range": "Range between the percentiles (default: 5th and 95th) of the firing rates distribution."
    }
    supports_periods = True
    supports_spike_batches = True


def compute_amplitude_cv_metrics(
    sorting_analyzer,
    unit_ids=None,
    periods=None,
    average_num_spikes_per_bin=50,
    percentiles=(5, 95),
    min_num_bins=10,
    amplitude_extension="spike_amplitudes",
    max_spikes_per_batch=1_000_000,
):
    """
    Calculate coefficient of variation of spike amplitudes within defined temporal bins.
    From the distribution of coefficient of variations, both the median and the "range" (the distance between the
    percentiles defined by `percentiles` parameter) are returned.

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        A SortingAnalyzer object.
    unit_ids : list or None
        List of unit ids to compute the amplitude spread. If None, all units are used.
    periods : array of unit_period_dtype | None, default: None
        Periods (segment_index, start_sample_index, end_sample_index, unit_index)
        on which to compute the metric. If None, the entire recording duration is used.
    average_num_spikes_per_bin : int, default: 50
        The average number of spikes per bin. This is used to estimate a temporal bin size using the firing rate
        of each unit. For example, if a unit has a firing rate of 10 Hz, amd the average number of spikes per bin is
        100, then the temporal bin size will be 100/10 Hz = 10 s.
    percentiles : tuple, default: (5, 95)
        The percentile values from which to calculate the range.
    min_num_bins : int, default: 10
        The minimum number of bins to compute the median and range. If the number of bins is less than this then
        the median and range are set to NaN.
    amplitude_extension : str, default: "spike_amplitudes"
        The name of the extension to load the amplitudes from. "spike_amplitudes" or "amplitude_scalings".
    max_spikes_per_batch : int, default: 1_000_000
        Maximum number of spikes loaded in memory at once.

    Returns
    -------
    amplitude_cv_median : dict
        The median of the CV
    amplitude_cv_range : dict
        The range of the CV, computed as the distance between the percentiles.

    Notes
    -----
    Designed by Simon Musall and Alessio Buccino.
    """
    check_has_required_extensions("amplitude_cv", sorting_analyzer)
    res = namedtuple("amplitude_cv", ["amplitude_cv_median", "amplitude_cv_range"])
    assert amplitude_extension in (
        "spike_amplitudes",
        "amplitude_scalings",
    ), "Invalid amplitude_extension. It can be either 'spike_amplitudes' or 'amplitude_scalings'"
    if unit_ids is None:
        unit_ids = sorting_analyzer.unit_ids

    total_durations = compute_total_durations_per_unit(sorting_analyzer, periods=periods)
    num_spikes = _get_num_spikes_dict(sorting_analyzer, periods, max_spikes_per_batch)

    # bins and amplitude means are computed for each segment
    bin_edges = []
    for unit_id in sorting_analyzer.unit_ids:
        if num_spikes[unit_id] == 0:
            bin_edges.append([np.array([])] * sorting_analyzer.get_num_segments())
            continue
        firing_rate = num_spikes[unit_id] / total_durations[unit_id]
        temporal_bin_size_samples = int(
            (average_num_spikes_per_bin / firing_rate) * sorting_analyzer.sampling_frequency
        )
        bin_edges.append(
            [
                np.arange(0, sorting_analyzer.get_num_samples(segment_index) + 1, temporal_bin_size_samples)
                for segment_index in range(sorting_analyzer.get_num_segments())
            ]
        )
    amplitude_stds, amplitude_sums, amplitude_counts = _reduce_values_per_bin(
        sorting_analyzer,
        _get_spike_data_array(sorting_analyzer, amplitude_extension),
        bin_edges,
        np.std,
        1,
        periods,
        max_spikes_per_batch,
    )

    amplitude_cv_medians, amplitude_cv_ranges = {}, {}
    for unit_id in unit_ids:
        if num_spikes[unit_id] == 0:
            amplitude_cv_medians[unit_id] = np.nan
            amplitude_cv_ranges[unit_id] = np.nan
            continue
        unit_index = sorting_analyzer.sorting.id_to_index(unit_id)
        with np.errstate(invalid="ignore", divide="ignore"):
            amp_means = np.abs(amplitude_sums[unit_index] / amplitude_counts[unit_index])
        # empty bins (and segments) give NaN spreads, as np.std of an empty array
        amp_spreads = np.concatenate([stds / amp_mean for stds, amp_mean in zip(amplitude_stds[unit_index], amp_means)])

        if len(amp_spreads) < min_num_bins:
            amplitude_cv_medians[unit_id] = np.nan
            amplitude_cv_ranges[unit_id] = np.nan
        else:
            amplitude_cv_medians[unit_id] = np.median(amp_spreads)
            amplitude_cv_ranges[unit_id] = np.percentile(amp_spreads, percentiles[1]) - np.percentile(
                amp_spreads, percentiles[0]
            )

    return res(amplitude_cv_medians, amplitude_cv_ranges)


class AmplitudeCV(BaseMetric):
    metric_name = "amplitude_cv"
    metric_function = compute_amplitude_cv_metrics
    metric_params = {
        "average_num_spikes_per_bin": 50,
        "percentiles": (5, 95),
        "min_num_bins": 10,
        "amplitude_extension": "spike_amplitudes",
    }
    metric_columns = {"amplitude_cv_median": float, "amplitude_cv_range": float}
    metric_descriptions = {
        "amplitude_cv_median": "Median of the coefficient of variation of spike amplitudes within temporal bins.",
        "amplitude_cv_range": "Range of the coefficient of variation of spike amplitudes within temporal bins.",
    }
    supports_periods = True
    supports_spike_batches = True
    depend_on = ["spike_amplitudes|amplitude_scalings"]


def compute_amplitude_cutoffs(
    sorting_analyzer,
    unit_ids=None,
    periods=None,
    num_histogram_bins=500,
    histogram_smoothing_value=3,
    amplitudes_bins_min_ratio=5,
    max_spikes_per_unit=100_000,
    max_spikes_per_batch=1_000_000,
):
    """
    Calculate approximate fraction of spikes missing from a distribution of amplitudes.

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        A SortingAnalyzer object.
    unit_ids : list or None
        List of unit ids to compute the amplitude cutoffs. If None, all units are used.
    periods : array of unit_period_dtype | None, default: None
        Periods (segment_index, start_sample_index, end_sample_index, unit_index)
        on which to compute the metric. If None, the entire recording duration is used.
    num_histogram_bins : int, default: 100
        The number of bins to use to compute the amplitude histogram.
    histogram_smoothing_value : int, default: 3
        Controls the smoothing applied to the amplitude histogram.
    amplitudes_bins_min_ratio : int, default: 5
        The minimum ratio between number of amplitudes for a unit and the number of bins.
        If the ratio is less than this threshold, the amplitude_cutoff for the unit is set
        to NaN.
    max_spikes_per_unit : int | None, default: 100_000
        If a unit has more spikes, the metric is computed on every k-th spike only (evenly spread in time),
        with k = ceil(num_spikes / max_spikes_per_unit), to bound memory. If None, all spikes are used.
    max_spikes_per_batch : int, default: 1_000_000
        Maximum number of spikes loaded in memory at once.

    Returns
    -------
    all_fraction_missing : dict of floats
        Estimated fraction of missing spikes, based on the amplitude distribution, for each unit ID.


    Notes
    -----
    This approach assumes the amplitude histogram is symmetric (not valid in the presence of drift).
    Amplitudes are extracted from the "amplitude_scalings" extension. If that is not available,
    the amplitude cutoff is computed from the "spike_amplitudes" extension for backward compatibility,
    but this will be removed in 0.106.0 since it's less reliable.

    References
    ----------
    Inspired by metric described in [Hill]_

    This code was adapted from:
    https://github.com/AllenInstitute/ecephys_spike_sorting/tree/master/ecephys_spike_sorting/modules/quality_metrics

    """
    check_has_required_extensions("amplitude_cutoff", sorting_analyzer)
    if unit_ids is None:
        unit_ids = sorting_analyzer.unit_ids

    all_fraction_missing = {}

    if not sorting_analyzer.has_extension("amplitude_scalings"):
        warnings.warn(
            "Amplitude scalings extension not found. Falling back to spike amplitudes which is less reliable."
            "This fallback will be removed in 0.106.0, when amplitude_scalings will be required to compute this metric",
            DeprecationWarning,
            stacklevel=2,
        )
        extension_name = "spike_amplitudes"
    else:
        extension_name = "amplitude_scalings"

    amplitudes_by_units = _get_values_by_unit(
        sorting_analyzer,
        _get_spike_data_array(sorting_analyzer, extension_name),
        periods,
        max_spikes_per_unit,
        max_spikes_per_batch,
    )

    for unit_id in unit_ids:
        amplitudes = amplitudes_by_units[unit_id]

        if np.median(amplitudes) < 0:  # amplitude_cutoff expects positive amplitudes
            amplitudes = -amplitudes
        all_fraction_missing[unit_id] = amplitude_cutoff(
            amplitudes,
            num_histogram_bins,
            histogram_smoothing_value,
            amplitudes_bins_min_ratio,
        )

    units_with_few_spikes = [unit_id for unit_id, amp_cutoff in all_fraction_missing.items() if np.isnan(amp_cutoff)]
    if len(units_with_few_spikes) > 0:
        min_num_spikes = amplitudes_bins_min_ratio * num_histogram_bins
        warnings.warn(
            f"Amplitude cutoff set to NaN for units {units_with_few_spikes}: too few spikes (< {min_num_spikes})."
        )

    return all_fraction_missing


class AmplitudeCutoff(BaseMetric):
    metric_name = "amplitude_cutoff"
    metric_function = compute_amplitude_cutoffs
    metric_params = {
        "num_histogram_bins": 100,
        "histogram_smoothing_value": 3,
        "amplitudes_bins_min_ratio": 5,
        "max_spikes_per_unit": 100_000,
    }
    metric_columns = {"amplitude_cutoff": float}
    metric_descriptions = {
        "amplitude_cutoff": "Estimated fraction of missing spikes, based on the amplitude distribution."
    }
    supports_periods = True
    supports_spike_batches = True
    depend_on = ["amplitude_scalings|spike_amplitudes"]


def compute_amplitude_medians(
    sorting_analyzer, unit_ids=None, periods=None, max_spikes_per_unit=100_000, max_spikes_per_batch=1_000_000
):
    """
    Compute median of the amplitude distributions.

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        A SortingAnalyzer object.
    unit_ids : list or None
        List of unit ids to compute the amplitude medians. If None, all units are used.
    periods : array of unit_period_dtype | None, default: None
        Periods (segment_index, start_sample_index, end_sample_index, unit_index)
        on which to compute the metric. If None, the entire recording duration is used.
    max_spikes_per_unit : int | None, default: 100_000
        If a unit has more spikes, the metric is computed on every k-th spike only (evenly spread in time),
        with k = ceil(num_spikes / max_spikes_per_unit), to bound memory. If None, all spikes are used.
    max_spikes_per_batch : int, default: 1_000_000
        Maximum number of spikes loaded in memory at once.

    Returns
    -------
    all_amplitude_medians : dict
        Estimated amplitude median for each unit ID.

    References
    ----------
    Inspired by metric described in [IBL]_
    This code is ported from:
    https://github.com/int-brain-lab/ibllib/blob/master/brainbox/metrics/single_units.py
    """
    check_has_required_extensions("amplitude_median", sorting_analyzer)
    if unit_ids is None:
        unit_ids = sorting_analyzer.unit_ids

    all_amplitude_medians = {}
    amplitudes_by_units = _get_values_by_unit(
        sorting_analyzer,
        _get_spike_data_array(sorting_analyzer, "spike_amplitudes"),
        periods,
        max_spikes_per_unit,
        max_spikes_per_batch,
    )
    for unit_id in unit_ids:
        all_amplitude_medians[unit_id] = np.median(amplitudes_by_units[unit_id])

    return all_amplitude_medians


class AmplitudeMedian(BaseMetric):
    metric_name = "amplitude_median"
    metric_function = compute_amplitude_medians
    metric_params = {"max_spikes_per_unit": 100_000}
    metric_columns = {"amplitude_median": float}
    metric_descriptions = {"amplitude_median": "Median of the amplitude distributions for each unit in µV."}
    supports_periods = True
    supports_spike_batches = True
    depend_on = ["spike_amplitudes"]


def compute_noise_cutoffs(
    sorting_analyzer,
    unit_ids=None,
    periods=None,
    high_quantile=0.25,
    low_quantile=0.1,
    n_bins=100,
    max_spikes_per_unit=100_000,
    max_spikes_per_batch=1_000_000,
):
    """
    A metric to determine if a unit's amplitude distribution is cut off as it approaches zero, without assuming a Gaussian distribution.

    Based on the histogram of the (transformed) amplitude:

    1. This method compares counts in the lower-amplitude bins to counts in the top 'high_quantile' of the amplitude range.
    It computes the mean and std of an upper quantile of the distribution, and calculates how many standard deviations away
    from that mean the lower-quantile bins lie.

    2. The method also compares the counts in the lower-amplitude bins to the count in the highest bin and return their ratio.

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        A SortingAnalyzer object.
    unit_ids : list or None
        List of unit ids to compute the amplitude cutoffs. If None, all units are used.
    periods : array of unit_period_dtype | None, default: None
        Periods (segment_index, start_sample_index, end_sample_index, unit_index)
        on which to compute the metric. If None, the entire recording duration is used.
    high_quantile : float, default: 0.25
        Quantile of the amplitude range above which values are treated as "high" (e.g. 0.25 = top 25%), the reference region.
    low_quantile : int, default: 0.1
        Quantile of the amplitude range below which values are treated as "low" (e.g. 0.1 = lower 10%), the test region.
    n_bins: int, default: 100
        The number of bins to use to compute the amplitude histogram.
    max_spikes_per_unit : int | None, default: 100_000
        If a unit has more spikes, the metric is computed on every k-th spike only (evenly spread in time),
        with k = ceil(num_spikes / max_spikes_per_unit), to bound memory. If None, all spikes are used.
    max_spikes_per_batch : int, default: 1_000_000
        Maximum number of spikes loaded in memory at once.

    Returns
    -------
    noise_cutoff_dict : dict of floats
        Estimated metrics based on the amplitude distribution, for each unit ID.

    References
    ----------
    Inspired by metric described in [IBL2024]_

    """
    check_has_required_extensions("noise_cutoff", sorting_analyzer)
    res = namedtuple("cutoff_metrics", ["noise_cutoff", "noise_ratio"])
    if unit_ids is None:
        unit_ids = sorting_analyzer.unit_ids

    noise_cutoff_dict = {}
    noise_ratio_dict = {}

    available_extension = (
        "spike_amplitudes" if sorting_analyzer.has_extension("spike_amplitudes") else "amplitude_scalings"
    )
    amplitudes_by_units = _get_values_by_unit(
        sorting_analyzer,
        _get_spike_data_array(sorting_analyzer, available_extension),
        periods,
        max_spikes_per_unit,
        max_spikes_per_batch,
    )

    for unit_id in unit_ids:
        amplitudes = amplitudes_by_units[unit_id]
        if len(amplitudes) == 0:
            cutoff, ratio = np.nan, np.nan
            continue

        if np.median(amplitudes) < 0:  # _noise_cutoff expects positive amplitudes
            amplitudes = -amplitudes

        cutoff, ratio = _noise_cutoff(amplitudes, high_quantile=high_quantile, low_quantile=low_quantile, n_bins=n_bins)
        noise_cutoff_dict[unit_id] = cutoff
        noise_ratio_dict[unit_id] = ratio

    return res(noise_cutoff_dict, noise_ratio_dict)


class NoiseCutoff(BaseMetric):
    metric_name = "noise_cutoff"
    metric_function = compute_noise_cutoffs
    metric_params = {"high_quantile": 0.25, "low_quantile": 0.1, "n_bins": 100, "max_spikes_per_unit": 100_000}
    metric_columns = {"noise_cutoff": float, "noise_ratio": float}
    metric_descriptions = {
        "noise_cutoff": (
            "Estimated metric based on the amplitude distribution indicating how many standard deviations "
            "the lower-amplitude bins lie from the mean of the high-amplitude bins."
        ),
        "noise_ratio": "Ratio of counts in the lower-amplitude bins to the count in the highest bin.",
    }
    supports_periods = True
    supports_spike_batches = True
    depend_on = ["spike_amplitudes|amplitude_scalings"]


def compute_drift_metrics(
    sorting_analyzer,
    unit_ids=None,
    periods=None,
    interval_s=60,
    min_spikes_per_interval=100,
    direction="y",
    min_fraction_valid_intervals=0.5,
    min_num_bins=2,
    return_positions=False,
    max_spikes_per_batch=1_000_000,
):
    """
    Compute drifts metrics using estimated spike locations.
    Over the duration of the recording, the drift signal for each unit is calculated as the median
    position in an interval with respect to the overall median positions over the entire duration
    (reference position).

    The following metrics are computed for each unit (in µm):

    * drift_ptp: peak-to-peak of the drift signal
    * drift_std: standard deviation of the drift signal
    * drift_mad: median absolute deviation of the drift signal

    Requires "spike_locations" extension. If this is not present, metrics are set to NaN.

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        A SortingAnalyzer object.
    unit_ids : list or None, default: None
        List of unit ids to compute the drift metrics. If None, all units are used.
    periods : array of unit_period_dtype | None, default: None
        Periods (segment_index, start_sample_index, end_sample_index, unit_index)
        on which to compute the metric. If None, the entire recording duration is used.
    interval_s : int, default: 60
        Interval length is seconds for computing spike depth.
    min_spikes_per_interval : int, default: 100
        Minimum number of spikes for computing depth in an interval.
    direction : "x" | "y" | "z", default: "y"
        The direction along which drift metrics are estimated.
    min_fraction_valid_intervals : float, default: 0.5
        The fraction of valid (not NaN) position estimates to estimate drifts.
        E.g., if 0.5 at least 50% of estimated positions in the intervals need to be valid,
        otherwise drift metrics are set to None.
    min_num_bins : int, default: 2
        Minimum number of bins required to return a valid metric value. In case there are
        less bins, the metric values are set to NaN.
    return_positions : bool, default: False
        If True, median positions are returned (for debugging).
    max_spikes_per_batch : int, default: 1_000_000
        Maximum number of spikes loaded in memory at once.

    Returns
    -------
    drift_ptp : dict
        The drift signal peak-to-peak in µm.
    drift_std : dict
        The drift signal standard deviation in µm.
    drift_mad : dict
        The drift signal median absolute deviation in µm.
    median_positions : dict (optional)
        The median positions of each unit in each interval, concatenated across segments
        (only returned if return_positions=True).

    Notes
    -----
    For multi-segment object, segments are concatenated before the computation. This means that if
    there are large displacements in between segments, the resulting metric values will be very high.
    """
    check_has_required_extensions("drift", sorting_analyzer)
    res = namedtuple("drift_metrics", ["drift_ptp", "drift_std", "drift_mad"])
    sorting = sorting_analyzer.sorting
    if unit_ids is None:
        unit_ids = sorting.unit_ids

    spike_locations = _get_spike_data_array(sorting_analyzer, "spike_locations")
    names = spike_locations.dtype.names
    assert direction in names, f"Direction {direction} is invalid. Available directions: {names}"

    segment_samples = [sorting_analyzer.get_num_samples(i) for i in range(sorting_analyzer.get_num_segments())]
    bin_edges_for_units = compute_bin_edges_per_unit(
        sorting, segment_samples=segment_samples, periods=periods, bin_duration_s=interval_s, concatenated=False
    )
    bin_edges = [[np.asarray(edges) for edges in bin_edges_for_units[unit_id]] for unit_id in sorting.unit_ids]
    bin_medians, location_sums, _ = _reduce_values_per_bin(
        sorting_analyzer,
        spike_locations,
        bin_edges,
        np.median,
        min_spikes_per_interval,
        periods,
        max_spikes_per_batch,
        field=direction,
    )
    failed_units = []

    # we need
    drift_ptps = {}
    drift_stds = {}
    drift_mads = {}

    median_position_segments = {}
    reference_positions = {}
    for unit_id in unit_ids:
        unit_index = sorting.id_to_index(unit_id)
        if any(len(edges) - 1 < min_num_bins for edges in bin_edges[unit_index]):
            failed_units.append(unit_id)
        median_position_segments[unit_id] = np.concatenate(bin_medians[unit_index])
        # ptp / std / mad do not depend on the reference position (the median of all positions), so it is
        # not computed. It is NaN only if a location is NaN (or there are no spikes, then all bins are NaN).
        reference_positions[unit_id] = np.nan if np.isnan(location_sums[unit_index]).any() else 0.0

    # finally, compute deviations and drifts
    for unit_id in unit_ids:
        # Skip units that already failed because not enough bins in at least one segment
        if unit_id in failed_units:
            drift_ptps[unit_id] = np.nan
            drift_stds[unit_id] = np.nan
            drift_mads[unit_id] = np.nan
            continue
        position_diff = median_position_segments[unit_id] - reference_positions[unit_id]
        # deal with nans: if more than 50% nans (default) --> set to nan
        if np.sum(np.isnan(position_diff)) > min_fraction_valid_intervals * len(position_diff):
            ptp_drift = np.nan
            std_drift = np.nan
            mad_drift = np.nan
            failed_units.append(unit_id)
        else:
            ptp_drift = np.nanmax(position_diff) - np.nanmin(position_diff)
            std_drift = np.nanstd(position_diff)
            mad_drift = np.nanmedian(np.abs(position_diff - np.nanmedian(position_diff)))
        drift_ptps[unit_id] = ptp_drift
        drift_stds[unit_id] = std_drift
        drift_mads[unit_id] = mad_drift

    if len(failed_units) > 0:
        warnings.warn(
            f"Drift metrics could not be computed for units {failed_units} because they have less than "
            f"{min_num_bins} bins given the specified 'interval_s' and 'min_num_bins' or not enough valid intervals."
        )

    if return_positions:
        outs = res(drift_ptps, drift_stds, drift_mads), median_position_segments
    else:
        outs = res(drift_ptps, drift_stds, drift_mads)
    return outs


class Drift(BaseMetric):
    metric_name = "drift"
    metric_function = compute_drift_metrics
    metric_params = {
        "interval_s": 60,
        "min_spikes_per_interval": 100,
        "direction": "y",
        "min_num_bins": 2,
    }
    metric_columns = {"drift_ptp": float, "drift_std": float, "drift_mad": float}
    metric_descriptions = {
        "drift_ptp": "Peak-to-peak of the drift signal in µm.",
        "drift_std": "Standard deviation of the drift signal in µm.",
        "drift_mad": "Median absolute deviation of the drift signal in µm.",
    }
    supports_periods = True
    supports_spike_batches = True
    depend_on = ["spike_locations"]


def compute_sd_ratio(
    sorting_analyzer: SortingAnalyzer,
    unit_ids=None,
    periods=None,
    censored_period_ms: float = 4.0,
    correct_for_drift: bool = True,
    correct_for_template_itself: bool = True,
    seed: int | None = None,
    max_spikes_per_batch=1_000_000,
    **job_kwargs,
):
    """
    Computes the SD (Standard Deviation) of each unit's spike amplitudes, and compare it to the SD of noise.
    In this case, noise refers to the global voltage trace on the same channel as the best channel of the unit.
    (ideally (not implemented yet), the noise would be computed outside of spikes from the unit itself).

    TODO: Take jitter into account.

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        A SortingAnalyzer object.
    unit_ids : list or None, default: None
        The list of unit ids to compute this metric. If None, all units are used.
    periods : array of unit_period_dtype | None, default: None
        Periods (segment_index, start_sample_index, end_sample_index, unit_index)
        on which to compute the metric. If None, the entire recording duration is used.
    censored_period_ms : float, default: 4.0
        The censored period in milliseconds. This is to remove any potential bursts that could affect the SD.
    correct_for_drift : bool, default: True
        If True, will subtract the amplitudes sequentiially to significantly reduce the impact of drift.
    correct_for_template_itself : bool, default:  True
        If true, will take into account that the template itself impacts the standard deviation of the noise,
        and will make a rough estimation of what that impact is (and remove it).
    seed : int | None, default: None
        Seed for the random chunks the noise SD is computed on. With a seed, the noise SD is always drawn
        again, and replaces any value `get_noise_levels` has cached on the recording.
    max_spikes_per_batch : int, default: 1_000_000
        Maximum number of spikes loaded in memory at once.
    **job_kwargs : dict, default: {}
        Keyword arguments sent to get_noise_levels.

    Returns
    -------
    sd_ratio : dict
        The ratio of the standard deviation of spike amplitudes to the standard deviation of noise, for each unit ID.
    """

    from spikeinterface.core import get_noise_levels

    check_has_required_extensions("sd_ratio", sorting_analyzer)

    sorting = sorting_analyzer.sorting

    censored_period = int(round(censored_period_ms * 1e-3 * sorting_analyzer.sampling_frequency))
    if unit_ids is None:
        unit_ids = sorting_analyzer.unit_ids

    num_spikes = _get_num_spikes_dict(sorting_analyzer, periods, max_spikes_per_batch)

    if not sorting_analyzer.has_recording():
        warnings.warn(
            "The `sd_ratio` metric cannot work with a recordless SortingAnalyzer object"
            "SD ratio metric will be set to NaN"
        )
        return {unit_id: np.nan for unit_id in unit_ids}

    if not HAVE_NUMBA:
        warnings.warn(
            "'sd_ratio' metric computation requires numba. Install it with >>> pip install numba. "
            "SD ratio metric will be set to NaN"
        )
        return {unit_id: np.nan for unit_id in unit_ids}
    job_kwargs["progress_bar"] = False
    # with a seed, draw again rather than reuse a noise SD cached on the recording
    seed_kwargs = {} if seed is None else dict(random_slices_kwargs=dict(seed=seed), force_recompute=True)
    noise_levels = get_noise_levels(
        sorting_analyzer.recording,
        return_in_uV=sorting_analyzer.return_in_uV,
        method="std",
        **seed_kwargs,
        **job_kwargs,
    )

    main_channels = sorting_analyzer.get_main_channels(outputs="index", with_dict=True)

    if correct_for_template_itself:
        # number of spikes over the whole recording (not restricted to periods)
        n_spikes = _get_num_spikes_dict(sorting_analyzer, None, max_spikes_per_batch)
        templates_array = get_dense_templates_array(sorting_analyzer, return_in_uV=sorting_analyzer.return_in_uV)

    # per unit: [count, mean, M2] (Welford) of the amplitudes kept after censoring, and of their successive diffs
    num_units = len(sorting.unit_ids)
    amplitude_stats = np.zeros((num_units, 3))
    diff_stats = np.zeros((num_units, 3))
    last_amplitudes = np.zeros(num_units)
    last_kept_samples = np.zeros(num_units, dtype="int64")
    current_segment = None
    for segment_index, sample_index, unit_index, data in iter_spike_batches(
        sorting_analyzer,
        max_spikes_per_batch,
        periods,
        extension_arrays={"amplitudes": _get_spike_data_array(sorting_analyzer, "spike_amplitudes")},
    ):
        if segment_index != current_segment:
            # censoring restarts in each segment, while diffs are taken on amplitudes concatenated across segments
            last_kept_samples[:] = np.iinfo("int64").min // 2
            current_segment = segment_index
        _accumulate_censored_amplitude_stats(
            sample_index,
            unit_index,
            data["amplitudes"].astype("float64"),
            censored_period,
            last_kept_samples,
            last_amplitudes,
            amplitude_stats,
            diff_stats,
        )

    sd_ratio = {}

    for unit_id in unit_ids:
        if num_spikes[unit_id] == 0:
            sd_ratio[unit_id] = np.nan
            continue
        unit_index = sorting.id_to_index(unit_id)
        num_kept = amplitude_stats[unit_index, 0]

        if num_kept == 0:
            sd_ratio[unit_id] = np.nan
        elif num_kept == 1:
            sd_ratio[unit_id] = 0.0
        else:
            if correct_for_drift:
                unit_std = np.sqrt(diff_stats[unit_index, 2] / diff_stats[unit_index, 0]) / np.sqrt(2)
            else:
                unit_std = np.sqrt(amplitude_stats[unit_index, 2] / num_kept)

            best_channel = main_channels[unit_id]
            std_noise = noise_levels[best_channel]

            if correct_for_template_itself:
                # template = sorting_analyzer.get_template(unit_id, force_dense=True)[:, best_channel]
                template = templates_array[unit_index, :, best_channel]

                # Computing the variance of a trace that is all 0 and n_spikes non-overlapping template.
                # TODO: Take into account that templates for different segments might differ.
                p = len(template) * n_spikes[unit_id] / sorting_analyzer.get_total_samples()
                template_variance = p * np.mean(template**2) - p**2 * np.mean(template) ** 2

                std_noise = np.sqrt(std_noise**2 - template_variance)

            sd_ratio[unit_id] = unit_std / std_noise

    return sd_ratio


class SDRatio(BaseMetric):
    metric_name = "sd_ratio"
    metric_function = compute_sd_ratio
    metric_params = {
        "censored_period_ms": 4.0,
        "correct_for_drift": True,
        "correct_for_template_itself": True,
        "seed": None,
    }
    metric_columns = {"sd_ratio": float}
    metric_descriptions = {
        "sd_ratio": "Ratio between the standard deviation of spike amplitudes and the standard deviation of noise."
    }
    needs_recording = True
    supports_periods = True
    supports_spike_batches = True
    depend_on = ["templates", "spike_amplitudes"]


# Group metrics into categories
misc_metrics_list = [
    NumSpikes,
    FiringRate,
    PresenceRatio,
    SNR,
    ISIViolation,
    RPViolation,
    SlidingRPViolation,
    Synchrony,
    FiringRange,
    AmplitudeCV,
    AmplitudeCutoff,
    NoiseCutoff,
    AmplitudeMedian,
    Drift,
    SDRatio,
]


def check_has_required_extensions(metric_name, sorting_analyzer):
    metric = [m for m in misc_metrics_list if m.metric_name == metric_name][0]
    dependencies = metric.depend_on
    has_required_extensions = True
    for dep in dependencies:
        if "|" in dep:
            # at least one of the extensions is required
            ext_names = dep.split("|")
            if not any([sorting_analyzer.has_extension(ext_name) for ext_name in ext_names]):
                has_required_extensions = False
        else:
            if not sorting_analyzer.has_extension(dep):
                has_required_extensions = False
    if not has_required_extensions:
        raise ValueError(
            f"The metric '{metric_name}' requires the following extensions: {dependencies}. "
            f"Please make sure your SortingAnalyzer has the required extensions."
        )


### LOW-LEVEL FUNCTIONS ###
def presence_ratio(spike_train, bin_edges=None, num_bin_edges=None, bin_n_spikes_thres=0):
    """
    Calculate the presence ratio for a single unit.

    Parameters
    ----------
    spike_train : np.ndarray
        Spike times for this unit, in samples.
    bin_edges : np.array, optional
        Pre-computed bin edges (mutually exclusive with num_bin_edges).
    num_bin_edges : int, optional
        The number of bins edges to use to compute the presence ratio.
        (mutually exclusive with bin_edges).
    bin_n_spikes_thres : int, default: 0
        Minimum number of spikes within a bin to consider the unit active.

    Returns
    -------
    presence_ratio : float
        The presence ratio for one unit.

    """
    assert bin_edges is not None or num_bin_edges is not None, "Use either bin_edges or num_bin_edges"
    assert bin_n_spikes_thres >= 0
    if bin_edges is not None:
        bins = bin_edges
        num_bin_edges = len(bin_edges)
    else:
        bins = num_bin_edges
    h, _ = np.histogram(spike_train, bins=bins)

    return np.sum(h > bin_n_spikes_thres) / (num_bin_edges - 1)


def isi_violations(spike_trains, total_duration_s, isi_threshold_s=0.0015, min_isi_s=0):
    """
    Calculate Inter-Spike Interval (ISI) violations.

    See compute_isi_violations for additional documentation

    Parameters
    ----------
    spike_trains : list of np.ndarrays
        The spike times for each recording segment for one unit, in seconds.
    total_duration_s : float
        The total duration of the recording (in seconds).
    isi_threshold_s : float, default: 0.0015
        Threshold for classifying adjacent spikes as an ISI violation, in seconds.
        This is the biophysical refractory period.
    min_isi_s : float, default: 0
        Minimum possible inter-spike interval, in seconds.
        This is the artificial refractory period enforced
        by the data acquisition system or post-processing algorithms.

    Returns
    -------
    isi_violations_ratio : float
        The isi violation ratio described in [1].
    isi_violations_rate : float
        Rate of contaminating spikes as a fraction of overall rate.
        Higher values indicate more contamination.
    isi_violation_count : int
        Number of violations.
    """

    num_violations = 0
    num_spikes = 0

    isi_violations_ratio = np.float64(np.nan)
    isi_violations_rate = np.float64(np.nan)
    isi_violations_count = np.float64(np.nan)

    for spike_train in spike_trains:
        isis = np.diff(spike_train)
        num_spikes += len(spike_train)
        num_violations += np.sum(isis < isi_threshold_s)

    violation_time = 2 * num_spikes * (isi_threshold_s - min_isi_s)

    if num_spikes > 0:
        total_rate = num_spikes / total_duration_s
        violation_rate = num_violations / violation_time
        isi_violations_ratio = violation_rate / total_rate
        isi_violations_rate = num_violations / total_duration_s
        isi_violations_count = num_violations

    return isi_violations_ratio, isi_violations_rate, isi_violations_count


def amplitude_cutoff(
    amplitudes,
    num_histogram_bins=100,
    histogram_smoothing_value=3,
    amplitudes_bins_min_ratio=5,
):
    """
    Calculate approximate fraction of spikes missing from a distribution of amplitudes.

    Find the missing spikes from the left tail of the distribution. Assumes cutoff happens at spikes
    with lower amplitudes.

    See compute_amplitude_cutoffs for additional documentation

    Parameters
    ----------
    amplitudes : ndarray_like
        The amplitudes (in µV) of the spikes for one unit.
    num_histogram_bins : int, default: 500
        The number of bins to use to compute the amplitude histogram.
    histogram_smoothing_value : int, default: 3
        Controls the smoothing applied to the amplitude histogram.
    amplitudes_bins_min_ratio : int, default: 5
        The minimum ratio between number of amplitudes for a unit and the number of bins.
        If the ratio is less than this threshold, the amplitude_cutoff for the unit is set
        to NaN.

    Returns
    -------
    fraction_missing : float
        Estimated fraction of missing spikes, based on the amplitude distribution.

    """
    if len(amplitudes) / num_histogram_bins < amplitudes_bins_min_ratio:
        return np.nan
    else:
        from scipy.ndimage import gaussian_filter1d

        # Approximate amplitude pdf with np.histogram
        h = np.histogram(amplitudes, num_histogram_bins)[0]
        pdf = gaussian_filter1d(h, histogram_smoothing_value, mode="nearest")

        # Find number of missed spikes
        cutoff_point = pdf[0]  # >> pdf[-1] if spikes were cutoff (at lower amplitudes)
        G = np.where(pdf >= cutoff_point)[0][-1]  # last occurrence where pdf was greater than cutoff
        num_missed_spikes = np.sum(pdf[G + 1 :])  # theoretically missing spikes on the left side

        # Compute fraction of missed spikes
        fraction_missing = num_missed_spikes / (len(amplitudes) + num_missed_spikes)
        fraction_missing = min(fraction_missing, 0.5)

        return fraction_missing


def slidingRP_violations(
    sorting,
    duration,
    bin_size_ms=0.25,
    window_size_s=1,
    exclude_ref_period_below_ms=0.5,
    max_ref_period_ms=10,
    contamination_values=None,
    return_conf_matrix=False,
):
    """
    A metric developed by IBL which determines whether the refractory period violations
    by using sliding refractory periods.

    See compute_slidingRP_viol for additional documentation

    Parameters
    ----------
    sorting : Sorting
        A SpikeInterface Sorting object containing the spike times.
    bin_size_ms : float, default: 0.25
        The size (in ms) of binning for the autocorrelogram.
    window_size_s : float, default: 1
        Window in seconds to compute correlogram. Note that as opposed to the syntax in compute_correlogram(),
        the window_size here is half the duration of the total window computed
    exclude_ref_period_below_ms : float, default: 0.5
        Refractory periods below this value are excluded
    max_ref_period_ms : float, default: 10
        Maximum refractory period to test in ms.
    contamination_values : 1d array or None, default: None
        The contamination values to test, if None it is set to np.arange(0.5, 35.5, 0.5) / 100.
    return_conf_matrix : bool, default: False
        If True, the confidence matrix (n_contaminations, n_ref_periods) is returned.

    Code adapted from:
    https://github.com/SteinmetzLab/slidingRefractory/blob/master/python/slidingRP/metrics.py#L166

    Returns
    -------
    min_cont_with_90_confidence : dict of floats
        The minimum contamination with confidence > 90%.
    """
    # compute firing rate and spike count (concatenate for multi-segments)
    n_spikes = len(sorting.to_spike_vector())

    method = "numba" if HAVE_NUMBA else "numpy"

    from spikeinterface.postprocessing.correlograms import compute_correlograms

    correlograms, bins = compute_correlograms(sorting, 2 * window_size_s * 1000, bin_size_ms, method=method)
    correlogram = correlograms[0, 0]
    num_half_bins = len(correlogram) // 2

    return _sliding_rp_violations_from_correlogram(
        correlogram[num_half_bins:],
        bins[num_half_bins:] / 1000,
        n_spikes,
        duration,
        exclude_ref_period_below_ms,
        max_ref_period_ms,
        contamination_values,
        return_conf_matrix,
    )


def _sliding_rp_violations_from_correlogram(
    correlogram_positive,
    positive_bin_edges_s,
    n_spikes,
    duration,
    exclude_ref_period_below_ms=0.5,
    max_ref_period_ms=10,
    contamination_values=None,
    return_conf_matrix=False,
):
    """
    Sliding refractory period contamination from the positive-lag half of the autocorrelogram of one unit.
    See `slidingRP_violations` for details. `correlogram_positive` needs at least the bins up to `max_ref_period_ms`.
    """
    if contamination_values is None:
        # 0.5, 1, ..., 35 % (upper bound inclusive), matching the reference
        # slidingRefractory implementation (previously stopped at 34.5 %).
        contamination_values = np.arange(0.5, 35.5, 0.5) / 100  # vector of contamination values to test

    firing_rate = n_spikes / duration

    # Derive RP bin edges from the actual correlogram bins (ms → s) to avoid
    # float-to-sample rounding mismatch between bin_size_ms and the real bin width.
    actual_bin_size_s = positive_bin_edges_s[1] - positive_bin_edges_s[0]
    n_rp_bins = int(max_ref_period_ms / 1000 / actual_bin_size_s)
    rp_bin_edges = positive_bin_edges_s[: n_rp_bins + 1]
    rp_centers = (rp_bin_edges[:-1] + rp_bin_edges[1:]) / 2

    conf_matrix = _compute_violations(
        np.cumsum(correlogram_positive[0 : rp_centers.size])[np.newaxis, :],
        firing_rate,
        n_spikes,
        rp_bin_edges[1:][np.newaxis, :],
        contamination_values[:, np.newaxis],
    )
    test_rp_centers_mask = rp_centers > exclude_ref_period_below_ms / 1000.0  # (in seconds)

    # only test for refractory period durations greater than 'exclude_ref_period_below_ms'
    inds_confidence90 = np.vstack(np.where(conf_matrix[:, test_rp_centers_mask] > 0.9))

    if len(inds_confidence90[0]) > 0:
        minI = np.min(inds_confidence90[0][0])
        min_cont_with_90_confidence = contamination_values[minI]
    else:
        min_cont_with_90_confidence = np.nan
    if return_conf_matrix:
        return min_cont_with_90_confidence, conf_matrix
    else:
        return min_cont_with_90_confidence


def _compute_rp_contamination_one_unit(
    n_v,
    n_spikes,
    total_samples,
    t_c,
    t_r,
):
    """
    Compute the refractory period contamination for one unit.

    Parameters
    ----------
    n_v : int
        Number of refractory period violations.
    n_spikes : int
        Number of spikes for the unit.
    total_samples : int
        Total number of samples in the recording.
    t_c : int
        Censored period in samples.
    t_r : int
        Refractory period in samples.

    Returns
    -------
    rp_contamination : float
        The refractory period contamination for the unit.
    """
    if n_spikes <= 1:
        return np.nan

    denom = 1 - n_v * (total_samples - 2 * n_spikes * t_c) / (n_spikes**2 * (t_r - t_c))
    if denom < 0:
        return 1.0

    rp_contamination = 1 - math.sqrt(denom)

    return rp_contamination


def _compute_violations(obs_viol, firing_rate, spike_count, ref_period_dur, contamination_prop):
    # Expected violations follow the Llobet et al. (2022) formulation, in which
    # contaminating spikes produce violations both with base-neuron spikes and
    # among themselves:
    #   Ve = 2 * ref_period_dur / duration * Nc * (Nb + (Nc - 1) / 2)
    # with Nc = C * N, Nb = (1 - C) * N and duration = N / firing_rate. The
    # previous expression used Nc * N (i.e. Nb + Nc), overestimating Ve.
    n_c = spike_count * contamination_prop
    n_b = spike_count * (1 - contamination_prop)
    duration = spike_count / firing_rate
    expected_viol = 2 * ref_period_dur / duration * n_c * (n_b + (n_c - 1) / 2)

    from scipy.stats import poisson

    confidence_score = 1 - poisson.cdf(obs_viol, expected_viol)

    return confidence_score


def _noise_cutoff(amps, high_quantile=0.25, low_quantile=0.1, n_bins=100):
    """
    A metric to determine if a unit's amplitude distribution is cut off as it approaches zero, without assuming a Gaussian distribution.

    Based on the histogram of the (transformed) amplitude:

    1. This method compares counts in the lower-amplitude bins to counts in the higher_amplitude bins.
    It computes the mean and std of an upper quantile of the distribution, and calculates how many standard deviations away
    from that mean the lower-quantile bins lie.

    2. The method also compares the counts in the lower-amplitude bins to the count in the highest bin and return their ratio.

    Parameters
    ----------
    amps : array-like
        Spike amplitudes.
    high_quantile : float, default: 0.25
        Quantile of the amplitude range above which values are treated as "high" (e.g. 0.25 = top 25%), the reference region.
    low_quantile : int, default: 0.1
        Quantile of the amplitude range below which values are treated as "low" (e.g. 0.1 = lower 10%), the test region.
    n_bins: int, default: 100
        The number of bins to use to compute the amplitude histogram.

    Returns
    -------
    cutoff : float
        (mean(lower_bins_count) - mean(high_bins_count)) / std(high_bins_count)
    ratio: float
        mean(lower_bins_count) / highest_bin_count

    """
    n_per_bin, bin_edges = np.histogram(amps, bins=n_bins)

    maximum_bin_height = np.max(n_per_bin)

    low_quantile_value = np.quantile(amps, q=low_quantile)

    # the indices for low-amplitude bins
    low_indices = np.where(bin_edges[1:] <= low_quantile_value)[0]

    high_quantile_value = np.quantile(amps, q=1 - high_quantile)

    # the indices for high-amplitude bins
    high_indices = np.where(bin_edges[:-1] >= high_quantile_value)[0]

    if len(low_indices) == 0:
        warnings.warn(
            "No bin is selected to test cutoff. Please increase low_quantile. Setting noise cutoff and ratio to NaN"
        )
        return np.nan, np.nan

    # compute ratio between low-amplitude bins and the largest bin
    low_counts = n_per_bin[low_indices]
    mean_low_counts = np.mean(low_counts)
    ratio = mean_low_counts / maximum_bin_height

    if len(high_indices) == 0:
        warnings.warn(
            "No bin is selected as the reference region. Please increase high_quantile. Setting noise cutoff to NaN"
        )
        return np.nan, ratio

    if len(high_indices) == 1:
        warnings.warn(
            "Only one bin is selected as the reference region, and thus the standard deviation cannot be computed. "
            "Please increase high_quantile. Setting noise cutoff to NaN"
        )
        return np.nan, ratio

    # compute cutoff from low-amplitude and high-amplitude bins
    high_counts = n_per_bin[high_indices]
    mean_high_counts = np.mean(high_counts)
    std_high_counts = np.std(high_counts)
    if std_high_counts == 0:
        warnings.warn(
            "All the high-amplitude bins have the same size. Please consider changing n_bins. "
            "Setting noise cutoff to NaN"
        )
        return np.nan, ratio

    cutoff = (mean_low_counts - mean_high_counts) / std_high_counts
    return cutoff, ratio


def _auto_correlogram_positive_lags(spike_train, bin_size, num_bins):
    """
    Positive-lag half of the autocorrelogram of a sorted spike train, as in `compute_correlograms`: bin `k` counts
    the ordered pairs of distinct spikes with lag in [k * bin_size, (k + 1) * bin_size). Zero lags count twice.
    """
    counts = np.zeros(num_bins, dtype=np.int64)
    max_lag = bin_size * num_bins
    for j in range(spike_train.size):
        for i in range(j - 1, -1, -1):
            lag = spike_train[j] - spike_train[i]
            if lag >= max_lag:
                break
            counts[lag // bin_size] += 2 if lag == 0 else 1
    return counts


def _accumulate_censored_amplitude_stats(
    sample_index,
    unit_index,
    amplitudes,
    censored_period,
    last_kept_samples,
    last_amplitudes,
    amplitude_stats,
    diff_stats,
):
    """
    Accumulate (count, mean, M2) of the amplitudes of each unit, and of the diffs of successive amplitudes, skipping
    spikes within `censored_period` of the last kept spike of the unit, as `find_duplicated_spikes(method=
    "keep_first_iterative")`. The state arrays are updated in place, so batches can be processed one after the other.
    """
    for i in range(sample_index.size):
        u = unit_index[i]
        if sample_index[i] - last_kept_samples[u] <= censored_period:
            continue
        last_kept_samples[u] = sample_index[i]
        stats_list = [(amplitude_stats, amplitudes[i])]
        if amplitude_stats[u, 0] > 0:
            stats_list.append((diff_stats, amplitudes[i] - last_amplitudes[u]))
        for stats, x in stats_list:
            stats[u, 0] += 1
            delta = x - stats[u, 1]
            stats[u, 1] += delta / stats[u, 0]
            stats[u, 2] += delta * (x - stats[u, 1])
        last_amplitudes[u] = amplitudes[i]


def _get_synchrony_counts(spikes, synchrony_sizes, all_unit_ids):
    """
    Compute synchrony counts, the number of simultaneous spikes with sizes `synchrony_sizes`.

    Parameters
    ----------
    spikes : np.array
        Structured numpy array with fields ("sample_index", "unit_index", "segment_index").
        Must be ordered by segment_index and then by sample_index within each segment, as
        returned by `BaseSorting.to_spike_vector()`; a spike sharing (segment_index,
        sample_index) with a matching-event neighbor it is not adjacent to will not be counted as synchronous.
    all_unit_ids : list or None, default: None
        List of unit ids to compute the synchrony metrics. Expecting all units.
    synchrony_sizes : None or np.array, default: None
        The synchrony sizes to compute. Should be pre-sorted.

    Returns
    -------
    synchrony_counts : np.ndarray
        The synchrony counts for the synchrony sizes.

    References
    ----------
    Based on concepts described in [Grün]_
    This code was adapted from `Elephant - Electrophysiology Analysis Toolkit <https://github.com/NeuralEnsemble/elephant/blob/master/elephant/spike_train_synchrony.py#L245>`_
    """

    synchrony_counts = np.zeros((np.size(synchrony_sizes), len(all_unit_ids)), dtype=np.int64)
    if spikes.size == 0:
        return synchrony_counts

    sample_indices = spikes["sample_index"]
    segment_indices = spikes["segment_index"]
    same_segment_and_sample = (sample_indices[1:] == sample_indices[:-1]) & (
        segment_indices[1:] == segment_indices[:-1]
    )
    synchronous_spike_mask = np.zeros(spikes.size, dtype=np.bool_)
    synchronous_spike_mask[:-1] |= same_segment_and_sample
    synchronous_spike_mask[1:] |= same_segment_and_sample
    if not np.any(synchronous_spike_mask):
        return synchrony_counts

    synchronous_sample_indices = sample_indices[synchronous_spike_mask]
    synchronous_segment_indices = segment_indices[synchronous_spike_mask]
    synchronous_units = spikes["unit_index"][synchronous_spike_mask]
    synchronous_group_starts = np.empty(synchronous_units.size, dtype=np.bool_)
    synchronous_group_starts[0] = True
    synchronous_group_starts[1:] = (synchronous_sample_indices[1:] != synchronous_sample_indices[:-1]) | (
        synchronous_segment_indices[1:] != synchronous_segment_indices[:-1]
    )
    synchronous_group_indices = np.cumsum(synchronous_group_starts) - 1
    synchronous_group_counts = np.bincount(synchronous_group_indices)

    group_unit_keys = synchronous_group_indices * len(all_unit_ids) + synchronous_units
    unique_group_unit_keys = np.unique(group_unit_keys)
    unique_group_indices, unique_unit_indices = np.divmod(unique_group_unit_keys, len(all_unit_ids))
    num_bins = np.searchsorted(synchrony_sizes, synchronous_group_counts[unique_group_indices], side="right")
    for synchrony_index in range(synchrony_sizes.size):
        units = unique_unit_indices[num_bins > synchrony_index]
        synchrony_counts[synchrony_index] = np.bincount(units, minlength=len(all_unit_ids))

    return synchrony_counts


if HAVE_NUMBA:
    import numba

    _get_synchrony_counts = numba.jit(nopython=True, nogil=True, cache=False)(_get_synchrony_counts)
    _auto_correlogram_positive_lags = numba.jit(nopython=True, nogil=True, cache=False)(_auto_correlogram_positive_lags)
    _accumulate_censored_amplitude_stats = numba.jit(nopython=True, nogil=True, cache=False)(
        _accumulate_censored_amplitude_stats
    )

    @numba.jit(nopython=True, nogil=True, cache=False)
    def _compute_nb_violations_numba(spike_train, t_r):
        n_v = 0
        N = len(spike_train)

        for i in range(N):
            for j in range(i + 1, N):
                diff = spike_train[j] - spike_train[i]

                if diff > t_r:
                    break

                # if diff < t_c:
                #     continue

                n_v += 1

        return n_v

    @numba.jit(
        nopython=True,
        nogil=True,
        cache=False,
    )
    def _compute_rp_violations_numba(spike_train, t_c, t_r):

        return _compute_nb_violations_numba(spike_train, t_r)
