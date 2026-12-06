import numpy as np

from spikeinterface.core import SortingAnalyzer, BaseSorting
from .base import BaseWidget, to_attr


class UnitPresenceWidget(BaseWidget):
    """
    Estimates of the probability density function for each unit using Gaussian kernels,

    Parameters
    ----------
    sorting_analyzer_or_sorting : SortingAnalyzer | BaseSorting | None, default: None
        The object containing the sorting information for the raster plot
    segment_index : None or int, default: None
        The segment index. If None, uses first segment.
    time_range : list or None, default: None
        List with start time and end time
    bin_duration_s : float, default: 0.5
        Bin size (in seconds) for the heat map time axis
    smooth_sigma : float, default: 4.5
        Sigma for the Gaussian kernel (in number of bins)
    sorting : SortingExtractor | None, default: None
        A sorting object. Deprecated.
    """

    def __init__(
        self,
        sorting_analyzer_or_sorting: SortingAnalyzer | BaseSorting | None = None,
        segment_index: int | None = None,
        time_range: list | None = None,
        bin_duration_s: float = 0.05,
        smooth_sigma: float = 4.5,
        backend: str | None = None,
        **backend_kwargs,
    ):
        sorting = self.ensure_sorting(sorting_analyzer_or_sorting)

        if segment_index is None:
            nseg = sorting.get_num_segments()
            if nseg != 1:
                raise ValueError("You must provide segment_index=...")
            else:
                segment_index = 0

        data_plot = dict(
            sorting=sorting,
            segment_index=segment_index,
            time_range=time_range,
            bin_duration_s=bin_duration_s,
            smooth_sigma=smooth_sigma,
        )

        BaseWidget.__init__(self, data_plot, backend=backend, **backend_kwargs)

    def plot_matplotlib(self, data_plot, **backend_kwargs):
        from .utils_matplotlib import make_mpl_figure

        dp = to_attr(data_plot)
        self.figure, self.axes, self.ax = make_mpl_figure(**backend_kwargs)

        sorting = dp.sorting
        unit_ids = sorting.unit_ids

        spikes = sorting.to_spike_vector(concatenated=False, use_cache=True)
        spikes = spikes[dp.segment_index]

        fs = sorting.get_sampling_frequency()

        if dp.time_range is not None:
            t0, t1 = dp.time_range
            start_sample = int(t0 * fs)
            end_sample = int(t1 * fs)

            mask = (
                (spikes["sample_index"] >= start_sample)
                & (spikes["sample_index"] <= end_sample)
            )
            spikes = spikes[mask]
            offset = start_sample
            duration_samples = end_sample - start_sample
        else:
            offset = 0

        if spikes.size == 0:
            return

        # Calculate bin width in samples once and reuse it
        bin_size_samples = max(1, int(dp.bin_duration_s * fs))

        if dp.time_range is None:
            last_sample = spikes["sample_index"].max()
            duration_samples = last_sample - offset

        # Calculate number of bins using the same sample-based bin width
        num_time_bins = duration_samples // bin_size_samples + 1

        num_units = len(unit_ids)
        spike_map = np.zeros((num_units, num_time_bins))

        ind0 = spikes["unit_index"]
        ind1 = (
            (spikes["sample_index"] - offset) // bin_size_samples
        )

        spike_map[ind0, ind1] += 1

        if dp.smooth_sigma is not None:
            from scipy.signal import oaconvolve

            n = int(dp.smooth_sigma * 5)
            bins = np.arange(-n, n + 1)
            smooth_kernel = np.exp(
                -(bins**2) / (2 * dp.smooth_sigma**2)
            )
            smooth_kernel /= np.sum(smooth_kernel)
            smooth_kernel = smooth_kernel[np.newaxis, :]

            spike_map = oaconvolve(
                spike_map, smooth_kernel, mode="same", axes=1
            )

        if dp.time_range is not None:
            extent = (t0, t1, len(unit_ids), 0)
        else:
            extent = (
                0,
                num_time_bins * bin_size_samples / fs,
                len(unit_ids),
                0,
            )

        im = self.ax.imshow(
            spike_map,
            cmap="inferno",
            aspect="auto",
            interpolation="nearest",
            extent=extent,
            vmax=1.0,
            vmin=0.0,
        )

        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel("Units")
        self.ax.set_yticks(np.arange(len(unit_ids)) + 0.5)
        self.ax.set_yticklabels(unit_ids)

        self.figure.colorbar(im)