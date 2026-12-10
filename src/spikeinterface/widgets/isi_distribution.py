import numpy as np

from spikeinterface.core import SortingAnalyzer, BaseSorting

from .base import BaseWidget, to_attr


class ISIDistributionWidget(BaseWidget):
    """
    Plots spike train ISI distribution.

    Parameters
    ----------
    sorting_analyzer_or_sorting : SortingAnalyzer | BaseSorting | None, default: None
        The object containing the sorting information for the isi distribution plot
    unit_ids : list | None, default: None
        List of unit ids. If None, uses all unit ids.
    window_ms : float, default: 100.0
        Window size in ms
    bins_ms : int, default: 1.0
        Bin size in ms
    sorting : SortingExtractor | None, default: None
        A sorting object. Deprecated.
    """

    def __init__(
        self,
        sorting_analyzer_or_sorting: SortingAnalyzer | BaseSorting | None = None,
        unit_ids: list | None = None,
        window_ms: float = 100.0,
        bin_ms: float = 1.0,
        backend: str | None = None,
        **backend_kwargs,
    ):
        sorting = self.ensure_sorting(sorting_analyzer_or_sorting)

        if unit_ids is None:
            unit_ids = sorting.get_unit_ids()

        plot_data = dict(
            sorting=sorting,
            unit_ids=unit_ids,
            window_ms=window_ms,
            bin_ms=bin_ms,
        )

        BaseWidget.__init__(self, plot_data, backend=backend, **backend_kwargs)

    def plot_matplotlib(self, data_plot, **backend_kwargs):
        from .utils_matplotlib import make_mpl_figure

        dp = to_attr(data_plot)

        if backend_kwargs.get("axes", None) is None:
            backend_kwargs["num_axes"] = len(dp.unit_ids)

        self.figure, self.axes, self.ax = make_mpl_figure(**backend_kwargs)

        sorting = dp.sorting
        num_segments = sorting.get_num_segments()
        fs = sorting.sampling_frequency

        for i, unit_id in enumerate(dp.unit_ids):
            ax = self.axes.flatten()[i]

            bins = np.arange(0, dp.window_ms, dp.bin_ms)
            bin_counts = np.zeros(len(bins) - 1)
            for segment_index in range(num_segments):
                times_ms = sorting.get_unit_spike_train(unit_id=unit_id, segment_index=segment_index) / fs * 1000.0
                isi = np.diff(times_ms)

                # raw counts, so that segments are weighted by their number of ISIs
                bin_counts_, _ = np.histogram(isi, bins=bins)
                bin_counts += bin_counts_

            # normalize once over all segments (area = 1, as density=True does for a single segment)
            total = bin_counts.sum()
            if total > 0:
                bin_counts = bin_counts / (total * dp.bin_ms)

            ax.bar(x=bins[:-1], height=bin_counts, width=dp.bin_ms, color="gray", align="edge")

            ax.set_ylabel(f"{unit_id}")

    def test_plot_isi_distribution_multiple_segments():
        """With several segments, counts are pooled and normalized once (area = 1)."""
        from spikeinterface.core import NumpySorting

        bin_ms = 1.0
        rng = np.random.default_rng(0)
        seg0 = np.cumsum(rng.integers(150, 600, 5000))  # 4999 ISIs of 5-20 ms
        seg1 = np.cumsum(rng.integers(2100, 2700, 10))  # 9 ISIs of 70-90 ms

        sorting = NumpySorting.from_unit_dict([{0: seg0}, {0: seg1}], sampling_frequency=30000.0)
        w = plot_isi_distribution(sorting, window_ms=100.0, bin_ms=bin_ms)
        heights = np.array([bar.get_height() for bar in w.axes.flatten()[0].patches])
        assert heights.sum() * bin_ms == pytest.approx(1.0)
        assert heights[70:90].sum() / heights.sum() == pytest.approx(9 / 5008)

        # a segment with a single spike has no ISI and must not produce NaN
        sorting = NumpySorting.from_unit_dict([{0: seg0}, {0: seg1[:1]}], sampling_frequency=30000.0)
        w = plot_isi_distribution(sorting, window_ms=100.0, bin_ms=bin_ms)
        heights = np.array([bar.get_height() for bar in w.axes.flatten()[0].patches])
        assert np.all(np.isfinite(heights))
        assert heights.sum() * bin_ms == pytest.approx(1.0)
