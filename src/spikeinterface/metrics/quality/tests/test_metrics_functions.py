from copy import deepcopy
import csv

import pytest
import numpy as np

from spikeinterface.core import (
    NumpySorting,
    synthetize_spike_train_bad_isi,
    add_synchrony_to_sorting,
    generate_recording,
    generate_ground_truth_recording,
    create_sorting_analyzer,
    synthesize_random_firings,
)
from spikeinterface.metrics.utils import create_ground_truth_pc_distributions, create_regular_periods
from spikeinterface.metrics.quality import get_quality_metric_list, compute_quality_metrics, ComputeQualityMetrics
from spikeinterface.metrics.quality.misc_metrics import (
    misc_metrics_list,
    compute_amplitude_cutoffs,
    compute_presence_ratios,
    compute_isi_violations,
    compute_snrs,
    compute_refrac_period_violations,
    compute_sliding_rp_violations,
    compute_drift_metrics,
    compute_amplitude_medians,
    compute_synchrony_metrics,
    compute_firing_ranges,
    compute_amplitude_cv_metrics,
    compute_sd_ratio,
    _noise_cutoff,
    _get_synchrony_counts,
    _compute_violations,
    amplitude_cutoff,
)
from spikeinterface.metrics.quality.pca_metrics import (
    mahalanobis_metrics,
    d_prime_metric,
    nearest_neighbors_metrics,
    silhouette_score,
    simplified_silhouette_score,
)
from spikeinterface.core.base import minimum_spike_dtype, unit_period_dtype


### HELPER FUNCTIONS AND FIXTURES ###
def _sorting_violation():
    max_time = 100.0
    sampling_frequency = 30000
    trains = [
        synthetize_spike_train_bad_isi(max_time, 10, 2),
        synthetize_spike_train_bad_isi(max_time, 5, 4),
        synthetize_spike_train_bad_isi(max_time, 5, 10),
    ]

    labels = [np.ones((len(trains[i]),), dtype="int") * i for i in range(len(trains))]

    spike_times = np.concatenate(trains)
    spike_labels = np.concatenate(labels)

    order = np.argsort(spike_times, stable=True)
    max_num_samples = np.floor(max_time * sampling_frequency) - 1
    indexes = np.arange(0, max_time + 1, 1 / sampling_frequency)
    spike_times = np.searchsorted(indexes, spike_times[order], side="left")
    spike_labels = spike_labels[order]
    mask = spike_times < max_num_samples
    spike_times = spike_times[mask]
    spike_labels = spike_labels[mask]

    unit_ids = ["a", "b", "c"]
    sorting = NumpySorting.from_samples_and_labels(spike_times, spike_labels, sampling_frequency, unit_ids=unit_ids)

    return sorting


def _sorting_analyzer_violations():
    sorting = _sorting_violation()
    duration = (sorting.to_spike_vector()["sample_index"][-1] + 1) / sorting.sampling_frequency

    recording, sorting = generate_ground_truth_recording(
        durations=[duration],
        sampling_frequency=sorting.sampling_frequency,
        num_channels=6,
        sorting=sorting,
        noise_kwargs=dict(noise_levels=5.0, strategy="tile_pregenerated"),
        seed=2205,
    )
    sorting_analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=True)
    # this used only for ISI metrics so no need to compute heavy extensions
    return sorting_analyzer


@pytest.fixture(scope="module")
def sorting_analyzer_violations():
    return _sorting_analyzer_violations()


@pytest.fixture
def periods_simple(sorting_analyzer_simple):
    sorting_analyzer = sorting_analyzer_simple
    periods = create_regular_periods(sorting_analyzer, num_periods=5)
    return periods


@pytest.fixture
def periods_violations(sorting_analyzer_violations):
    sorting_analyzer = sorting_analyzer_violations
    periods = create_regular_periods(sorting_analyzer, num_periods=5)
    return periods


# Common job kwargs
job_kwargs = dict(n_jobs=2, progress_bar=True, chunk_duration="1s")


### LOW-LEVEL TESTS ###
def test_noise_cutoff():
    """
    Generate two artifical gaussian, one truncated and one not. Check the metrics are higher for the truncated one.
    """
    np.random.seed(1)
    amps = np.random.normal(0, 1, 1000)
    amps_trunc = amps[amps > -1]

    cutoff1, ratio1 = _noise_cutoff(amps=amps)
    cutoff2, ratio2 = _noise_cutoff(amps=amps_trunc)

    assert cutoff1 <= cutoff2
    assert ratio1 <= ratio2


def test_amplitude_cutoff():
    """
    Generate two artificial gaussians, one truncated and one not. Check the metrics are higher for the truncated one.
    """
    np.random.seed(1)
    amps = np.random.normal(0, 1, 1000)
    amps_trunc = amps[amps > -1]

    fraction_missing_1 = amplitude_cutoff(amplitudes=amps, num_histogram_bins=20)
    fraction_missing_2 = amplitude_cutoff(amplitudes=amps_trunc, num_histogram_bins=20)

    assert fraction_missing_1 < fraction_missing_2


def test_synchrony_counts_no_sync():

    spike_times, spike_units = synthesize_random_firings(num_units=1, duration=1, firing_rates=1.0)

    one_spike = np.zeros(len(spike_times), minimum_spike_dtype)
    one_spike["sample_index"] = spike_times
    one_spike["unit_index"] = spike_units

    sync_count = _get_synchrony_counts(one_spike, np.array([2, 4, 8]), [0])

    assert np.all(sync_count[0] == np.array([0]))


def test_synchrony_counts_one_sync():
    # a spike train containing two synchronized spikes
    spike_indices, spike_labels = synthesize_random_firings(
        num_units=2,
        duration=1,
        firing_rates=1.0,
    )

    added_spikes_indices = [100, 100]
    added_spikes_labels = [1, 0]

    two_spikes = np.zeros(len(spike_indices) + 2, minimum_spike_dtype)
    two_spikes["sample_index"] = np.concatenate((spike_indices, added_spikes_indices))
    two_spikes["unit_index"] = np.concatenate((spike_labels, added_spikes_labels))

    sync_count = _get_synchrony_counts(two_spikes, np.array([2, 4, 8]), [0, 1])

    assert np.all(sync_count[0] == np.array([1, 1]))


def test_synchrony_counts_one_quad_sync():
    # a spike train containing four synchronized spikes
    spike_indices, spike_labels = synthesize_random_firings(
        num_units=4,
        duration=1,
        firing_rates=1.0,
    )

    added_spikes_indices = [100, 100, 100, 100]
    added_spikes_labels = [0, 1, 2, 3]

    four_spikes = np.zeros(len(spike_indices) + 4, minimum_spike_dtype)
    four_spikes["sample_index"] = np.concatenate((spike_indices, added_spikes_indices))
    four_spikes["unit_index"] = np.concatenate((spike_labels, added_spikes_labels))

    sync_count = _get_synchrony_counts(four_spikes, np.array([2, 4, 8]), [0, 1, 2, 3])

    assert np.all(sync_count[0] == np.array([1, 1, 1, 1]))
    assert np.all(sync_count[1] == np.array([1, 1, 1, 1]))


def test_synchrony_counts_not_all_units():
    # a spike train containing two synchronized spikes
    spike_indices, spike_labels = synthesize_random_firings(num_units=3, duration=1, firing_rates=1.0)

    added_spikes_indices = [50, 100, 100]
    added_spikes_labels = [0, 1, 2]

    three_spikes = np.zeros(len(spike_indices) + 3, minimum_spike_dtype)
    three_spikes["sample_index"] = np.concatenate((spike_indices, added_spikes_indices))
    three_spikes["unit_index"] = np.concatenate((spike_labels, added_spikes_labels))

    sync_count = _get_synchrony_counts(three_spikes, np.array([2, 4, 8]), [0, 1, 2])

    assert np.all(sync_count[0] == np.array([0, 1, 1]))


def test_synchrony_metrics_do_not_cross_segments():
    sampling_frequency = 1_000.0
    samples_list = [[100, 200], [100, 100]]
    labels_list = [[0, 1], [2, 3]]
    sorting = NumpySorting.from_samples_and_labels(samples_list, labels_list, sampling_frequency, unit_ids=[0, 1, 2, 3])
    recording = generate_recording(
        durations=[1.0, 1.0],
        sampling_frequency=sampling_frequency,
        num_channels=4,
        seed=1205,
    )
    sorting_analyzer = create_sorting_analyzer(sorting, recording, format="memory", sparse=False)

    synchrony_metrics = compute_synchrony_metrics(sorting_analyzer)

    expected_sync_spike_2 = {0: 0.0, 1: 0.0, 2: 1.0, 3: 1.0}
    assert synchrony_metrics.sync_spike_2 == pytest.approx(expected_sync_spike_2)
    assert np.all(np.array(list(synchrony_metrics.sync_spike_4.values())) == 0)
    assert np.all(np.array(list(synchrony_metrics.sync_spike_8.values())) == 0)


def test_mahalanobis_metrics():
    all_pcs1, all_labels1 = create_ground_truth_pc_distributions([1, -1], [1000, 1000])
    all_pcs2, all_labels2 = create_ground_truth_pc_distributions(
        [1, -2], [1000, 1000]
    )  # increase distance between clusters

    isolation_distance1, l_ratio1 = mahalanobis_metrics(all_pcs1, all_labels1, 0)
    isolation_distance2, l_ratio2 = mahalanobis_metrics(all_pcs2, all_labels2, 0)

    assert isolation_distance1 < isolation_distance2
    assert l_ratio1 > l_ratio2

    # isolation distance is undefined for a unit with more spikes than the other units together
    all_pcs3, all_labels3 = create_ground_truth_pc_distributions([1, -2], [1000, 500])
    isolation_distance3, l_ratio3 = mahalanobis_metrics(all_pcs3, all_labels3, 0)
    assert np.isnan(isolation_distance3) and np.isfinite(l_ratio3)
    assert np.isfinite(mahalanobis_metrics(all_pcs3, all_labels3, 1)[0])


def test_mahalanobis_metrics_with_subsampling():
    # When n_spikes_all_units equals the drawn counts, results must match unweighted metrics
    all_pcs1, all_labels1 = create_ground_truth_pc_distributions([1, -1], [1000, 1000])
    iso_plain, lr_plain = mahalanobis_metrics(all_pcs1, all_labels1, 0)
    iso_counts, lr_counts = mahalanobis_metrics(all_pcs1, all_labels1, 0, n_spikes_all_units={0: 1000, 1: 1000})
    assert np.isclose(iso_counts, iso_plain, rtol=1e-12, atol=1e-12)
    assert np.isclose(lr_counts, lr_plain, rtol=1e-12, atol=1e-12)

    # Strongly imbalanced clusters subsampled to equal size (e.g. 500 each out of 2000 vs 50000)
    rng = np.random.default_rng(1205)
    n_features = 20
    full_counts = {0: 2000, 1: 50000}
    pcs_0 = rng.normal(loc=0.0, scale=1.0, size=(full_counts[0], n_features))
    center_1 = np.zeros(n_features)
    center_1[0] = 2.5
    pcs_1 = rng.normal(loc=center_1, scale=1.0, size=(full_counts[1], n_features))
    full_pcs = np.vstack([pcs_0, pcs_1])
    full_labels = np.concatenate([np.zeros(full_counts[0], dtype=int), np.ones(full_counts[1], dtype=int)])

    gt_iso, gt_lr = mahalanobis_metrics(full_pcs, full_labels, 0)

    sub_0 = rng.choice(full_counts[0], size=500, replace=False)
    sub_1 = rng.choice(full_counts[1], size=500, replace=False) + full_counts[0]
    sub_idx = np.concatenate([sub_0, sub_1])
    sub_pcs = full_pcs[sub_idx]
    sub_labels = full_labels[sub_idx]

    uncorrected_iso, uncorrected_lr = mahalanobis_metrics(sub_pcs, sub_labels, 0)
    corrected_iso, corrected_lr = mahalanobis_metrics(sub_pcs, sub_labels, 0, n_spikes_all_units=full_counts)

    # Uncorrected estimates diverge sharply; weighted + Wishart-scaled estimates track full-spike values closely
    assert uncorrected_lr < gt_lr * 0.2
    assert uncorrected_iso > gt_iso * 1.25
    assert np.isclose(corrected_iso, gt_iso, rtol=0.15)
    assert np.isclose(corrected_lr, gt_lr, rtol=0.35)

    # Isolation distance must use total counts (NaN when unit 0 outnumbers neighbors despite equal subsamples)
    imbalanced_counts = {0: 1000, 1: 600}
    iso_0_uncorrected, _ = mahalanobis_metrics(sub_pcs, sub_labels, 0)
    iso_0_corrected, lr_0_corrected = mahalanobis_metrics(sub_pcs, sub_labels, 0, n_spikes_all_units=imbalanced_counts)
    iso_1_corrected, _ = mahalanobis_metrics(sub_pcs, sub_labels, 1, n_spikes_all_units=imbalanced_counts)
    assert np.isfinite(iso_0_uncorrected)
    assert np.isnan(iso_0_corrected) and np.isfinite(lr_0_corrected)
    assert np.isfinite(iso_1_corrected)

    # Guard against non-positive Wishart scaling when num_drawn <= n_features + 2
    n_feat_small = 10
    for drawn_self in (n_feat_small + 1, n_feat_small + 2):
        small_pcs = np.vstack(
            [
                rng.normal(0.0, 1.0, size=(drawn_self, n_feat_small)),
                rng.normal(2.0, 1.0, size=(40, n_feat_small)),
            ]
        )
        small_labels = np.concatenate([np.zeros(drawn_self, dtype=int), np.ones(40, dtype=int)])
        iso_edge, lr_edge = mahalanobis_metrics(small_pcs, small_labels, 0, n_spikes_all_units={0: 100, 1: 100})
        assert np.isfinite(iso_edge) and iso_edge > 0
        assert np.isfinite(lr_edge) and lr_edge >= 0

    # Invalid n_spikes_all_units raises ValueError
    with pytest.raises(ValueError, match="missing from n_spikes_all_units"):
        mahalanobis_metrics(sub_pcs, sub_labels, 0, n_spikes_all_units={0: 1000})
    with pytest.raises(ValueError, match="cannot be less than drawn spikes"):
        mahalanobis_metrics(sub_pcs, sub_labels, 0, n_spikes_all_units={0: 100, 1: 500})


def test_d_prime_metrics():
    all_pcs1, all_labels1 = create_ground_truth_pc_distributions([1, -1], [1000, 1000])
    all_pcs2, all_labels2 = create_ground_truth_pc_distributions(
        [1, -2], [1000, 1000]
    )  # increase distance between clusters

    d_prime1 = d_prime_metric(all_pcs1, all_labels1, 0)
    d_prime2 = d_prime_metric(all_pcs2, all_labels2, 0)

    assert d_prime1 < d_prime2


def test_nearest_neighbors_metrics():
    all_pcs1, all_labels1 = create_ground_truth_pc_distributions([1, -1], [1000, 1000])
    all_pcs2, all_labels2 = create_ground_truth_pc_distributions(
        [1, -2], [1000, 1000]
    )  # increase distance between clusters

    hit_rate1, miss_rate1 = nearest_neighbors_metrics(all_pcs1, all_labels1, 0, 1000, 3)
    hit_rate2, miss_rate2 = nearest_neighbors_metrics(all_pcs2, all_labels2, 0, 1000, 3)

    assert hit_rate1 < hit_rate2
    assert miss_rate1 > miss_rate2


def test_silhouette_score_metrics():
    all_pcs1, all_labels1 = create_ground_truth_pc_distributions([1, -1], [1000, 1000])
    all_pcs2, all_labels2 = create_ground_truth_pc_distributions(
        [1, -2], [1000, 1000]
    )  # increase distance between clusters

    sil_score1 = silhouette_score(all_pcs1, all_labels1, 0)
    sil_score2 = silhouette_score(all_pcs2, all_labels2, 0)

    assert sil_score1 < sil_score2


def test_simplified_silhouette_score_metrics():
    all_pcs1, all_labels1 = create_ground_truth_pc_distributions([1, -1], [1000, 1000])
    all_pcs2, all_labels2 = create_ground_truth_pc_distributions(
        [1, -2], [1000, 1000]
    )  # increase distance between clusters

    sim_sil_score1 = simplified_silhouette_score(all_pcs1, all_labels1, 0)
    sim_sil_score2 = simplified_silhouette_score(all_pcs2, all_labels2, 0)

    assert sim_sil_score1 < sim_sil_score2


### TEST METRICS FUNCTIONS ###
def test_calculate_firing_range(sorting_analyzer_simple):
    sorting_analyzer = sorting_analyzer_simple
    firing_ranges = compute_firing_ranges(sorting_analyzer, bin_size_s=1)
    periods = create_regular_periods(sorting_analyzer, num_periods=5, bin_size_s=1)
    firing_ranges_periods = compute_firing_ranges(sorting_analyzer, periods=periods, bin_size_s=1)
    assert firing_ranges == firing_ranges_periods

    empty_periods = np.empty(0, dtype=unit_period_dtype)
    firing_ranges_empty = compute_firing_ranges(sorting_analyzer, periods=empty_periods)
    assert np.all(np.isnan(np.array(list(firing_ranges_empty.values()))))

    with pytest.warns(UserWarning):
        firing_ranges_nan = compute_firing_ranges(
            sorting_analyzer, bin_size_s=sorting_analyzer.get_total_duration() + 1
        )
        assert np.all([np.isnan(f) for f in firing_ranges_nan.values()])


def test_calculate_amplitude_cutoff(sorting_analyzer_simple):
    sorting_analyzer = sorting_analyzer_simple
    # spike_amps = sorting_analyzer.get_extension("spike_amplitudes").get_data()
    amp_cuts = compute_amplitude_cutoffs(sorting_analyzer, num_histogram_bins=10)
    periods = create_regular_periods(sorting_analyzer, num_periods=5)
    amp_cuts_periods = compute_amplitude_cutoffs(sorting_analyzer, periods=periods, num_histogram_bins=10)
    assert amp_cuts == amp_cuts_periods

    empty_periods = np.empty(0, dtype=unit_period_dtype)
    amp_cuts_empty = compute_amplitude_cutoffs(sorting_analyzer, periods=empty_periods)
    assert np.all(np.isnan(np.array(list(amp_cuts_empty.values()))))
    # print(amp_cuts)

    # testing method accuracy with magic number is not a good pratcice, I remove this.
    # amp_cuts_gt = {0: 0.33067210050787543, 1: 0.43482247296942045, 2: 0.43482247296942045}
    # assert np.allclose(list(amp_cuts_gt.values()), list(amp_cuts.values()), rtol=0.05)


def test_calculate_amplitude_median(sorting_analyzer_simple):
    sorting_analyzer = sorting_analyzer_simple
    # spike_amps = sorting_analyzer.get_extension("spike_amplitudes").get_data()
    amp_medians = compute_amplitude_medians(sorting_analyzer)
    periods = create_regular_periods(sorting_analyzer, num_periods=5)
    amp_medians_periods = compute_amplitude_medians(sorting_analyzer, periods=periods)
    assert amp_medians == amp_medians_periods

    empty_periods = np.empty(0, dtype=unit_period_dtype)
    amp_medians_empty = compute_amplitude_medians(sorting_analyzer, periods=empty_periods)
    assert np.all(np.isnan(np.array(list(amp_medians_empty.values()))))

    # testing method accuracy with magic number is not a good pratcice, I remove this.
    # amp_medians_gt = {0: 130.77323354628675, 1: 130.7461997791725, 2: 130.7461997791725}
    # assert np.allclose(list(amp_medians_gt.values()), list(amp_medians.values()), rtol=0.05)


def test_calculate_amplitude_cv_metrics(sorting_analyzer_simple, periods_simple):
    sorting_analyzer = sorting_analyzer_simple
    amp_cv_median, amp_cv_range = compute_amplitude_cv_metrics(sorting_analyzer, average_num_spikes_per_bin=20)
    periods = periods_simple
    amp_cv_median_periods, amp_cv_range_periods = compute_amplitude_cv_metrics(
        sorting_analyzer,
        periods=periods,
        average_num_spikes_per_bin=20,
    )
    assert amp_cv_median == amp_cv_median_periods
    assert amp_cv_range == amp_cv_range_periods

    empty_periods = np.empty(0, dtype=unit_period_dtype)
    amp_cv_median_empty, amp_cv_range_empty = compute_amplitude_cv_metrics(
        sorting_analyzer,
        periods=empty_periods,
        average_num_spikes_per_bin=20,
    )
    assert np.all(np.isnan(np.array(list(amp_cv_median_empty.values()))))
    assert np.all(np.isnan(np.array(list(amp_cv_range_empty.values()))))

    # amps_scalings = compute_amplitude_scalings(sorting_analyzer)
    sorting_analyzer.compute("amplitude_scalings", **job_kwargs)
    amp_cv_median_scalings, amp_cv_range_scalings = compute_amplitude_cv_metrics(
        sorting_analyzer,
        average_num_spikes_per_bin=20,
        amplitude_extension="amplitude_scalings",
        min_num_bins=5,
    )
    amp_cv_median_scalings_periods, amp_cv_range_scalings_periods = compute_amplitude_cv_metrics(
        sorting_analyzer,
        periods=periods,
        average_num_spikes_per_bin=20,
        amplitude_extension="amplitude_scalings",
        min_num_bins=5,
    )
    assert amp_cv_median_scalings == amp_cv_median_scalings_periods
    assert amp_cv_range_scalings == amp_cv_range_scalings_periods


def test_calculate_snrs(sorting_analyzer_simple, periods_simple):
    sorting_analyzer = sorting_analyzer_simple
    snrs = compute_snrs(sorting_analyzer)
    assert isinstance(snrs, dict)
    # SNR doesn't support periods

    # testing method accuracy with magic number is not a good pratcice, I remove this.
    # snrs_gt = {0: 12.92, 1: 12.99, 2: 12.99}
    # assert np.allclose(list(snrs_gt.values()), list(snrs.values()), rtol=0.05)


def test_calculate_presence_ratio(sorting_analyzer_simple, periods_simple):
    sorting_analyzer = sorting_analyzer_simple
    ratios = compute_presence_ratios(sorting_analyzer, bin_duration_s=10)
    periods = periods_simple
    ratios_periods = compute_presence_ratios(sorting_analyzer, periods=periods, bin_duration_s=10)
    assert ratios == ratios_periods

    empty_periods = np.empty(0, dtype=unit_period_dtype)
    ratios_periods_empty = compute_presence_ratios(sorting_analyzer, periods=empty_periods)
    assert np.all(np.isnan(np.array(list(ratios_periods_empty.values()))))
    # testing method accuracy with magic number is not a good pratcice, I remove this.
    # ratios_gt = {0: 1.0, 1: 1.0, 2: 1.0}
    # np.testing.assert_array_equal(list(ratios_gt.values()), list(ratios.values()))


def test_calculate_isi_violations(sorting_analyzer_violations, periods_violations):
    sorting_analyzer = sorting_analyzer_violations
    isi_viol, counts = compute_isi_violations(sorting_analyzer, isi_threshold_ms=1, min_isi_ms=0.0)
    periods = periods_violations
    isi_viol_periods, counts_periods = compute_isi_violations(
        sorting_analyzer, isi_threshold_ms=1, min_isi_ms=0.0, periods=periods
    )
    assert isi_viol == isi_viol_periods
    assert counts == counts_periods

    empty_periods = np.empty(0, dtype=unit_period_dtype)
    isi_viol_empty, isi_counts_empty = compute_isi_violations(sorting_analyzer, periods=empty_periods)
    assert np.all(np.isnan(np.array(list(isi_viol_empty.values()))))
    assert np.array_equal(np.array(list(isi_counts_empty.values())), -1 * np.ones(len(sorting_analyzer.unit_ids)))

    # testing method accuracy with magic number is not a good pratcice, I remove this.
    # isi_viol_gt = {0: 0.0998002996004994, 1: 0.7904857139469347, 2: 1.929898371551754}
    # counts_gt = {0: 2, 1: 4, 2: 10}
    # assert np.allclose(list(isi_viol_gt.values()), list(isi_viol.values()), rtol=0.05)
    # np.testing.assert_array_equal(list(counts_gt.values()), list(counts.values()))


def test_calculate_sliding_rp_violations(sorting_analyzer_violations, periods_violations):
    sorting_analyzer = sorting_analyzer_violations
    contaminations = compute_sliding_rp_violations(sorting_analyzer, bin_size_ms=0.25, window_size_s=1)
    periods = periods_violations
    contaminations_periods = compute_sliding_rp_violations(
        sorting_analyzer, periods=periods, bin_size_ms=0.25, window_size_s=1
    )
    assert contaminations == contaminations_periods

    empty_periods = np.empty(0, dtype=unit_period_dtype)
    contaminations_periods_empty = compute_sliding_rp_violations(
        sorting_analyzer, periods=empty_periods, bin_size_ms=0.25, window_size_s=1
    )
    assert np.all(np.isnan(np.array(list(contaminations_periods_empty.values()))))

    # testing method accuracy with magic number is not a good pratcice, I remove this.
    # contaminations_gt = {0: 0.03, 1: 0.185, 2: 0.325}
    # assert np.allclose(list(contaminations_gt.values()), list(contaminations.values()), rtol=0.05)


def test_compute_violations_llobet():
    # Expected violations must follow the Llobet et al. (2022) formulation, where
    # contaminating spikes produce violations both with base spikes and among
    # themselves: Ve = 2 * ref_dur / D * Nc * (Nb + (Nc - 1) / 2), with
    # Nc = C * N, Nb = (1 - C) * N and duration D = N / firing_rate.
    # See https://github.com/SteinmetzLab/slidingRefractory (metrics.computeViol).
    from scipy.stats import poisson

    spike_count = 1000
    firing_rate = 10.0  # Hz  -> duration D = 100 s
    ref_period_dur = 0.002  # s
    contamination_prop = 0.1
    obs_viol = 5

    duration = spike_count / firing_rate
    n_c = spike_count * contamination_prop
    n_b = spike_count * (1 - contamination_prop)
    expected_viol = 2 * ref_period_dur / duration * n_c * (n_b + (n_c - 1) / 2)
    expected_confidence = 1 - poisson.cdf(obs_viol, expected_viol)

    confidence = _compute_violations(obs_viol, firing_rate, spike_count, ref_period_dur, contamination_prop)
    assert np.isclose(confidence, expected_confidence)


def test_calculate_rp_violations(sorting_analyzer_violations, periods_violations):
    sorting_analyzer = sorting_analyzer_violations
    rp_contamination, counts = compute_refrac_period_violations(
        sorting_analyzer, refractory_period_ms=1, censored_period_ms=0.0
    )
    periods = periods_violations
    rp_contamination_periods, counts_periods = compute_refrac_period_violations(
        sorting_analyzer, refractory_period_ms=1, censored_period_ms=0.0, periods=periods
    )
    assert rp_contamination == rp_contamination_periods
    assert counts == counts_periods

    empty_periods = np.empty(0, dtype=unit_period_dtype)
    rp_contamination_empty, counts_empty = compute_refrac_period_violations(
        sorting_analyzer, refractory_period_ms=1, censored_period_ms=0.0, periods=empty_periods
    )
    assert np.all(np.isnan(np.array(list(rp_contamination_empty.values()))))
    assert np.array_equal(np.array(list(counts_empty.values())), -1 * np.ones(len(sorting_analyzer.unit_ids)))

    # testing method accuracy with magic number is not a good pratcice, I remove this.
    # counts_gt = {0: 2, 1: 4, 2: 10}
    # rp_contamination_gt = {0: 0.10534956502609294, 1: 1.0, 2: 1.0}
    # assert np.allclose(list(rp_contamination_gt.values()), list(rp_contamination.values()), rtol=0.05)
    # np.testing.assert_array_equal(list(counts_gt.values()), list(counts.values()))

    sorting = NumpySorting.from_unit_dict(
        {0: np.array([28, 150], dtype=np.int16), 1: np.array([], dtype=np.int16)}, 30000
    )
    # we.sorting = sorting
    sorting_analyzer2 = create_sorting_analyzer(sorting, sorting_analyzer.recording, format="memory", sparse=False)

    rp_contamination, counts = compute_refrac_period_violations(
        sorting_analyzer2, refractory_period_ms=1, censored_period_ms=0.0
    )
    assert np.isnan(rp_contamination[1])


def test_synchrony_metrics(sorting_analyzer_simple, periods_simple):
    sorting_analyzer = sorting_analyzer_simple
    sorting = sorting_analyzer.sorting
    synchrony_metrics = compute_synchrony_metrics(sorting_analyzer)
    periods = periods_simple
    synchrony_metrics_periods = compute_synchrony_metrics(sorting_analyzer, periods=periods)
    assert synchrony_metrics == synchrony_metrics_periods

    empty_periods = np.empty(0, dtype=unit_period_dtype)
    synchrony_metrics_empty = compute_synchrony_metrics(sorting_analyzer, periods=empty_periods)
    assert np.array_equal(
        np.array(list(synchrony_metrics_empty.sync_spike_2.values())), -1 * np.ones(len(sorting_analyzer.unit_ids))
    )
    assert np.array_equal(
        np.array(list(synchrony_metrics_empty.sync_spike_4.values())), -1 * np.ones(len(sorting_analyzer.unit_ids))
    )
    assert np.array_equal(
        np.array(list(synchrony_metrics_empty.sync_spike_8.values())), -1 * np.ones(len(sorting_analyzer.unit_ids))
    )

    synchrony_sizes = np.array([2, 4, 8])
    # check returns
    for size in synchrony_sizes:
        assert f"sync_spike_{size}" in synchrony_metrics._fields

    # here we test that increasing added synchrony is captured by syncrhony metrics
    added_synchrony_levels = (0.2, 0.5, 0.8)
    previous_sorting_analyzer = sorting_analyzer
    for sync_level in added_synchrony_levels:
        sorting_sync = add_synchrony_to_sorting(sorting, sync_event_ratio=sync_level)
        sorting_analyzer_sync = create_sorting_analyzer(sorting_sync, sorting_analyzer.recording, format="memory")

        previous_synchrony_metrics = compute_synchrony_metrics(previous_sorting_analyzer)
        current_synchrony_metrics = compute_synchrony_metrics(sorting_analyzer_sync)
        print(current_synchrony_metrics)
        # check that all values increased
        for i, col in enumerate(previous_synchrony_metrics._fields):
            assert np.all(
                v_prev < v_curr
                for (v_prev, v_curr) in zip(
                    previous_synchrony_metrics[i].values(), current_synchrony_metrics[i].values()
                )
            )

        # set new previous waveform extractor
        previous_sorting_analyzer = sorting_analyzer_sync


def test_synchrony_metrics_unit_id_subset(sorting_analyzer_simple):

    unit_ids_subset = ["3", "7"]

    synchrony_metrics = compute_synchrony_metrics(sorting_analyzer_simple, unit_ids=unit_ids_subset)

    assert list(synchrony_metrics.sync_spike_2.keys()) == ["3", "7"]
    assert list(synchrony_metrics.sync_spike_4.keys()) == ["3", "7"]
    assert list(synchrony_metrics.sync_spike_8.keys()) == ["3", "7"]


def test_synchrony_metrics_no_unit_ids(sorting_analyzer_simple):

    synchrony_metrics = compute_synchrony_metrics(sorting_analyzer_simple)
    assert np.all(list(synchrony_metrics.sync_spike_2.keys()) == sorting_analyzer_simple.unit_ids)


@pytest.mark.sortingcomponents
def test_calculate_drift_metrics(sorting_analyzer_simple):
    sorting_analyzer = sorting_analyzer_simple
    sorting_analyzer.compute("spike_locations", **job_kwargs)

    drifts_ptps, drifts_stds, drift_mads = compute_drift_metrics(
        sorting_analyzer, interval_s=10, min_spikes_per_interval=10
    )
    periods = create_regular_periods(sorting_analyzer, num_periods=5, bin_size_s=10)
    drifts_ptps_periods, drifts_stds_periods, drift_mads_periods = compute_drift_metrics(
        sorting_analyzer, periods=periods, min_spikes_per_interval=10, interval_s=10
    )
    assert drifts_ptps == drifts_ptps_periods
    assert drifts_stds == drifts_stds_periods
    assert drift_mads == drift_mads_periods

    # calculate num spikes with empty periods
    empty_periods = np.empty(0, dtype=unit_period_dtype)
    drifts_ptps_empty, drifts_stds_empty, drift_mads_empty = compute_drift_metrics(
        sorting_analyzer_simple, periods=empty_periods
    )
    assert np.all(np.isnan(np.array(list(drifts_ptps_empty.values()))))
    assert np.all(np.isnan(np.array(list(drifts_stds_empty.values()))))
    assert np.all(np.isnan(np.array(list(drift_mads_empty.values()))))

    # print(drifts_ptps, drifts_stds, drift_mads)

    # testing method accuracy with magic number is not a good pratcice, I remove this.
    # drift_ptps_gt = {0: 0.7155675636836349, 1: 0.8163672125409391, 2: 1.0224792180505773}
    # drift_stds_gt = {0: 0.17536888672049475, 1: 0.24508522219800638, 2: 0.29252984101193136}
    # drift_mads_gt = {0: 0.06894539993542423, 1: 0.1072587408373451, 2: 0.13237607989318861}
    # assert np.allclose(list(drift_ptps_gt.values()), list(drifts_ptps.values()), rtol=0.05)
    # assert np.allclose(list(drift_stds_gt.values()), list(drifts_stds.values()), rtol=0.05)
    # assert np.allclose(list(drift_mads_gt.values()), list(drift_mads.values()), rtol=0.05)


def test_calculate_sd_ratio(sorting_analyzer_simple, periods_simple):
    sd_ratio = compute_sd_ratio(
        sorting_analyzer_simple,
    )
    periods = periods_simple
    sd_ratio_periods = compute_sd_ratio(sorting_analyzer_simple, periods=periods)
    assert sd_ratio == sd_ratio_periods

    # a seed fixes the noise draw, even with another draw cached on the recording
    sd_ratio_seed0 = compute_sd_ratio(sorting_analyzer_simple, seed=0)
    assert sd_ratio_seed0 != compute_sd_ratio(sorting_analyzer_simple, seed=1)
    assert sd_ratio_seed0 == compute_sd_ratio(sorting_analyzer_simple, seed=0)

    assert np.all(list(sd_ratio.keys()) == sorting_analyzer_simple.unit_ids)

    # calculate num spikes with empty periods
    empty_periods = np.empty(0, dtype=unit_period_dtype)
    sd_ratios_empty_periods = compute_sd_ratio(sorting_analyzer_simple, periods=empty_periods)
    assert np.all(np.isnan(np.array(list(sd_ratios_empty_periods.values()))))
    # @aurelien can you check this, this is not working anymore
    # assert np.allclose(list(sd_ratio.values()), 1, atol=0.25, rtol=0)


### MACHINERY TESTS ###
def test_compute_new_quality_metrics(small_sorting_analyzer):
    """
    Computes quality metrics then computes a subset of quality metrics, and checks
    that the old quality metrics are not deleted.
    """

    qm_params = {
        "presence_ratio": {"bin_duration_s": 0.1},
        "amplitude_cutoff": {"num_histogram_bins": 3},
        "firing_range": {"bin_size_s": 1},
    }

    small_sorting_analyzer.compute({"quality_metrics": {"metric_names": ["snr"]}})
    qm_extension = small_sorting_analyzer.get_extension("quality_metrics")
    calculated_metrics = list(qm_extension.get_data().keys())

    assert calculated_metrics == ["snr"]

    small_sorting_analyzer.compute(
        {"quality_metrics": {"metric_names": list(qm_params.keys()), "metric_params": qm_params}}
    )
    small_sorting_analyzer.compute({"quality_metrics": {"metric_names": ["snr"]}})

    quality_metric_extension = small_sorting_analyzer.get_extension("quality_metrics")

    # Check old metrics are not deleted and the new one is added to the data and metadata
    assert set(list(quality_metric_extension.get_data().keys())) == set(
        [
            "amplitude_cutoff",
            "firing_range",
            "presence_ratio",
            "snr",
        ]
    )
    assert set(list(quality_metric_extension.params.get("metric_names"))) == set(
        [
            "amplitude_cutoff",
            "firing_range",
            "presence_ratio",
            "snr",
        ]
    )

    # check that, when parameters are changed, the data and metadata are updated
    old_presence_ratio_data = deepcopy(quality_metric_extension.get_data()["presence_ratio"].values)
    small_sorting_analyzer.compute(
        {
            "quality_metrics": {
                "metric_names": ["presence_ratio"],
                "metric_params": {"presence_ratio": {"bin_duration_s": "10"}},
            }
        }
    )
    new_quality_metric_extension = small_sorting_analyzer.get_extension("quality_metrics")
    new_presence_ratio_data = new_quality_metric_extension.get_data()["presence_ratio"].values

    assert np.all(old_presence_ratio_data != new_presence_ratio_data)
    assert new_quality_metric_extension.params["metric_params"]["presence_ratio"]["bin_duration_s"] == "10"


def test_metric_names_in_same_order(small_sorting_analyzer):
    """
    Computes sepecified quality metrics and checks order is propagated.
    """
    specified_metric_names = ["firing_range", "snr", "amplitude_cutoff"]
    small_sorting_analyzer.compute("quality_metrics", metric_names=specified_metric_names)
    qm_keys = small_sorting_analyzer.get_extension("quality_metrics").get_data().keys()
    for i in range(3):
        assert specified_metric_names[i] == qm_keys[i]


def test_save_quality_metrics(small_sorting_analyzer, create_cache_folder):
    """
    Computes quality metrics in binary folder format. Then computes subsets of quality
    metrics and checks if they are saved correctly.
    """

    # can't use _misc_metric_name_to_func as some functions compute several qms
    # e.g. isi_violation and synchrony
    quality_metric_columns = ComputeQualityMetrics.get_metric_columns()
    all_metrics = ComputeQualityMetrics.get_available_metric_names()
    small_sorting_analyzer.compute("quality_metrics", metric_names=all_metrics)

    cache_folder = create_cache_folder
    output_folder = cache_folder / "sorting_analyzer"

    folder_analyzer = small_sorting_analyzer.save_as(format="binary_folder", folder=output_folder)
    quality_metrics_filename = output_folder / "extensions" / "quality_metrics" / "metrics.csv"

    with open(quality_metrics_filename) as metrics_file:
        saved_metrics = csv.reader(metrics_file)
        metric_names = next(saved_metrics)

    for metric_name in quality_metric_columns:
        assert metric_name in metric_names

    folder_analyzer.compute("quality_metrics", metric_names=["snr"], delete_existing_metrics=False)

    with open(quality_metrics_filename) as metrics_file:
        saved_metrics = csv.reader(metrics_file)
        metric_names = next(saved_metrics)

    for metric_name in quality_metric_columns:
        assert metric_name in metric_names

    folder_analyzer.compute("quality_metrics", metric_names=["snr"], delete_existing_metrics=True)

    with open(quality_metrics_filename) as metrics_file:
        saved_metrics = csv.reader(metrics_file)
        metric_names = next(saved_metrics)

    for metric_name in quality_metric_columns:
        if metric_name == "snr":
            assert metric_name in metric_names
        else:
            assert metric_name not in metric_names


def test_unit_structure_in_output(small_sorting_analyzer):

    qm_params = {
        "presence_ratio": {"bin_duration_s": 0.1},
        "amplitude_cutoff": {"num_histogram_bins": 3},
        "amplitude_cv": {"average_num_spikes_per_bin": 7, "min_num_bins": 3},
        "firing_range": {"bin_size_s": 1},
        "isi_violation": {"isi_threshold_ms": 10},
        "drift": {"interval_s": 1, "min_spikes_per_interval": 5, "min_fraction_valid_intervals": 0.2},
        "sliding_rp_violation": {"max_ref_period_ms": 50, "bin_size_ms": 0.15},
        "rp_violation": {"refractory_period_ms": 10.0, "censored_period_ms": 0.0},
    }

    for metric in misc_metrics_list:
        metric_name = metric.metric_name
        metric_fun = metric.metric_function
        try:
            qm_param = qm_params[metric_name]
        except Exception:
            qm_param = {}

        result_all = metric_fun(sorting_analyzer=small_sorting_analyzer, **qm_param)
        result_sub = metric_fun(sorting_analyzer=small_sorting_analyzer, unit_ids=["#4", "#9"], **qm_param)

        error = "Problem with metric: " + metric_name

        if isinstance(result_all, dict):
            assert list(result_all.keys()) == ["#3", "#9", "#4"], error
            assert list(result_sub.keys()) == ["#4", "#9"], error
            assert result_sub["#9"] == result_all["#9"], error
            assert result_sub["#4"] == result_all["#4"], error

        else:
            for result_ind, result in enumerate(result_sub):
                assert list(result_all[result_ind].keys()) == ["#3", "#9", "#4"], error
                assert result_sub[result_ind].keys() == set(["#4", "#9"]), error

                assert result_sub[result_ind]["#9"] == result_all[result_ind]["#9"], error
                assert result_sub[result_ind]["#4"] == result_all[result_ind]["#4"], error


def test_unit_id_order_independence(small_sorting_analyzer):
    """
    Takes two almost-identical sorting_analyzers, whose unit_ids are in different orders and have different labels,
    and checks that their calculated quality metrics are independent of the ordering and labelling.
    """

    recording = small_sorting_analyzer.recording
    sorting = small_sorting_analyzer.sorting.select_units(["#4", "#9", "#3"], [1, 7, 2])

    small_sorting_analyzer_2 = create_sorting_analyzer(recording=recording, sorting=sorting, format="memory")

    extensions_to_compute = {
        "random_spikes": {"seed": 1205},
        "noise_levels": {"random_slices_kwargs": {"seed": 1205}},
        "waveforms": {},
        "templates": {},
        "amplitude_scalings": {},
        "spike_amplitudes": {},
        "spike_locations": {},
        "principal_components": {},
    }

    small_sorting_analyzer_2.compute(extensions_to_compute)

    # need special params to get non-nan results on a short recording
    qm_params = {
        "presence_ratio": {"bin_duration_s": 0.1},
        "amplitude_cutoff": {"num_histogram_bins": 3},
        "amplitude_cv": {"average_num_spikes_per_bin": 7, "min_num_bins": 3},
        "firing_range": {"bin_size_s": 1},
        "isi_violation": {"isi_threshold_ms": 10},
        "drift": {"interval_s": 1, "min_spikes_per_interval": 5},
        "sliding_rp_violation": {"max_ref_period_ms": 50, "bin_size_ms": 0.15},
    }

    quality_metrics_1 = compute_quality_metrics(
        small_sorting_analyzer, metric_names=get_quality_metric_list(), metric_params=qm_params, skip_pc_metrics=True
    )
    quality_metrics_2 = compute_quality_metrics(
        small_sorting_analyzer_2, metric_names=get_quality_metric_list(), metric_params=qm_params, skip_pc_metrics=True
    )

    for metric, metric_2_data in quality_metrics_2.items():
        error = "Problem with the metric " + metric
        assert quality_metrics_1[metric]["#3"] == metric_2_data[2], error
        assert quality_metrics_1[metric]["#9"] == metric_2_data[7], error
        assert quality_metrics_1[metric]["#4"] == metric_2_data[1], error


if __name__ == "__main__":
    pass
    # sorting_analyzer = _sorting_analyzer_simple()
    # print(sorting_analyzer)
    # test_unit_structure_in_output(_small_sorting_analyzer())
    # test_calculate_firing_rate_num_spikes(sorting_analyzer)
    # test_calculate_snrs(sorting_analyzer)
    # test_calculate_amplitude_cutoff(sorting_analyzer)
    # test_calculate_presence_ratio(sorting_analyzer)
    # test_calculate_amplitude_median(sorting_analyzer)
    # test_calculate_sliding_rp_violations(sorting_analyzer)
    # test_calculate_drift_metrics(sorting_analyzer)
    # test_synchrony_metrics(sorting_analyzer)
    # test_synchrony_metrics_unit_id_subset(sorting_analyzer)
    # test_synchrony_metrics_no_unit_ids(sorting_analyzer)
    # test_calculate_firing_range(sorting_analyzer)
    # test_calculate_amplitude_cv_metrics(sorting_analyzer)
    # test_calculate_sd_ratio(sorting_analyzer)

    # sorting_analyzer_violations = _sorting_analyzer_violations()
    # print(sorting_analyzer_violations)
    # test_calculate_isi_violations(sorting_analyzer_violations)
    # test_calculate_sliding_rp_violations(sorting_analyzer_violations)
    # test_calculate_rp_violations(sorting_analyzer_violations)
