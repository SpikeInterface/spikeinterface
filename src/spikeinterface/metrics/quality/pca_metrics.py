"""Cluster quality metrics computed from principal components."""

import multiprocessing as mp

# Parallel processing
import platform
import warnings
from collections import namedtuple
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from spikeinterface.core import compute_sparsity, get_random_data_chunks, load
from spikeinterface.core.analyzer_extension_core import BaseMetric
from spikeinterface.metrics.spiketrain.metrics import compute_firing_rates, compute_num_spikes


class _PCAUnitAndNeighbors:
    """
    The PC projections that the PC metrics compare, built for one unit at a time.

    Indexing by unit id gives `(pcs_flat, labels)` for the sampled spikes of the unit and of its neighbors (units whose
    main channel is in the unit's sparsity, or all units on a dense analyzer), on the unit's channels. A neighbor's
    projections are stored only for its own channels, and are set to zero on any of the unit's channels outside them.
    On a dense analyzer all units share the same arrays, so they must not be modified: writing into them would change
    them for every unit.
    """

    def __init__(self, sorting_analyzer):
        self.sorting_analyzer = sorting_analyzer
        self.projections = sorting_analyzer.get_extension("principal_components").get_data()
        if not isinstance(self.projections, np.ndarray):
            # load a zarr array into memory once, since reading it unit by unit fetches every chunk again for each unit
            self.projections = self.projections[:]
        spike_unit_indices = sorting_analyzer.get_extension("random_spikes").get_random_spikes()["unit_index"]
        self.unit_ids = sorting_analyzer.unit_ids
        self.labels = self.unit_ids[spike_unit_indices]
        self.sparse = sorting_analyzer.is_sparse()
        if self.sparse:
            self.main_channels = sorting_analyzer.get_main_channels(outputs="id", with_dict=True)
            # each unit's rows, in the order they were sampled
            order = np.argsort(spike_unit_indices, kind="stable")
            counts = np.bincount(spike_unit_indices, minlength=len(self.unit_ids))
            self.rows = dict(zip(self.unit_ids, np.split(order, np.cumsum(counts)[:-1])))
        else:
            self.dense_data = (self.projections.reshape(len(self.projections), -1), self.labels)

    def __getitem__(self, unit_id):
        if not self.sparse:
            return self.dense_data

        sparsity = self.sorting_analyzer.sparsity
        channel_ids = sparsity.unit_id_to_channel_ids[unit_id]
        channel_indices = self.sorting_analyzer.channel_ids_to_indices(channel_ids)
        neighbor_unit_ids = [u for u in self.unit_ids if self.main_channels[u] in channel_ids]
        # back in sampled order, which nearest_neighbors_metrics relies on when it subsamples
        rows = np.sort(np.concatenate([np.zeros(0, dtype=int)] + [self.rows[u] for u in neighbor_unit_ids]))

        components = np.arange(self.projections.shape[1])
        pcs = np.zeros((rows.size, components.size, channel_indices.size), dtype=self.projections.dtype)
        for u in neighbor_unit_ids:
            # a neighbor's projections are stored for its own channels only, in the first slots of each spike
            _, on_unit, on_neighbor = np.intersect1d(
                channel_indices, sparsity.unit_id_to_channel_indices[u], return_indices=True
            )
            spikes = np.searchsorted(rows, self.rows[u])
            pcs[np.ix_(spikes, components, on_unit)] = self.projections[np.ix_(self.rows[u], components, on_neighbor)]

        # explicit width: reshape can't infer -1 when there are no spikes
        return pcs.reshape(rows.size, components.size * channel_indices.size), self.labels[rows]


def _mahalanobis_metrics_function(sorting_analyzer, unit_ids, tmp_data, **metric_params):
    mahalanobis_result = namedtuple("MahalanobisResult", ["isolation_distance", "l_ratio"])

    # Use pre-computed PCA data
    pca_unit_and_neighbors = tmp_data["pca_unit_and_neighbors"]

    isolation_distance_dict = {}
    l_ratio_dict = {}

    for unit_id in unit_ids:
        pcs_flat, labels = pca_unit_and_neighbors[unit_id]

        try:
            isolation_distance, l_ratio = mahalanobis_metrics(pcs_flat, labels, unit_id)
        except Exception:
            isolation_distance = np.nan
            l_ratio = np.nan

        isolation_distance_dict[unit_id] = isolation_distance
        l_ratio_dict[unit_id] = l_ratio

    return mahalanobis_result(isolation_distance=isolation_distance_dict, l_ratio=l_ratio_dict)


class Mahalanobis(BaseMetric):
    metric_name = "mahalanobis"
    metric_function = _mahalanobis_metrics_function
    metric_params = {}
    metric_columns = {"isolation_distance": float, "l_ratio": float}
    metric_descriptions = {
        "isolation_distance": "Isolation distance metric based on Mahalanobis distance.",
        "l_ratio": "L-ratio metric based on Mahalanobis distance.",
    }
    depend_on = ["principal_components"]
    needs_tmp_data = True
    deprecated_names = ["l_ratio", "isolation_distance"]


def _d_prime_metric_function(sorting_analyzer, unit_ids, tmp_data, **metric_params):
    # Use pre-computed PCA data
    pca_unit_and_neighbors = tmp_data["pca_unit_and_neighbors"]

    d_prime_dict = {}

    for unit_id in unit_ids:
        if len(unit_ids) == 1:
            d_prime_dict[unit_id] = np.nan
            continue

        pcs_flat, labels = pca_unit_and_neighbors[unit_id]

        try:
            d_prime = d_prime_metric(pcs_flat, labels, unit_id)
        except Exception:
            d_prime = np.nan

        d_prime_dict[unit_id] = d_prime

    return d_prime_dict


class DPrime(BaseMetric):
    metric_name = "d_prime"
    metric_function = _d_prime_metric_function
    metric_params = {}
    metric_columns = {"d_prime": float}
    metric_descriptions = {"d_prime": "D-prime metric based on Linear Discriminant Analysis in PCA space."}
    depend_on = ["principal_components"]
    needs_tmp_data = True


def _nn_one_unit(args):
    unit_id, pcs_flat, labels, metric_params = args

    try:
        nn_hit_rate, nn_miss_rate = nearest_neighbors_metrics(pcs_flat, labels, unit_id, **metric_params)
    except Exception:
        nn_hit_rate = np.nan
        nn_miss_rate = np.nan

    return unit_id, nn_hit_rate, nn_miss_rate


def _nearest_neighbor_metric_function(sorting_analyzer, unit_ids, tmp_data, **metric_params):
    nn_result = namedtuple("NearestNeighborResult", ["nn_hit_rate", "nn_miss_rate"])

    # Use pre-computed PCA data
    pca_unit_and_neighbors = tmp_data["pca_unit_and_neighbors"]

    nn_hit_rate_dict = {}
    nn_miss_rate_dict = {}

    for unit_id in unit_ids:
        pcs_flat, labels = pca_unit_and_neighbors[unit_id]

        try:
            nn_hit_rate, nn_miss_rate = nearest_neighbors_metrics(pcs_flat, labels, unit_id, **metric_params)
        except Exception:
            nn_hit_rate = np.nan
            nn_miss_rate = np.nan

        nn_hit_rate_dict[unit_id] = nn_hit_rate
        nn_miss_rate_dict[unit_id] = nn_miss_rate

    return nn_result(nn_hit_rate=nn_hit_rate_dict, nn_miss_rate=nn_miss_rate_dict)


class NearestNeighbor(BaseMetric):
    metric_name = "nearest_neighbor"
    metric_function = _nearest_neighbor_metric_function
    metric_params = {"max_spikes": 10000, "n_neighbors": 5}
    metric_columns = {"nn_hit_rate": float, "nn_miss_rate": float}
    metric_descriptions = {
        "nn_hit_rate": "Nearest neighbor hit rate metric based on PCA space.",
        "nn_miss_rate": "Nearest neighbor miss rate metric based on PCA space.",
    }
    depend_on = ["principal_components"]
    needs_tmp_data = True


def _nn_advanced_one_unit(args):
    unit_id, sorting_analyzer_or_folder, n_spikes_all_units, fr_all_units, metric_params, seed, lazy = args
    if isinstance(sorting_analyzer_or_folder, (str, Path)):
        sorting_analyzer = load(sorting_analyzer_or_folder, lazy=lazy)
    else:
        sorting_analyzer = sorting_analyzer_or_folder

    nn_isolation_params = {
        k: v
        for k, v in metric_params.items()
        if k
        in [
            "max_spikes",
            "min_spikes",
            "min_fr",
            "n_neighbors",
            "n_components",
            "radius_um",
            "min_spatial_overlap",
        ]
    }
    nn_noise_params = {
        k: v
        for k, v in metric_params.items()
        if k in ["max_spikes", "min_spikes", "min_fr", "n_neighbors", "n_components", "radius_um"]
    }

    # NN Isolation
    try:
        nn_isolation, nn_unit_id = nearest_neighbors_isolation(
            sorting_analyzer,
            unit_id,
            n_spikes_all_units=n_spikes_all_units,
            fr_all_units=fr_all_units,
            seed=seed,
            **nn_isolation_params,
        )
    except Exception:
        nn_isolation, nn_unit_id = np.nan, np.nan

    # NN Noise Overlap
    try:
        nn_noise_overlap = nearest_neighbors_noise_overlap(
            sorting_analyzer,
            unit_id,
            n_spikes_all_units=n_spikes_all_units,
            fr_all_units=fr_all_units,
            seed=seed,
            **nn_noise_params,
        )
    except Exception:
        nn_noise_overlap = np.nan

    return unit_id, nn_isolation, nn_unit_id, nn_noise_overlap


def _nn_advanced_metric_function(sorting_analyzer, unit_ids, tmp_data, job_kwargs, **metric_params):
    nn_advanced_result = namedtuple("NNAdvancedResult", ["nn_isolation", "nn_noise_overlap"])

    # Use pre-computed data
    n_spikes_all_units = tmp_data["n_spikes_all_units"]
    fr_all_units = tmp_data["fr_all_units"]

    # Extract job parameters
    n_jobs = job_kwargs.get("n_jobs", 1)
    progress_bar = False
    mp_context = job_kwargs.get("mp_context", None)
    seed = metric_params.get("seed", None)

    if sorting_analyzer.format == "memory" and n_jobs > 1:
        warnings.warn(
            "Computing 'nn_advanced' metric in parallel with a SortingAnalyzer in memory is not supported. "
            "Falling back to n_jobs=1."
        )
        n_jobs = 1

    nn_isolation_dict = {}
    nn_unit_id_dict = {}
    nn_noise_overlap_dict = {}

    if n_jobs == 1:
        # Sequential processing
        units_loop = unit_ids
        if progress_bar:
            from tqdm.auto import tqdm

            units_loop = tqdm(units_loop, desc="Advanced NN metrics")

        for unit_id in units_loop:
            _, nn_isolation, nn_unit_id, nn_noise_overlap = _nn_advanced_one_unit(
                (
                    unit_id,
                    sorting_analyzer,
                    n_spikes_all_units,
                    fr_all_units,
                    metric_params,
                    seed,
                    sorting_analyzer._lazy,
                )
            )
            nn_isolation_dict[unit_id] = nn_isolation
            nn_noise_overlap_dict[unit_id] = nn_noise_overlap
    else:
        if mp_context is not None and platform.system() == "Windows":
            assert mp_context != "fork", "'fork' mp_context not supported on Windows!"
        elif mp_context == "fork" and platform.system() == "Darwin":
            warnings.warn('As of Python 3.8 "fork" is no longer considered safe on macOS')

        # Prepare arguments
        # If we got here, we are sure the sorting_analyzer is saved on disk
        args_list = []
        for unit_id in unit_ids:
            args_list.append(
                (
                    unit_id,
                    sorting_analyzer.folder,
                    n_spikes_all_units,
                    fr_all_units,
                    metric_params,
                    seed,
                    sorting_analyzer._lazy,
                )
            )

        with ProcessPoolExecutor(
            max_workers=n_jobs,
            mp_context=mp.get_context(mp_context) if mp_context else None,
        ) as executor:
            results = executor.map(_nn_advanced_one_unit, args_list)
            if progress_bar:
                from tqdm.auto import tqdm

                results = tqdm(results, total=len(unit_ids), desc="Advanced NN metrics")

            for unit_id, nn_isolation, nn_unit_id, nn_noise_overlap in results:
                nn_isolation_dict[unit_id] = nn_isolation
                nn_unit_id_dict[unit_id] = nn_unit_id
                nn_noise_overlap_dict[unit_id] = nn_noise_overlap

    return nn_advanced_result(nn_isolation=nn_isolation_dict, nn_noise_overlap=nn_noise_overlap_dict)


class NearestNeighborAdvanced(BaseMetric):
    metric_name = "nn_advanced"
    metric_function = _nn_advanced_metric_function
    metric_params = {
        "max_spikes": 1000,
        "min_spikes": 10,
        "min_fr": 0.0,
        "n_neighbors": 4,
        "n_components": 10,
        "radius_um": 100,
        "min_spatial_overlap": 0.5,
        "seed": None,
    }
    metric_columns = {"nn_isolation": float, "nn_noise_overlap": float}
    metric_descriptions = {
        "nn_isolation": "Nearest neighbor isolation metric based on PCA space.",
        "nn_noise_overlap": "Nearest neighbor noise overlap metric based on PCA space.",
    }
    depend_on = ["principal_components", "waveforms", "templates"]
    needs_tmp_data = True
    needs_job_kwargs = True
    deprecated_names = ["nn_isolation", "nn_noise_overlap"]


def _silhouette_metric_function(sorting_analyzer, unit_ids, tmp_data, **metric_params):
    # Use pre-computed PCA data
    pca_unit_and_neighbors = tmp_data["pca_unit_and_neighbors"]

    silhouette_dict = {}
    method = metric_params.get("method", "simplified")

    for unit_id in unit_ids:
        pcs_flat, labels = pca_unit_and_neighbors[unit_id]

        try:
            if method == "simplified":
                silhouette_value = simplified_silhouette_score(pcs_flat, labels, unit_id)
            else:  # method == "full"
                silhouette_value = silhouette_score(pcs_flat, labels, unit_id)
        except Exception:
            silhouette_value = np.nan

        silhouette_dict[unit_id] = silhouette_value

    return silhouette_dict


class Silhouette(BaseMetric):
    metric_name = "silhouette"
    metric_function = _silhouette_metric_function
    metric_params = {"method": "simplified"}
    metric_columns = {"silhouette": float}
    metric_descriptions = {"silhouette": "Silhouette score metric based on PCA space."}
    depend_on = ["principal_components"]
    needs_tmp_data = True


pca_metrics_list = [
    Mahalanobis,
    DPrime,
    NearestNeighbor,
    Silhouette,
    NearestNeighborAdvanced,
]


#################################################################
# Code from spikemetrics
def mahalanobis_metrics(all_pcs, all_labels, this_unit_id):
    """
    Calculate isolation distance and L-ratio (metrics computed from Mahalanobis distance).

    Parameters
    ----------
    all_pcs : 2d array
        The PCs of this unit's spikes and of the units it is compared with, organized as [num_spikes, PCs].
        Usually a sample of each unit's spikes rather than all of them.
    all_labels : 1d array
        The cluster labels for the spikes in `all_pcs`.
    this_unit_id : int
        The ID for the unit to calculate these metrics for.

    Returns
    -------
    isolation_distance : float
        Isolation distance of this unit. NaN when the unit has more spikes than the other units together,
        where it is undefined.
    l_ratio : float
        L-ratio for this unit.

    References
    ----------
    Based on metrics described in [Schmitzer-Torbert]_
    """
    import scipy.spatial.distance
    import scipy.stats

    pcs_for_this_unit = all_pcs[all_labels == this_unit_id]
    pcs_for_other_units = all_pcs[all_labels != this_unit_id]

    mean_value = np.mean(pcs_for_this_unit, 0, keepdims=True)

    try:
        VI = np.linalg.inv(np.cov(pcs_for_this_unit.T))
    except np.linalg.linalg.LinAlgError:
        # case of singular matrix
        return np.nan, np.nan

    mahalanobis_other = np.sort(scipy.spatial.distance.cdist(mean_value, pcs_for_other_units, "mahalanobis", VI=VI)[0])

    # number of spikes
    num_spikes_self = pcs_for_this_unit.shape[0]
    num_spikes_other = pcs_for_other_units.shape[0]
    n = min(num_spikes_self, num_spikes_other)

    if n >= 2:
        dof = pcs_for_this_unit.shape[1]  # number of features
        l_ratio = np.sum(1 - scipy.stats.chi2.cdf(pow(mahalanobis_other, 2), dof)) / num_spikes_self
        # undefined when the unit has more spikes than the other units together
        isolation_distance = pow(mahalanobis_other[n - 1], 2) if num_spikes_self <= num_spikes_other else np.nan
        # if math.isnan(l_ratio):
        #     print("NaN detected", mahalanobis_other, VI)
    else:
        l_ratio = np.nan
        isolation_distance = np.nan

    return isolation_distance, l_ratio


def d_prime_metric(all_pcs, all_labels, this_unit_id) -> float:
    """
    Calculate d-prime based on Linear Discriminant Analysis.

    Parameters
    ----------
    all_pcs : 2d array
        The PCs of this unit's spikes and of the units it is compared with, organized as [num_spikes, PCs].
        Usually a sample of each unit's spikes rather than all of them.
    all_labels : 1d array
        The cluster labels for the spikes in `all_pcs`.
    this_unit_id : int
        The ID for the unit to calculate these metrics for.

    Returns
    -------
    d_prime : float
        D prime measure of this unit.

    References
    ----------
    Based on metric described in [Hill]_
    """
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    X = all_pcs

    y = all_labels == this_unit_id

    lda = LinearDiscriminantAnalysis(n_components=1)

    X_flda = lda.fit_transform(X, y)

    flda_this_cluster = X_flda[y]
    flda_other_cluster = X_flda[~y]

    d_prime = (np.mean(flda_this_cluster) - np.mean(flda_other_cluster)) / np.sqrt(
        (np.var(flda_this_cluster) + np.var(flda_other_cluster)) / 2
    )

    return d_prime


def nearest_neighbors_metrics(all_pcs, all_labels, this_unit_id, max_spikes, n_neighbors):
    """
    Calculate unit contamination based on NearestNeighbors search in PCA space.

    Parameters
    ----------
    all_pcs : 2d array
        The PCs of this unit's spikes and of the units it is compared with, organized as [num_spikes, PCs].
        Usually a sample of each unit's spikes rather than all of them.
    all_labels : 1d array
        The cluster labels for the spikes in `all_pcs`.
    this_unit_id : int
        The ID for the unit to calculate these metrics for.
    max_spikes : int
        The number of spikes to use, per cluster.
        Note that the calculation can be very slow when this number is >20000.
    n_neighbors : int
        The number of neighbors to use.

    Returns
    -------
    hit_rate : float
        Fraction of neighbors for target cluster that are also in target cluster.
    miss_rate : float
        Fraction of neighbors outside target cluster that are in target cluster.

    Notes
    -----
    A is a (hopefully) representative subset of cluster X

    .. math::

        NN_hit(X) = 1/k \\sum_i=1^k |{{x in A such that ith closest neighbor is in X}}| / \\|A\\|

    References
    ----------
    Based on metrics described in [Chung]_
    """
    from sklearn.neighbors import NearestNeighbors

    total_spikes = all_pcs.shape[0]
    ratio = max_spikes / total_spikes

    # if no other units in the vicinity, return best possible option
    if len(np.unique(all_labels)) == 1:
        warnings.warn(
            f"No other units found in the vicinity of {this_unit_id}. Setting nn_hit_rate=1 and nn_miss_rate=0"
        )
        return 1.0, 0.0

    this_unit = all_labels == this_unit_id
    this_unit_pcs = all_pcs[this_unit]
    other_units_pcs = all_pcs[~this_unit]
    X = np.concatenate((this_unit_pcs, other_units_pcs), 0)

    num_obs_this_unit = np.sum(this_unit)

    if ratio < 1:
        # Subsample spikes
        inds = np.arange(0, X.shape[0] - 1, 1 / ratio).astype("int")
        X = X[inds, :]
        num_obs_this_unit = int(num_obs_this_unit * ratio)

    nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(X)
    indices = nbrs.kneighbors(return_distance=False)  # don't feed X so it won't return itself as neighbor

    this_cluster_nearest = indices[:num_obs_this_unit].flatten()
    other_cluster_nearest = indices[num_obs_this_unit:].flatten()

    hit_rate = np.mean(this_cluster_nearest < num_obs_this_unit)
    miss_rate = np.mean(other_cluster_nearest < num_obs_this_unit)

    return hit_rate, miss_rate


def nearest_neighbors_isolation(
    sorting_analyzer,
    this_unit_id: int | str,
    n_spikes_all_units: dict = None,
    fr_all_units: dict = None,
    max_spikes: int = 1000,
    min_spikes: int = 10,
    min_fr: float = 0.0,
    n_neighbors: int = 5,
    n_components: int = 10,
    radius_um: float = 100,
    min_spatial_overlap: float = 0.5,
    seed=None,
):
    """
    Calculate unit isolation based on NearestNeighbors search in PCA space.

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        A SortingAnalyzer object.
    this_unit_id : int | str
        The ID for the unit to calculate these metrics for.
    n_spikes_all_units : dict, default: None
        Dictionary of the form ``{<unit_id>: <n_spikes>}`` for the waveform extractor.
        Recomputed if None.
    fr_all_units : dict, default: None
        Dictionary of the form ``{<unit_id>: <firing_rate>}`` for the waveform extractor.
        Recomputed if None.
    max_spikes : int, default: 1000
        Max number of spikes to use per unit.
    min_spikes : int, default: 10
        Min number of spikes a unit must have to go through with metric computation.
        Units with spikes < min_spikes gets numpy.NaN as the quality metric,
        and are ignored when selecting other units' neighbors.
    min_fr : float, default: 0.0
        Min firing rate a unit must have to go through with metric computation.
        Units with firing rate < min_fr gets numpy.NaN as the quality metric,
        and are ignored when selecting other units' neighbors.
    n_neighbors : int, default: 5
        Number of neighbors to check membership of.
    n_components : int, default: 10
        The number of PC components to use to project the snippets to.
    radius_um : float, default: 100
        The radius, in µm, that channels need to be within the peak channel to be included.
        is not sparse already.
    min_spatial_overlap : float, default: 100
        In case sorting_analyzer is sparse, other units are selected if they share at least
        `min_spatial_overlap` times `n_target_unit_channels` with the target unit.
    seed : int, default: None
        Seed for random subsampling of spikes.

    Returns
    -------
    nn_isolation : float
        The calculation nearest neighbor isolation metric for `this_unit_id`.
        If the unit has fewer than `min_spikes`, returns numpy.NaN instead.
    nn_unit_id : np.int16
        Id of the "nearest neighbor" unit (unit with lowest isolation score from `this_unit_id`).

    Notes
    -----
    The overall logic of this approach is:

    #. Choose a cluster
    #. Compute the isolation score with every other cluster
    #. Isolation score is defined as the min of 2. (i.e. 'worst-case measure')

    The implementation of this approach is:

    Let A and B be two clusters from sorting.

    We set \\|A\\| = \\|B\\|:

        * | If max_spikes < \\|A\\| and max_spikes < \\|B\\|:
          |     Then randomly subsample max_spikes samples from A and B.
        * | If max_spikes > min(\\|A\\|, \\|B\\|) (e.g. \\|A\\| > max_spikes > \\|B\\|):
          |     Then randomly subsample min(\\|A\\|, \\|B\\|) samples from A and B.

    This is because the metric is affected by the size of the clusters being compared
    independently of how well-isolated they are.

    We also restrict the waveforms to channels with significant signal.

    See docstring for `_compute_isolation` for the definition of isolation score.

    References
    ----------
    Based on isolation metric described in [Chung]_
    """
    from sklearn.decomposition import IncrementalPCA

    rng = np.random.default_rng(seed=seed)

    waveforms_ext = sorting_analyzer.get_extension("waveforms")
    assert waveforms_ext is not None, "nearest_neighbors_isolation() need extension 'waveforms'"

    sorting = sorting_analyzer.sorting
    all_units_ids = sorting.get_unit_ids()
    if n_spikes_all_units is None:
        n_spikes_all_units = compute_num_spikes(sorting_analyzer)
    if fr_all_units is None:
        fr_all_units = compute_firing_rates(sorting_analyzer)

    # if target unit has fewer than `min_spikes` spikes, print out a warning and return NaN
    if n_spikes_all_units[this_unit_id] < min_spikes:
        warnings.warn(
            f"Unit {this_unit_id} has fewer spikes than specified by `min_spikes` "
            f"({min_spikes}); returning NaN as the quality metric..."
        )
        return np.nan, np.nan
    elif fr_all_units[this_unit_id] < min_fr:
        warnings.warn(
            f"Unit {this_unit_id} has a firing rate below the specified `min_fr` "
            f"({min_fr} Hz); returning NaN as the quality metric..."
        )
        return np.nan, np.nan
    else:
        # first remove the units with too few spikes
        unit_ids_to_keep = np.array(
            [
                unit
                for unit in all_units_ids
                if (n_spikes_all_units[unit] >= min_spikes and fr_all_units[unit] >= min_fr)
            ]
        )
        sorting = sorting.select_units(unit_ids=unit_ids_to_keep)

        all_units_ids = sorting.get_unit_ids()
        other_units_ids = np.setdiff1d(all_units_ids, this_unit_id)

        # get waveforms of target unit
        # waveforms_target_unit = sorting_analyzer.get_waveforms(unit_id=this_unit_id)
        waveforms_target_unit = waveforms_ext.get_waveforms_one_unit(unit_id=this_unit_id, force_dense=False)

        n_spikes_target_unit = waveforms_target_unit.shape[0]

        # find units whose signal channels (i.e. channels inside some radius around
        # the channel with largest amplitude) overlap with signal channels of the target unit
        if sorting_analyzer.is_sparse():
            sparsity = sorting_analyzer.sparsity
        else:
            sparsity = compute_sparsity(sorting_analyzer, method="radius", radius_um=radius_um)
        closest_chans_target_unit = sparsity.unit_id_to_channel_indices[this_unit_id]
        n_channels_target_unit = len(closest_chans_target_unit)
        # select other units that have a minimum spatial overlap with target unit
        other_units_ids = [
            unit_id
            for unit_id in other_units_ids
            if np.sum(np.isin(sparsity.unit_id_to_channel_indices[unit_id], closest_chans_target_unit))
            >= (n_channels_target_unit * min_spatial_overlap)
        ]

        # if no unit is within neighborhood of target unit, then just say isolation is 1 (best possible)
        if not other_units_ids:
            nn_isolation = 1
            nn_unit_id = np.nan
        # if there are units to compare, then compute isolation with each
        else:
            isolation = np.zeros(
                len(other_units_ids),
            )
            for other_unit_id in other_units_ids:
                # waveforms_other_unit = sorting_analyzer.get_waveforms(unit_id=other_unit_id)
                waveforms_other_unit = waveforms_ext.get_waveforms_one_unit(unit_id=other_unit_id, force_dense=False)

                n_spikes_other_unit = waveforms_other_unit.shape[0]
                closest_chans_other_unit = sparsity.unit_id_to_channel_indices[other_unit_id]
                n_snippets = np.min([n_spikes_target_unit, n_spikes_other_unit, max_spikes])

                # make the two clusters equal in terms of: number of spikes & channels with signal
                waveforms_target_unit_idx = rng.choice(n_spikes_target_unit, size=n_snippets, replace=False)
                waveforms_target_unit_sampled = waveforms_target_unit[waveforms_target_unit_idx]
                waveforms_other_unit_idx = rng.choice(n_spikes_other_unit, size=n_snippets, replace=False)
                waveforms_other_unit_sampled = waveforms_other_unit[waveforms_other_unit_idx]

                # project this unit and other unit waveforms on common subspace
                common_channel_idxs = np.intersect1d(closest_chans_target_unit, closest_chans_other_unit)
                if sorting_analyzer.is_sparse():
                    # in this case, waveforms are sparse so we need to do some smart indexing
                    waveforms_target_unit_sampled = waveforms_target_unit_sampled[
                        :, :, np.isin(closest_chans_target_unit, common_channel_idxs)
                    ]
                    waveforms_other_unit_sampled = waveforms_other_unit_sampled[
                        :, :, np.isin(closest_chans_other_unit, common_channel_idxs)
                    ]
                else:
                    waveforms_target_unit_sampled = waveforms_target_unit_sampled[:, :, common_channel_idxs]
                    waveforms_other_unit_sampled = waveforms_other_unit_sampled[:, :, common_channel_idxs]

                # compute principal components after concatenation
                all_snippets = np.concatenate(
                    [
                        waveforms_target_unit_sampled.reshape((n_snippets, -1)),
                        waveforms_other_unit_sampled.reshape((n_snippets, -1)),
                    ],
                    axis=0,
                )
                pca = IncrementalPCA(n_components=n_components)
                pca.partial_fit(all_snippets)
                projected_snippets = pca.transform(all_snippets)

                # compute isolation
                isolation[other_unit_id == other_units_ids] = _compute_isolation(
                    projected_snippets[:n_snippets, :], projected_snippets[n_snippets:, :], n_neighbors
                )
            # isolation metric is the minimum of the pairwise isolations
            # nn_unit_id is the unit with lowest isolation score
            nn_isolation = np.min(isolation)
            nn_unit_id = other_units_ids[np.argmin(isolation)]

        return nn_isolation, nn_unit_id


def nearest_neighbors_noise_overlap(
    sorting_analyzer,
    this_unit_id: int | str,
    n_spikes_all_units: dict = None,
    fr_all_units: dict = None,
    max_spikes: int = 1000,
    min_spikes: int = 10,
    min_fr: float = 0.0,
    n_neighbors: int = 5,
    n_components: int = 10,
    radius_um: float = 100,
    seed=None,
):
    """
    Calculate unit noise overlap based on NearestNeighbors search in PCA space.

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        A SortingAnalyzer object.
    this_unit_id : int | str
        The ID of the unit to calculate this metric on.
    n_spikes_all_units : dict, default: None
        Dictionary of the form ``{<unit_id>: <n_spikes>}`` for the waveform extractor.
        Recomputed if None.
    fr_all_units : dict, default: None
        Dictionary of the form ``{<unit_id>: <firing_rate>}`` for the waveform extractor.
        Recomputed if None.
    max_spikes : int, default: 1000
        The max number of spikes to use per cluster.
    min_spikes : int, default: 10
        Min number of spikes a unit must have to go through with metric computation.
        Units with spikes < min_spikes gets numpy.NaN as the quality metric.
    min_fr : float, default: 0.0
        Min firing rate a unit must have to go through with metric computation.
        Units with firing rate < min_fr gets numpy.NaN as the quality metric.
    n_neighbors : int, default: 5
        The number of neighbors to check membership.
    n_components : int, default: 10
        The number of PC components to use to project the snippets to.
    radius_um : float, default: 100
        The radius, in µm, that channels need to be within the peak channel to be included.
    seed : int, default: 0
        Random seed for subsampling spikes.

    Returns
    -------
    nn_noise_overlap : float
        The computed nearest neighbor noise estimate.
        If the unit has fewer than `min_spikes`, returns numpy.NaN instead.

    Notes
    -----
    The general logic of this measure is:

    1. Generate a noise cluster by randomly sampling voltage snippets from recording.
    2. Subtract projection onto the weighted average of noise snippets
       of both the target and noise clusters to correct for bias in sampling.
    3. Compute the isolation score between the noise cluster and the target cluster.

    As with nn_isolation, the clusters that are compared (target and noise clusters)
    have the same number of spikes.

    See docstring for `_compute_isolation` for the definition of isolation score.

    References
    ----------
    Based on noise overlap metric described in [Chung]_
    """
    from sklearn.decomposition import IncrementalPCA

    rng = np.random.default_rng(seed=seed)

    waveforms_ext = sorting_analyzer.get_extension("waveforms")
    assert waveforms_ext is not None, "nearest_neighbors_isolation() need extension 'waveforms'"

    templates_ext = sorting_analyzer.get_extension("templates")
    assert templates_ext is not None, "nearest_neighbors_isolation() need extension 'templates'"

    try:
        sorting_analyzer.get_extension("templates").get_data(operator="median")
    except KeyError:
        warnings.warn(
            "nearest_neighbors_isolation() need extension 'templates' calculated with the 'median' operator."
            "You can run sorting_analyzer.compute('templates', operators=['average', 'median']) to calculate templates based on both average and median modes."
        )

    if n_spikes_all_units is None:
        n_spikes_all_units = compute_num_spikes(sorting_analyzer)
    if fr_all_units is None:
        fr_all_units = compute_firing_rates(sorting_analyzer)

    # if target unit has fewer than `min_spikes` spikes, print out a warning and return NaN
    if n_spikes_all_units[this_unit_id] < min_spikes:
        warnings.warn(
            f"Unit {this_unit_id} has fewer spikes than specified by `min_spikes` "
            f"({min_spikes}); returning NaN as the quality metric..."
        )
        return np.nan
    elif fr_all_units[this_unit_id] < min_fr:
        warnings.warn(
            f"Unit {this_unit_id} has a firing rate below the specified `min_fr` "
            f"({min_fr} Hz); returning NaN as the quality metric...",
        )
        return np.nan
    else:
        # get random snippets from the recording to create a noise cluster
        nsamples = waveforms_ext.nbefore + waveforms_ext.nafter
        recording = sorting_analyzer.recording
        noise_cluster = get_random_data_chunks(
            recording,
            return_in_uV=sorting_analyzer.return_in_uV,
            num_chunks_per_segment=max_spikes,
            chunk_size=nsamples,
            seed=seed,
        )
        noise_cluster = np.reshape(noise_cluster, (max_spikes, nsamples, -1))

        # get waveforms for target cluster
        # waveforms = sorting_analyzer.get_waveforms(unit_id=this_unit_id).copy()
        waveforms = waveforms_ext.get_waveforms_one_unit(unit_id=this_unit_id, force_dense=False).copy()

        # adjust the size of the target and noise clusters to be equal
        if waveforms.shape[0] > max_spikes:
            wf_ind = rng.choice(waveforms.shape[0], max_spikes, replace=False)
            waveforms = waveforms[wf_ind]
            n_snippets = max_spikes
        elif waveforms.shape[0] < max_spikes:
            noise_ind = rng.choice(noise_cluster.shape[0], waveforms.shape[0], replace=False)
            noise_cluster = noise_cluster[noise_ind]
            n_snippets = waveforms.shape[0]
        else:
            n_snippets = max_spikes

        # restrict to channels with significant signal
        if sorting_analyzer.is_sparse():
            sparsity = sorting_analyzer.sparsity
        else:
            sparsity = compute_sparsity(sorting_analyzer, method="radius", radius_um=radius_um)
        noise_cluster = noise_cluster[:, :, sparsity.unit_id_to_channel_indices[this_unit_id]]

        # compute weighted noise snippet (Z)
        # median_waveform = sorting_analyzer.get_template(unit_id=this_unit_id, mode="median")
        all_templates = templates_ext.get_data(operator="median")
        this_unit_index = sorting_analyzer.sorting.id_to_index(this_unit_id)
        median_waveform = all_templates[this_unit_index, :, :]

        # in case sorting_analyzer is sparse, waveforms and templates are already sparse
        if not sorting_analyzer.is_sparse():
            # @alessio : this next line is suspicious because the waveforms is already sparse no ? Am i wrong ?
            waveforms = waveforms[:, :, sparsity.unit_id_to_channel_indices[this_unit_id]]
            median_waveform = median_waveform[:, sparsity.unit_id_to_channel_indices[this_unit_id]]

        tmax, chmax = np.unravel_index(np.argmax(np.abs(median_waveform)), median_waveform.shape)
        weights = [noise_clip[tmax, chmax] for noise_clip in noise_cluster]
        weights = np.asarray(weights)
        weights = weights / np.sum(weights)
        weighted_noise_snippet = np.sum(weights * noise_cluster.swapaxes(0, 2), axis=2).swapaxes(0, 1)

        # subtract projection onto weighted noise snippet
        for snippet in range(n_snippets):
            waveforms[snippet, :, :] = _subtract_clip_component(waveforms[snippet, :, :], weighted_noise_snippet)
            noise_cluster[snippet, :, :] = _subtract_clip_component(
                noise_cluster[snippet, :, :], weighted_noise_snippet
            )

        # compute principal components after concatenation
        all_snippets = np.concatenate(
            [waveforms.reshape((n_snippets, -1)), noise_cluster.reshape((n_snippets, -1))], axis=0
        )
        pca = IncrementalPCA(n_components=n_components)
        pca.partial_fit(all_snippets)
        projected_snippets = pca.transform(all_snippets)

        # compute overlap
        nn_noise_overlap = 1 - _compute_isolation(
            projected_snippets[:n_snippets, :], projected_snippets[n_snippets:, :], n_neighbors
        )

        return nn_noise_overlap


def simplified_silhouette_score(all_pcs, all_labels, this_unit_id):
    """
    Calculate the simplified silhouette score for each cluster. The value ranges
    from -1 (bad clustering) to 1 (good clustering). The simplified silhoutte score
    utilizes the centroids for distance calculations rather than pairwise calculations.

    Parameters
    ----------
    all_pcs : 2d array
        The PCs of this unit's spikes and of the units it is compared with, organized as [num_spikes, PCs].
        Usually a sample of each unit's spikes rather than all of them.
    all_labels : 1d array
        The cluster labels for the spikes in `all_pcs`.
    this_unit_id : int
        The ID for the unit to calculate this metric for.

    Returns
    -------
    unit_silhouette_score : float
        Simplified Silhouette Score for this unit.

    References
    ----------
    Based on simplified silhouette score suggested by [Hruschka]_
    """
    import scipy.spatial.distance

    pcs_for_this_unit = all_pcs[all_labels == this_unit_id]
    centroid_for_this_unit = np.mean(pcs_for_this_unit, 0, keepdims=True)
    distances_for_this_unit = scipy.spatial.distance.cdist(centroid_for_this_unit, pcs_for_this_unit)
    distance = np.inf

    # find centroid of other cluster and measure distances to that rather than pairwise
    # if less than current minimum distance update
    for label in np.unique(all_labels):
        if label != this_unit_id:
            pcs_for_other_cluster = all_pcs[all_labels == label]
            centroid_for_other_cluster = np.mean(pcs_for_other_cluster, 0, keepdims=True)
            distances_for_other_cluster = scipy.spatial.distance.cdist(centroid_for_other_cluster, pcs_for_this_unit)
            mean_distance_for_other_cluster = np.mean(distances_for_other_cluster)
            if mean_distance_for_other_cluster < distance:
                distance = mean_distance_for_other_cluster
                distances_for_minimum_cluster = distances_for_other_cluster

    sil_distances = (distances_for_minimum_cluster - distances_for_this_unit) / np.maximum(
        distances_for_minimum_cluster, distances_for_this_unit
    )

    unit_silhouette_score = np.mean(sil_distances)
    return unit_silhouette_score


def silhouette_score(all_pcs, all_labels, this_unit_id):
    """
    Calculate the silhouette score which is a marker of cluster quality ranging from
    -1 (bad clustering) to 1 (good clustering). Distances are all calculated as pairwise
    comparisons of all data points.

    Parameters
    ----------
    all_pcs : 2d array
        The PCs of this unit's spikes and of the units it is compared with, organized as [num_spikes, PCs].
        Usually a sample of each unit's spikes rather than all of them.
    all_labels : 1d array
        The cluster labels for the spikes in `all_pcs`.
    this_unit_id : int
        The ID for the unit to calculate this metric for.

    Returns
    -------
    unit_silhouette_score : float
        Silhouette Score for this unit.

    References
    ----------
    Based on [Rousseeuw]_
    """
    import scipy.spatial.distance

    pcs_for_this_unit = all_pcs[all_labels == this_unit_id, :]
    distances_for_this_unit = scipy.spatial.distance.cdist(pcs_for_this_unit, pcs_for_this_unit)
    distance = np.inf

    # iterate through all other clusters and do pairwise distance comparisons
    # if current cluster distances < current mimimum update
    for label in np.unique(all_labels):
        if label != this_unit_id:
            pcs_for_other_cluster = all_pcs[all_labels == label, :]
            distances_for_other_cluster = scipy.spatial.distance.cdist(pcs_for_other_cluster, pcs_for_this_unit)
            mean_distance_for_other_cluster = np.mean(distances_for_other_cluster)
            if mean_distance_for_other_cluster < distance:
                distance = mean_distance_for_other_cluster
                distances_for_minimum_cluster = distances_for_other_cluster

    sil_distances = (distances_for_minimum_cluster - distances_for_this_unit) / np.maximum(
        distances_for_minimum_cluster, distances_for_this_unit
    )

    unit_silhouette_score = np.mean(sil_distances)
    return unit_silhouette_score


def _subtract_clip_component(clip1, component):
    V1 = clip1.flatten()
    V2 = component.flatten()
    V1 = V1 - V2 * np.dot(V1, V2) / np.dot(V2, V2)

    return V1.reshape(clip1.shape)


def _compute_isolation(pcs_target_unit, pcs_other_unit, n_neighbors: int):
    """
    Compute the isolation score used for nn_isolation and nn_noise_overlap.

    Parameters
    ----------
    pcs_target_unit : 2d array
        PCA projection of the spikes in the target cluster, as [n_spikes, n_components].
    pcs_other_unit : 2d array
        PCA projection of the spikes in the other cluster, as [n_spikes, n_components].
    n_neighbors : int
        The number of nearest neighbors to check membership of.

    Returns
    -------
    isolation : float
        The computed isolation score.

    Notes
    -----
    Definition of isolation score:
        Isolation(A, B) = 1/k \\sum_{j=1}^k |{x \\in A U B: \rho(x)=\rho(jth nearest neighbor of x)}| / |A U B|
            where \rho(x) is the cluster x belongs to (in this case, either A or B)
    Note that this definition implies that the isolation score:
        (1) ranges from 0 to 1; and
        (2) is symmetric, i.e. Isolation(A, B) = Isolation(B, A)
    """
    from sklearn.neighbors import NearestNeighbors

    # get lengths
    n_spikes_target = pcs_target_unit.shape[0]
    n_spikes_other = pcs_other_unit.shape[0]

    # concatenate
    pcs_concat = np.concatenate((pcs_target_unit, pcs_other_unit), axis=0)
    label_concat = np.concatenate((np.zeros(n_spikes_target), np.ones(n_spikes_other)))

    # if n_neighbors is greater than the number of spikes in both clusters, set it to max possible
    if n_neighbors > len(label_concat):
        n_neighbors_adjusted = len(label_concat) - 1
    else:
        n_neighbors_adjusted = n_neighbors

    _, membership_ind = (
        NearestNeighbors(n_neighbors=n_neighbors_adjusted, algorithm="auto").fit(pcs_concat).kneighbors()
    )

    target_nn_in_target = np.sum(label_concat[membership_ind[:n_spikes_target]] == 0)
    other_nn_in_other = np.sum(label_concat[membership_ind[n_spikes_target:]] == 1)

    isolation = (target_nn_in_target + other_nn_in_other) / (n_spikes_target + n_spikes_other) / n_neighbors_adjusted

    return isolation
