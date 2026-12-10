"""Classes and functions for computing multiple quality metrics."""

import warnings

import numpy as np

from spikeinterface.core.sortinganalyzer import register_result_extension
from spikeinterface.core.analyzer_extension_core import BaseMetricExtension
from spikeinterface.core.sorting_tools import cast_periods_to_unit_period_dtype

from .misc_metrics import misc_metrics_list
from .pca_metrics import pca_metrics_list


class ComputeQualityMetrics(BaseMetricExtension):
    """
    Compute quality metrics on a `sorting_analyzer`.

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        A SortingAnalyzer object.
    metric_names : list or None
        List of quality metrics to compute.
    metric_params : dict of dicts or None
        Dictionary with parameters for quality metrics calculation.
        Default parameters can be obtained with: `si.qualitymetrics.get_default_quality_metrics_params()`
    skip_pc_metrics : bool, default: False
        If True, PC metrics computation is skipped.
    delete_existing_metrics : bool, default: False
        If True, any quality metrics attached to the `sorting_analyzer` are deleted. If False, any metrics which were previously calculated but are not included in `metric_names` are kept.
    seed : None
        Deprecated, has no effect, and will be removed in version 0.108.0. Metrics that draw random numbers take
        their own `seed` in `metric_params`. If the user does not provide one, they pick their own and save it in `metric_params`.

    Returns
    -------
    metrics: pandas.DataFrame
        Data frame with the computed metrics.

    Notes
    -----
    principal_components are loaded automatically if already computed.
    """

    extension_name = "quality_metrics"
    depend_on = []
    need_recording = False
    use_nodepipeline = False
    need_job_kwargs = True
    need_backward_compatibility_on_load = True
    metric_list = misc_metrics_list + pca_metrics_list

    @classmethod
    def get_required_dependencies(cls, **params):
        if params.get("use_valid_periods", False):
            return ["valid_unit_periods"]
        else:
            return []

    def _handle_backward_compatibility_on_load(self):
        # For backwards compatibility - this renames qm_params as metric_params
        if (qm_params := self.params.get("qm_params")) is not None:
            self.params["metric_params"] = qm_params
            del self.params["qm_params"]

        # handle metric names and parameters change: isolation_distance/l_ratio merged into mahalanobis
        isolation_distance_legacy_params = self.params["metric_params"].pop("isolation_distance", None)
        l_ratio_legacy_params = self.params["metric_params"].pop("l_ratio", None)
        if "mahalanobis" not in self.params["metric_params"]:
            if isolation_distance_legacy_params is not None and l_ratio_legacy_params is not None:
                if isolation_distance_legacy_params != l_ratio_legacy_params:
                    warnings.warn(
                        "Legacy isolation_distance and l_ratio parameters do not match. "
                        "Using isolation_distance parameters for mahalanobis and discarding l_ratio parameters.",
                        stacklevel=2,
                    )
                self.params["metric_params"]["mahalanobis"] = isolation_distance_legacy_params
            elif isolation_distance_legacy_params is not None:
                self.params["metric_params"]["mahalanobis"] = isolation_distance_legacy_params
            elif l_ratio_legacy_params is not None:
                self.params["metric_params"]["mahalanobis"] = l_ratio_legacy_params

        if "isolation_distance" in self.params["metric_names"]:
            self.params["metric_names"].remove("isolation_distance")
            if "mahalanobis" not in self.params["metric_names"]:
                self.params["metric_names"].append("mahalanobis")
        if "l_ratio" in self.params["metric_names"]:
            self.params["metric_names"].remove("l_ratio")
            if "mahalanobis" not in self.params["metric_names"]:
                self.params["metric_names"].append("mahalanobis")

        # handle metric names and parameters change: nn_isolation/nn_noise_overlap merged into nn_advanced
        nn_legacy_params = {
            name: self.params["metric_params"].pop(name, None) for name in ("nn_isolation", "nn_noise_overlap")
        }
        nn_computed = [name for name in nn_legacy_params if name in self.params["metric_names"]]
        if "nn_advanced" not in self.params["metric_params"]:
            # take the parameters of the legacy metrics that were computed, nn_isolation first
            sources = nn_computed if len(nn_computed) > 0 else list(nn_legacy_params)
            candidates = [nn_legacy_params[name] for name in sources if nn_legacy_params[name] is not None]
            if len(nn_computed) == 2 and len(candidates) == 2 and candidates[0] != candidates[1]:
                warnings.warn(
                    "Legacy nn_isolation and nn_noise_overlap parameters do not match. nn_advanced takes the "
                    "nn_isolation parameters; nn_noise_overlap values recomputed later (e.g. after merging units) "
                    "will use them too.",
                    stacklevel=2,
                )
            if len(candidates) > 0:
                self.params["metric_params"]["nn_advanced"] = candidates[0]
        for name in nn_computed:
            self.params["metric_names"].remove(name)
        if len(nn_computed) > 0 and "nn_advanced" not in self.params["metric_names"]:
            self.params["metric_names"].append("nn_advanced")

        # handle removal of peak_sign from metrics module
        if "amplitude_cutoff" in self.params["metric_names"]:
            if "peak_sign" in self.params["metric_params"]["amplitude_cutoff"]:
                del self.params["metric_params"]["amplitude_cutoff"]["peak_sign"]

        if "amplitude_median" in self.params["metric_names"]:
            if "peak_sign" in self.params["metric_params"]["amplitude_median"]:
                del self.params["metric_params"]["amplitude_median"]["peak_sign"]

        if "snr" in self.params["metric_names"]:
            if "peak_mode" in self.params["metric_params"]["snr"]:
                self.params["metric_params"]["snr"]["method"] = self.params["metric_params"]["snr"]["peak_mode"]
                del self.params["metric_params"]["snr"]["peak_mode"]
            if "peak_sign" in self.params["metric_params"]["snr"]:
                del self.params["metric_params"]["snr"]["peak_sign"]

        metrics_which_used_to_have_peak_sign = ["sd_ratio", "nn_isolation", "nn_noise_overlap", "nn_advanced"]
        for metric_name in metrics_which_used_to_have_peak_sign:
            if metric_name in self.params["metric_params"]:
                if "peak_sign" in self.params["metric_params"][metric_name]:
                    del self.params["metric_params"][metric_name]["peak_sign"]

        if "peak_sign" in self.params:
            del self.params["peak_sign"]

        # The extension-level seed is deprecated. Up to 0.103 it seeded only nn_isolation and nn_noise_overlap,
        # so it is passed on to nn_advanced when those were computed. From 0.104 no metric read it, so it is dropped.
        extension_seed = self.params.pop("seed", None)
        if extension_seed is not None and len(nn_computed) > 0:
            self.params["metric_params"].setdefault("nn_advanced", {})["seed"] = extension_seed

    def _set_params(
        self,
        metric_names: list[str] | None = None,
        metric_params: dict | None = None,
        delete_existing_metrics: bool = False,
        metrics_to_compute: list[str] | None = None,
        use_valid_periods=False,
        periods=None,
        # common extension kwargs
        seed=None,
        skip_pc_metrics=False,
    ):
        if metric_names is None:
            metric_names = [m.metric_name for m in self.metric_list]
            # if PC is available, PC metrics are automatically added to the list
            if "nn_advanced" in metric_names:
                # remove nn_advanced because too slow
                metric_names.remove("nn_advanced")
        if skip_pc_metrics:
            pc_metric_names = [m.metric_name for m in pca_metrics_list]
            metric_names = [m for m in metric_names if m not in pc_metric_names]

        if seed is not None:
            warnings.warn(
                "`seed` is deprecated, has no effect, and will be removed in 0.108.0. Give a metric its own seed in "
                "`metric_params`, e.g. `metric_params={'nn_advanced': {'seed': 0}}`.",
                FutureWarning,
                stacklevel=2,
            )

        if use_valid_periods:
            valid_periods = self.sorting_analyzer.get_extension("valid_unit_periods").get_data(outputs="numpy")
            if periods is not None:
                provided_periods = cast_periods_to_unit_period_dtype(np.asarray(periods))
                if not np.array_equal(valid_periods, provided_periods):
                    raise ValueError("Provided periods do not match valid periods from the sorting analyzer.")
            periods = valid_periods

        return super()._set_params(
            metric_names=metric_names,
            metric_params=metric_params,
            delete_existing_metrics=delete_existing_metrics,
            metrics_to_compute=metrics_to_compute,
            use_valid_periods=use_valid_periods,
            periods=periods,
            skip_pc_metrics=skip_pc_metrics,
        )

    def _prepare_data(self, sorting_analyzer, unit_ids=None):
        """Prepare shared data for quality metrics computation."""
        # Pre-compute shared PCA data
        from spikeinterface.metrics.spiketrain.metrics import compute_num_spikes, compute_firing_rates

        tmp_data = {}

        # Check if any PCA metrics are requested
        pca_metric_names = [m.metric_name for m in pca_metrics_list]
        requested_pca_metrics = [m for m in self.params["metric_names"] if m in pca_metric_names]

        if not requested_pca_metrics:
            return tmp_data

        # Check if PCA extension is available
        pca_ext = sorting_analyzer.get_extension("principal_components")
        if pca_ext is None:
            return tmp_data

        target_unit_ids = sorting_analyzer.unit_ids if unit_ids is None else unit_ids
        context_unit_ids = sorting_analyzer.unit_ids

        # Unit-level PCA metrics require neighboring units as comparison data, even when
        # only a subset of metric rows is being recomputed after a merge or split.
        dense_projections, spike_unit_indices = pca_ext.get_some_projections(
            channel_ids=None, unit_ids=context_unit_ids
        )
        all_labels = sorting_analyzer.sorting.unit_ids[spike_unit_indices]

        # Get extremum channels for neighbor selection in sparse mode

        main_channels = sorting_analyzer.get_main_channels(outputs="id", with_dict=True)

        # Pre-compute spike counts and firing rates if advanced NN metrics are requested
        advanced_nn_metrics = ["nn_advanced"]  # Our grouped advanced NN metric
        if any(m in advanced_nn_metrics for m in requested_pca_metrics):
            tmp_data["n_spikes_all_units"] = compute_num_spikes(sorting_analyzer, unit_ids=context_unit_ids)
            tmp_data["fr_all_units"] = compute_firing_rates(sorting_analyzer, unit_ids=context_unit_ids)

        # Pre-compute per-unit PCA data and neighbor information
        pca_data_per_unit = {}
        for unit_id in target_unit_ids:
            # Determine neighbor units based on sparsity
            if sorting_analyzer.is_sparse():
                neighbor_channel_ids = sorting_analyzer.sparsity.unit_id_to_channel_ids[unit_id]
                neighbor_unit_ids = [
                    other_unit for other_unit in context_unit_ids if main_channels[other_unit] in neighbor_channel_ids
                ]
                neighbor_channel_indices = sorting_analyzer.channel_ids_to_indices(neighbor_channel_ids)
            else:
                neighbor_channel_ids = sorting_analyzer.channel_ids
                neighbor_unit_ids = context_unit_ids
                neighbor_channel_indices = sorting_analyzer.channel_ids_to_indices(neighbor_channel_ids)

            # Filter projections to neighbor units
            labels = all_labels[np.isin(all_labels, neighbor_unit_ids)]
            if pca_ext.params["mode"] == "concatenated":
                pcs = dense_projections[np.isin(all_labels, neighbor_unit_ids)]
            else:
                pcs = dense_projections[np.isin(all_labels, neighbor_unit_ids)][:, :, neighbor_channel_indices]
            pcs_flat = pcs.reshape(pcs.shape[0], -1)

            pca_data_per_unit[unit_id] = {
                "pcs_flat": pcs_flat,
                "labels": labels,
                "neighbor_unit_ids": neighbor_unit_ids,
                "neighbor_channel_ids": neighbor_channel_ids,
                "neighbor_channel_indices": neighbor_channel_indices,
            }

        tmp_data["pca_data_per_unit"] = pca_data_per_unit

        return tmp_data


register_result_extension(ComputeQualityMetrics)
compute_quality_metrics = ComputeQualityMetrics.function_factory()


def get_quality_metric_list():
    """
    Return a list of the available quality metrics.
    """

    return [m.metric_name for m in ComputeQualityMetrics.metric_list]


def get_quality_pca_metric_list():
    """
    Return a list of the available quality PCA metrics.
    """

    return [m.metric_name for m in pca_metrics_list]


def get_default_quality_metrics_params(metric_names=None):
    """
    Return default dictionary of quality metrics parameters.

    Returns
    -------
    dict
        Default qm parameters with metric name as key and parameter dictionary as values.
    """
    default_params = ComputeQualityMetrics.get_default_metric_params()
    if metric_names is None:
        return default_params
    else:
        metric_names = list(set(metric_names) & set(default_params.keys()))
        metric_params = {m: default_params[m] for m in metric_names}
        return metric_params
