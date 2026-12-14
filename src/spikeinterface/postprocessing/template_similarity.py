import contextlib
import io
import os
import numpy as np
from itertools import chain
import importlib.util
from spikeinterface.core.core_tools import slice_rows, materialize_array
from spikeinterface.core.sortinganalyzer import register_result_extension, AnalyzerExtension
from spikeinterface.core.template_tools import get_dense_templates_array
from spikeinterface.core.sparsity import ChannelSparsity

numba_spec = importlib.util.find_spec("numba")
if numba_spec is not None:
    HAVE_NUMBA = True
else:
    HAVE_NUMBA = False


_default_method_kwargs = {
    "slay_autoencoder": dict(num_channels=8, ms_before=1 / 3, ms_after=1.0, num_epochs=25, seed=None)
}


class ComputeTemplateSimilarity(AnalyzerExtension):
    """Compute similarity between templates with several methods.

    Similarity is defined as 1 - distance(T_1, T_2) for two templates T_1, T_2

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        The SortingAnalyzer object
    method : "cosine" | "l1" | "l2" | "slay_autoencoder", default: "cosine"
        The method to compute the similarity.
        In case of "l1" or "l2", the formula used is:
        - similarity = 1 - norm(T_1 - T_2)/(norm(T_1) + norm(T_2)).
        In case of cosine it is:
        - similarity = 1 - sum(T_1.T_2)/(norm(T_1)norm(T_2)).
        In case of "slay_autoencoder", an autoencoder is trained on the spike waveforms and the similarity is
        computed from the distance between unit centroids in the latent space, scaled by the units' spreads
        and penalized by mismatched amplitude decay across channels, as in SLAy [Koukuntla]_.
        It requires the `slay` and `torch` packages, a sparse analyzer with at least `num_channels` channels
        per unit (e.g. sparsity with `method="closest_channels"`) and the "waveforms" extension.
        `max_lag_ms` and `support` are ignored. The trained autoencoder is stored and reused when units are
        merged or split. Results are stochastic unless `seed` is set in `method_kwargs`.
    max_lag_ms : float, default: 0
        If specified, the best distance for all given lag within max_lag_ms is kept, for every template
    support : "dense" | "union" | "intersection", default: "union"
        Support that should be considered to compute the distances between the templates, given their sparsities.
        Can be either ["dense", "union", "intersection"]
    method_kwargs : dict | None, default: None
        Extra parameters for the method. Only used by "slay_autoencoder":
        - num_channels : int, default: 8. Number of channels around the peak channel in each snippet.
        - ms_before / ms_after : float, default: 1/3 / 1.0. Snippet window around the peak (must fit in the waveforms).
        - num_epochs : int, default: 25. Number of training epochs.
        - seed : int | None, default: None. Torch seed for training.

    Returns
    -------
    similarity: np.array
        The similarity matrix
    """

    extension_name = "template_similarity"
    depend_on = ["templates"]
    need_recording = False
    use_nodepipeline = False
    need_job_kwargs = False
    need_backward_compatibility_on_load = True

    def _handle_backward_compatibility_on_load(self):
        if "max_lag_ms" not in self.params:
            # make compatible analyzer created between february 24 and july 24
            self.params["max_lag_ms"] = 0.0
            self.params["support"] = "union"
        if "method_kwargs" not in self.params:
            self.params["method_kwargs"] = {}

    @classmethod
    def get_required_dependencies(cls, **params):
        if params.get("method") == "slay_autoencoder":
            return ["templates", "waveforms"]
        return ["templates"]

    def _set_params(self, method="cosine", max_lag_ms=0, support="union", method_kwargs=None):
        default_kwargs = _default_method_kwargs.get(method, {})
        method_kwargs = method_kwargs or {}
        unknown = set(method_kwargs) - set(default_kwargs)
        if unknown:
            raise ValueError(f"Unknown method_kwargs {sorted(unknown)} for method '{method}'")
        params = dict(
            method=method, max_lag_ms=max_lag_ms, support=support, method_kwargs={**default_kwargs, **method_kwargs}
        )
        return params

    def _select_units_extension_data(self, unit_ids):
        # filter metrics dataframe
        unit_indices = self.sorting_analyzer.sorting.ids_to_indices(unit_ids)
        new_similarity = slice_rows(self.data["similarity"], unit_indices)
        new_similarity = new_similarity[:, unit_indices]
        new_data = dict(similarity=new_similarity)
        if "autoencoder_state" in self.data:
            new_data["autoencoder_state"] = self.data["autoencoder_state"]
        return new_data

    def _recompute_slay_autoencoder(self, new_sorting_analyzer):
        # embed all units of the new analyzer with the already trained autoencoder (no retraining)
        model_state = materialize_array(self.data["autoencoder_state"])
        similarity, _ = compute_slay_autoencoder_similarity(
            new_sorting_analyzer, model_state=model_state, **self.params["method_kwargs"]
        )
        return dict(similarity=similarity, autoencoder_state=model_state)

    def _merge_extension_data(
        self, merge_unit_groups, new_unit_ids, new_sorting_analyzer, keep_mask=None, verbose=False, **job_kwargs
    ):
        if self.params["method"] == "slay_autoencoder":
            return self._recompute_slay_autoencoder(new_sorting_analyzer)

        num_shifts = int(self.params["max_lag_ms"] * self.sorting_analyzer.sampling_frequency / 1000)
        all_templates_array = get_dense_templates_array(
            new_sorting_analyzer, return_in_uV=self.sorting_analyzer.return_in_uV
        )

        keep = np.isin(new_sorting_analyzer.unit_ids, new_unit_ids)
        new_templates_array = all_templates_array[keep, :, :]
        if new_sorting_analyzer.sparsity is None:
            new_sparsity = None
        else:
            new_sparsity = ChannelSparsity(
                new_sorting_analyzer.sparsity.mask[keep, :], new_unit_ids, new_sorting_analyzer.channel_ids
            )

        # TODO: soft merge template similarity
        new_similarity, _ = compute_similarity_with_templates_array(
            new_templates_array,
            all_templates_array,
            method=self.params["method"],
            num_shifts=num_shifts,
            support=self.params["support"],
            sparsity=new_sparsity,
            other_sparsity=new_sorting_analyzer.sparsity,
        )

        old_similarity = materialize_array(self.data["similarity"])

        all_new_unit_ids = new_sorting_analyzer.unit_ids
        n = all_new_unit_ids.size
        similarity = np.zeros((n, n), dtype=old_similarity.dtype)

        local_mask = ~np.isin(all_new_unit_ids, new_unit_ids)
        sub_units_ids = all_new_unit_ids[local_mask]
        sub_units_inds = np.flatnonzero(local_mask)
        old_units_inds = self.sorting_analyzer.sorting.ids_to_indices(sub_units_ids)

        # copy old similarity
        for old_ind1, unit_ind1 in zip(old_units_inds, sub_units_inds):
            s = old_similarity[old_ind1, old_units_inds]
            similarity[unit_ind1, sub_units_inds] = s
            similarity[sub_units_inds, unit_ind1] = s

        # insert new similarity both way
        for unit_ind, unit_id in enumerate(all_new_unit_ids):
            if unit_id in new_unit_ids:
                new_index = list(new_unit_ids).index(unit_id)
                similarity[unit_ind, :] = new_similarity[new_index, :]
                similarity[:, unit_ind] = new_similarity[new_index, :]

        return dict(similarity=similarity)

    def _split_extension_data(self, split_units, new_unit_ids, new_sorting_analyzer, verbose=False, **job_kwargs):
        if self.params["method"] == "slay_autoencoder":
            return self._recompute_slay_autoencoder(new_sorting_analyzer)

        num_shifts = int(self.params["max_lag_ms"] * self.sorting_analyzer.sampling_frequency / 1000)
        all_templates_array = get_dense_templates_array(
            new_sorting_analyzer, return_in_uV=self.sorting_analyzer.return_in_uV
        )

        new_unit_ids_f = list(chain(*new_unit_ids))
        keep = np.isin(new_sorting_analyzer.unit_ids, new_unit_ids_f)
        new_templates_array = all_templates_array[keep, :, :]
        if new_sorting_analyzer.sparsity is None:
            new_sparsity = None
        else:
            new_sparsity = ChannelSparsity(
                new_sorting_analyzer.sparsity.mask[keep, :], new_unit_ids_f, new_sorting_analyzer.channel_ids
            )

        new_similarity, _ = compute_similarity_with_templates_array(
            new_templates_array,
            all_templates_array,
            method=self.params["method"],
            num_shifts=num_shifts,
            support=self.params["support"],
            sparsity=new_sparsity,
            other_sparsity=new_sorting_analyzer.sparsity,
        )

        old_similarity = self.data["similarity"]

        all_new_unit_ids = new_sorting_analyzer.unit_ids
        n = all_new_unit_ids.size
        similarity = np.zeros((n, n), dtype=old_similarity.dtype)

        local_mask = ~np.isin(all_new_unit_ids, new_unit_ids_f)
        sub_units_ids = all_new_unit_ids[local_mask]
        sub_units_inds = np.flatnonzero(local_mask)
        old_units_inds = self.sorting_analyzer.sorting.ids_to_indices(sub_units_ids)

        # copy old similarity
        for old_ind1, unit_ind1 in zip(old_units_inds, sub_units_inds):
            s = self.data["similarity"][old_ind1, old_units_inds]
            similarity[unit_ind1, sub_units_inds] = s
            similarity[sub_units_inds, unit_ind1] = s

        # insert new similarity both way
        for unit_ind, unit_id in enumerate(all_new_unit_ids):
            if unit_id in new_unit_ids_f:
                new_index = list(new_unit_ids_f).index(unit_id)
                similarity[unit_ind, :] = new_similarity[new_index, :]
                similarity[:, unit_ind] = new_similarity[new_index, :]

        return dict(similarity=similarity)

    def _run(self, verbose=False):
        if self.params["method"] == "slay_autoencoder":
            similarity, model_state = compute_slay_autoencoder_similarity(
                self.sorting_analyzer, verbose=verbose, **self.params["method_kwargs"]
            )
            self.data["similarity"] = similarity
            self.data["autoencoder_state"] = model_state
            return

        num_shifts = int(self.params["max_lag_ms"] * self.sorting_analyzer.sampling_frequency / 1000)
        templates_array = get_dense_templates_array(
            self.sorting_analyzer, return_in_uV=self.sorting_analyzer.return_in_uV
        )
        sparsity = self.sorting_analyzer.sparsity
        similarity, _ = compute_similarity_with_templates_array(
            templates_array,
            templates_array,
            method=self.params["method"],
            num_shifts=num_shifts,
            support=self.params["support"],
            sparsity=sparsity,
            other_sparsity=sparsity,
        )
        self.data["similarity"] = similarity

    def _get_data(self):
        return self.data["similarity"]


# @alessio:  compute_template_similarity() is now one inner SortingAnalyzer only
register_result_extension(ComputeTemplateSimilarity)
compute_template_similarity = ComputeTemplateSimilarity.function_factory()


def compute_slay_autoencoder_similarity(
    sorting_analyzer,
    num_channels=8,
    ms_before=1 / 3,
    ms_after=1.0,
    num_epochs=25,
    seed=None,
    model_state=None,
    verbose=False,
):
    """
    Compute the SLAy autoencoder similarity between units, using the `slay` package.

    If `model_state` is None, a new autoencoder is trained on the spike snippets of `sorting_analyzer`.
    Otherwise, the autoencoder weights are loaded from `model_state` and only used for inference.

    Returns
    -------
    similarity : np.ndarray
        The (num_units, num_units) similarity matrix
    model_state : np.ndarray
        The autoencoder state dict, serialized with `torch.save` as a uint8 array

    References
    ----------
    Based on SLAy [Koukuntla]_, https://github.com/saikoukunt/SLAy
    """
    try:
        import torch
        import slay
        from slay.autoencoder import compute_snippet_size
    except ImportError as e:
        raise ImportError(
            "The 'slay_autoencoder' method requires the `slay` and `torch` packages: `pip install torch slay`"
        ) from e

    if sorting_analyzer.sparsity is None:
        raise ValueError("The 'slay_autoencoder' method requires a sparse SortingAnalyzer")
    min_num_channels = sorting_analyzer.sparsity.mask.sum(axis=1).min()
    if min_num_channels < num_channels:
        raise ValueError(
            f"The 'slay_autoencoder' method needs at least {num_channels} channels per unit in the sparsity, "
            f"but some units have {min_num_channels}. Use sparsity with method='closest_channels', "
            f"num_channels={num_channels}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autoencoder_params = dict(num_channels=num_channels, ms_before=ms_before, ms_after=ms_after)
    num_samples_before, num_samples_after, num_samples, num_channels = compute_snippet_size(
        sorting_analyzer, autoencoder_params
    )
    # slay prints progress bars and losses (tqdm) regardless of its verbose flags
    quiet = contextlib.ExitStack()
    if not verbose:
        devnull = quiet.enter_context(open(os.devnull, "w"))
        quiet.enter_context(contextlib.redirect_stdout(devnull))
        quiet.enter_context(contextlib.redirect_stderr(devnull))
    with quiet:
        model = slay.AE(num_chan=num_channels, num_samples=num_samples).to(device)
        spikes, labels = slay.extract_spike_snippets(
            sorting_analyzer, num_samples_before, num_samples_after, num_samples, num_channels
        )

        if model_state is None:
            if seed is not None:
                torch.manual_seed(seed)
            # slay's stratified train/test split needs >= 2 spikes per unit: train without the others (still embedded below)
            unit_inds, counts = np.unique(labels, return_counts=True)
            train_inds = np.flatnonzero(np.isin(labels, unit_inds[counts >= 2]))
            model, _ = slay.train_autoencoder(
                spikes[torch.as_tensor(train_inds, device=spikes.device)],
                labels[train_inds],
                model,
                num_epochs=num_epochs,
                verbose=verbose,
            )
            buffer = io.BytesIO()
            torch.save(model.state_dict(), buffer)
            model_state = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
        else:
            state_dict = torch.load(io.BytesIO(model_state.tobytes()), map_location=device, weights_only=True)
            model.load_state_dict(state_dict)

        model.eval()
        # centroids on all spikes (not only slay's 80% training split), so that merges/splits match the initial run.
        # spike_dataset must be given: slay's fallback when it is None is broken
        spike_dataset = slay.SpikeDataset(spikes, labels)
        similarity = slay.compute_autoencoder_similarity(
            sorting_analyzer, model, {"num_channels": num_channels}, spike_dataset
        )
    # slay only zeroes [i, j] (not [j, i]) for pairs with zero amplitude on the peak channels: keep the upper triangle
    similarity = np.triu(similarity, 1)
    similarity = similarity + similarity.T
    # slay zeroes the diagonal; set self-similarity to 1 like the other methods
    np.fill_diagonal(similarity, 1)
    return similarity.astype("float32"), model_state


def _compute_similarity_matrix_numpy(
    templates_array, other_templates_array, num_shifts, method, sparsity_mask, other_sparsity_mask, support="union"
):

    num_templates = templates_array.shape[0]
    num_samples = templates_array.shape[1]
    other_num_templates = other_templates_array.shape[0]

    num_shifts_both_sides = 2 * num_shifts + 1
    distances = np.ones((num_shifts_both_sides, num_templates, other_num_templates), dtype=np.float32)
    same_array = np.array_equal(templates_array, other_templates_array)

    # We can use the fact that dist[i,j] at lag t is equal to dist[j,i] at time -t
    # So the matrix can be computed only for negative lags and be transposed

    if same_array:
        # optimisation when array are the same because of symetry in shift
        shift_loop = range(-num_shifts, 1)
    else:
        shift_loop = range(-num_shifts, num_shifts + 1)

    for count, shift in enumerate(shift_loop):
        src_sliced_templates = templates_array[:, num_shifts : num_samples - num_shifts]
        tgt_sliced_templates = other_templates_array[:, num_shifts + shift : num_samples - num_shifts + shift]
        for i in range(num_templates):
            src_template = src_sliced_templates[i]
            local_mask = get_overlapping_mask_for_one_template(i, sparsity_mask, other_sparsity_mask, support=support)
            overlapping_templates = np.flatnonzero(np.sum(local_mask, 1))
            tgt_templates = tgt_sliced_templates[overlapping_templates]
            for gcount, j in enumerate(overlapping_templates):
                if j < i and same_array:
                    continue
                src = src_template[:, local_mask[j]].reshape(1, -1)
                tgt = (tgt_templates[gcount][:, local_mask[j]]).reshape(1, -1)

                if method == "l1":
                    norm_i = np.sum(np.abs(src))
                    norm_j = np.sum(np.abs(tgt))
                    distances[count, i, j] = np.sum(np.abs(src - tgt))
                    distances[count, i, j] /= norm_i + norm_j
                elif method == "l2":
                    norm_i = np.linalg.norm(src, ord=2)
                    norm_j = np.linalg.norm(tgt, ord=2)
                    distances[count, i, j] = np.linalg.norm(src - tgt, ord=2)
                    distances[count, i, j] /= norm_i + norm_j
                elif method == "cosine":
                    norm_i = np.linalg.norm(src, ord=2)
                    norm_j = np.linalg.norm(tgt, ord=2)
                    distances[count, i, j] = np.sum(src * tgt)
                    distances[count, i, j] /= norm_i * norm_j
                    distances[count, i, j] = 1 - distances[count, i, j]

                if same_array:
                    distances[count, j, i] = distances[count, i, j]

        if same_array and shift != 0:
            distances[num_shifts_both_sides - count - 1] = distances[count].T

    return distances


if HAVE_NUMBA:
    from math import sqrt
    from numba import jit, typed, prange

    @jit(nopython=True, parallel=True, fastmath=True, nogil=True)
    def _compute_similarity_matrix_numba(
        templates_array,
        other_templates_array,
        num_shifts,
        method,
        sparsity_mask,
        other_sparsity_mask,
        support="union",
    ):
        num_templates = templates_array.shape[0]
        num_samples = templates_array.shape[1]
        num_channels = templates_array.shape[2]
        other_num_templates = other_templates_array.shape[0]
        num_shifts_both_sides = 2 * num_shifts + 1

        distances = np.ones((num_shifts_both_sides, num_templates, other_num_templates), dtype=np.float32)
        same_array = np.array_equal(templates_array, other_templates_array)

        # We can use the fact that dist[i,j] at lag t is equal to dist[j,i] at time -t
        # So the matrix can be computed only for negative lags and be transposed
        if same_array:
            # optimisation when array are the same because of symetry in shift
            shift_loop = list(range(-num_shifts, 1))
        else:
            shift_loop = list(range(-num_shifts, num_shifts + 1))

        if method == "l1":
            metric = 0
        elif method == "l2":
            metric = 1
        elif method == "cosine":
            metric = 2

        overlapping_i_list = typed.List()
        overlapping_j_list = typed.List()
        active_channels_list = typed.List()

        for src_unit in range(num_templates):
            start = src_unit if same_array else 0
            for tgt_unit in range(start, other_num_templates):
                if support == "intersection":
                    ch = np.where(sparsity_mask[src_unit] & other_sparsity_mask[tgt_unit])[0].astype(np.uint16)

                elif support == "union":
                    connected = False
                    for c in range(num_channels):
                        if sparsity_mask[src_unit, c] and other_sparsity_mask[tgt_unit, c]:
                            connected = True
                            break
                    if not connected:
                        ch = np.empty(0, dtype=np.uint16)
                    else:
                        ch_list = []
                        for c in range(num_channels):
                            if sparsity_mask[src_unit, c] or other_sparsity_mask[tgt_unit, c]:
                                ch_list.append(c)
                        ch = np.array(ch_list, dtype=np.uint16)

                elif support == "dense":
                    ch = np.arange(num_channels, dtype=np.uint16)

                if len(ch) > 0:
                    overlapping_i_list.append(np.int64(src_unit))
                    overlapping_j_list.append(np.int64(tgt_unit))
                    active_channels_list.append(ch)

        for count in range(len(shift_loop)):
            shift = shift_loop[count]

            src_sliced = templates_array[:, num_shifts : num_samples - num_shifts]
            tgt_sliced = other_templates_array[:, num_shifts + shift : num_samples - num_shifts + shift]

            for pair_idx in prange(len(overlapping_j_list)):
                pair_idx_ = np.int64(pair_idx)
                i = overlapping_i_list[pair_idx_]
                j = overlapping_j_list[pair_idx_]
                active_channels = active_channels_list[pair_idx_]

                src_ch = src_sliced[i][:, active_channels]
                tgt_ch = tgt_sliced[j][:, active_channels]

                if metric == 0:
                    # l1
                    norm_i = np.sum(np.abs(src_ch))
                    norm_j = np.sum(np.abs(tgt_ch))
                    dist = np.sum(np.abs(src_ch - tgt_ch))
                    distances[count, i, j] = dist / (norm_i + norm_j)

                elif metric == 1:
                    # l2
                    norm_i = sqrt(np.sum(src_ch**2))
                    norm_j = sqrt(np.sum(tgt_ch**2))
                    dist = sqrt(np.sum((src_ch - tgt_ch) ** 2))
                    distances[count, i, j] = dist / (norm_i + norm_j)

                elif metric == 2:
                    # cosine
                    dot = np.sum(src_ch * tgt_ch)
                    norm_i = sqrt(np.sum(src_ch**2))
                    norm_j = sqrt(np.sum(tgt_ch**2))
                    denom = norm_i * norm_j
                    if denom > 0.0:
                        distances[count, i, j] = 1.0 - dot / denom

                if same_array:
                    distances[count, j, i] = distances[count, i, j]

            if same_array and shift != 0:
                distances[num_shifts_both_sides - count - 1] = distances[count].T

        return distances

    _compute_similarity_matrix = _compute_similarity_matrix_numba
else:
    _compute_similarity_matrix = _compute_similarity_matrix_numpy


def get_overlapping_mask_for_one_template(template_index, sparsity, other_sparsity, support="union") -> np.ndarray:

    if support == "intersection":
        mask = np.logical_and(sparsity[template_index, :], other_sparsity)  # shape (other_num_templates, num_channels)
    elif support == "union":
        connected_mask = np.logical_and(sparsity[template_index, :], other_sparsity)
        not_connected_mask = np.sum(connected_mask, axis=1) == 0
        mask = np.logical_or(sparsity[template_index, :], other_sparsity)  # shape (other_num_templates, num_channels)
        for i in np.flatnonzero(not_connected_mask):
            mask[i] = False
    elif support == "dense":
        mask = np.ones(other_sparsity.shape, dtype=bool)
    return mask


def compute_similarity_with_templates_array(
    templates_array,
    other_templates_array,
    method,
    support="union",
    num_shifts=0,
    sparsity=None,
    other_sparsity=None,
):

    if method == "cosine_similarity":
        method = "cosine"

    all_metrics = ["cosine", "l1", "l2"]

    assert support in ["dense", "union", "intersection"], "support should be either dense, union or intersection"

    if method not in all_metrics:
        raise ValueError(f"compute_template_similarity (method {method}) not exists")

    assert templates_array.shape[1] == other_templates_array.shape[1], (
        "The number of samples in the templates should be the same for both arrays"
    )
    assert templates_array.shape[2] == other_templates_array.shape[2], (
        "The number of channels in the templates should be the same for both arrays"
    )
    # num_templates = templates_array.shape[0]
    num_samples = templates_array.shape[1]
    # num_channels = templates_array.shape[2]
    # other_num_templates = other_templates_array.shape[0]

    if sparsity is not None:
        sparsity_mask = sparsity.mask if isinstance(sparsity, ChannelSparsity) else sparsity
    else:
        sparsity_mask = np.ones((templates_array.shape[0], templates_array.shape[2]), dtype=bool)

    if other_sparsity is not None:
        other_sparsity_mask = other_sparsity.mask if isinstance(other_sparsity, ChannelSparsity) else other_sparsity
    else:
        other_sparsity_mask = np.ones((other_templates_array.shape[0], other_templates_array.shape[2]), dtype=bool)

    assert num_shifts < num_samples, "max_lag is too large"
    distances = _compute_similarity_matrix(
        templates_array, other_templates_array, num_shifts, method, sparsity_mask, other_sparsity_mask, support=support
    )

    lags = np.argmin(distances, axis=0) - num_shifts
    distances = np.min(distances, axis=0)
    similarity = 1 - distances

    return similarity, lags


def compute_template_similarity_by_pair(
    sorting_analyzer_1, sorting_analyzer_2, method="cosine", support="union", num_shifts=0
):
    templates_array_1 = get_dense_templates_array(sorting_analyzer_1, return_in_uV=True)
    templates_array_2 = get_dense_templates_array(sorting_analyzer_2, return_in_uV=True)
    sparsity_1 = sorting_analyzer_1.sparsity
    sparsity_2 = sorting_analyzer_2.sparsity
    similarity, _ = compute_similarity_with_templates_array(
        templates_array_1,
        templates_array_2,
        method=method,
        support=support,
        num_shifts=num_shifts,
        sparsity=sparsity_1,
        other_sparsity=sparsity_2,
    )
    return similarity


def check_equal_template_with_distribution_overlap(
    waveforms0, waveforms1, template0=None, template1=None, num_shift=2, quantile_limit=0.8, return_shift=False
):
    """
    Given 2 waveforms sets, check if they come from the same distribution.

    This is computed with a simple trick:
    It project all waveforms from each cluster on the normed vector going from
    one template to another, if the cluster are well separate enought we should
    have one distribution around 0 and one distribution around .
    If the distribution overlap too much then then come from the same distribution.

    Done by samuel Garcia with an idea of Crhistophe Pouzat.
    This is used internally by tridesclous for auto merge step.

    Can be also used as a distance metrics between 2 clusters.

    waveforms0 and waveforms1 have to be spasifyed outside this function.

    This is done with a combinaison of shift bewteen the 2 cluster to also check
    if cluster are similar with a sample shift.

    Parameters
    ----------
    waveforms0, waveforms1: numpy array
        Shape (num_spikes, num_samples, num_chans)
        num_spikes are not necessarly the same for custer.
    template0 , template1=None or numpy array
        The average of each cluster.
        If None, then computed.
    num_shift: int default: 2
        number of shift on each side to perform.
    quantile_limit: float in [0 1]
        The quantile overlap limit.

    Returns
    -------
    equal: bool
        equal or not
    """

    assert waveforms0.shape[1] == waveforms1.shape[1]
    assert waveforms0.shape[2] == waveforms1.shape[2]

    if template0 is None:
        template0 = np.mean(waveforms0, axis=0)

    if template1 is None:
        template1 = np.mean(waveforms1, axis=0)

    template0_ = template0[num_shift:-num_shift, :]
    width = template0_.shape[0]

    wfs0 = waveforms0[:, num_shift:-num_shift, :].copy()

    equal = False
    final_shift = None
    for shift in range(num_shift * 2 + 1):
        template1_ = template1[shift : width + shift, :]
        vector_0_1 = template1_ - template0_
        vector_0_1 /= np.sum(vector_0_1**2)

        wfs1 = waveforms1[:, shift : width + shift, :].copy()

        scalar_product0 = np.sum((wfs0 - template0_[np.newaxis, :, :]) * vector_0_1[np.newaxis, :, :], axis=(1, 2))
        scalar_product1 = np.sum((wfs1 - template0_[np.newaxis, :, :]) * vector_0_1[np.newaxis, :, :], axis=(1, 2))

        l0 = np.quantile(scalar_product0, quantile_limit)
        l1 = np.quantile(scalar_product1, 1 - quantile_limit)

        equal = l0 >= l1

        if equal:
            final_shift = shift - num_shift
            break

    if return_shift:
        return equal, final_shift
    else:
        return equal
