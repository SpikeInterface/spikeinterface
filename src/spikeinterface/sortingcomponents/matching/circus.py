"""Sorting components: template matching."""

import numpy as np
import importlib.util

from .base import BaseTemplateMatching


spike_dtype = [
    ("sample_index", "int64"),
    ("channel_index", "int64"),
    ("cluster_index", "int64"),
    ("amplitude", "float64"),
    ("segment_index", "int64"),
]

torch_spec = importlib.util.find_spec("torch")
if torch_spec is not None:
    torch_nn_functional_spec = importlib.util.find_spec("torch.nn")
    if torch_nn_functional_spec is not None:
        HAVE_TORCH = True
        import torch
        from torch.nn.functional import conv1d
    else:
        HAVE_TORCH = False
else:
    HAVE_TORCH = False


def compress_templates(
    templates_array, approx_rank, remove_mean=False, return_new_templates=True
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Compress templates using singular value decomposition.

    Parameters
    ----------
    templates_array : ndarray (num_templates, num_samples, num_channels)
        Spike template waveforms.
    approx_rank : int
        Rank of the compressed template matrices.

    Returns
    -------
    compressed_templates : (ndarray, ndarray, ndarray)
        Templates compressed by singular value decomposition into temporal, singular, and spatial components.
    """
    if remove_mean:
        templates_array -= templates_array.mean(axis=(1, 2))[:, None, None]

    num_templates, num_samples, num_channels = templates_array.shape
    temporal = np.zeros((num_templates, num_samples, approx_rank), dtype=np.float32)
    spatial = np.zeros((num_templates, approx_rank, num_channels), dtype=np.float32)
    singular = np.zeros((num_templates, approx_rank), dtype=np.float32)

    for i in range(num_templates):
        i_temporal, i_singular, i_spatial = np.linalg.svd(templates_array[i], full_matrices=False)
        temporal[i, :, : min(approx_rank, num_channels)] = i_temporal[:, :approx_rank]
        spatial[i, : min(approx_rank, num_channels), :] = i_spatial[:approx_rank, :]
        singular[i, : min(approx_rank, num_channels)] = i_singular[:approx_rank]

    if return_new_templates:
        templates_array = np.matmul(temporal * singular[:, np.newaxis, :], spatial)
    else:
        templates_array = None

    return temporal, singular, spatial, templates_array


def compute_overlaps(templates, num_samples, num_channels, sparsities):
    from scipy.sparse import hstack, csr_matrix

    num_templates = len(templates)

    dense_templates = np.zeros((num_templates, num_samples, num_channels), dtype=np.float32)
    for i in range(num_templates):
        dense_templates[i, :, sparsities[i]] = templates[i].T

    size = 2 * num_samples - 1

    all_delays = list(range(0, num_samples + 1))

    overlaps = {}

    for delay in all_delays:
        source = dense_templates[:, :delay, :].reshape(num_templates, -1)
        target = dense_templates[:, num_samples - delay :, :].reshape(num_templates, -1)

        overlaps[delay] = csr_matrix(source.dot(target.T))

        if delay < num_samples:
            overlaps[size - delay + 1] = overlaps[delay].T.tocsr()

    new_overlaps = []

    for i in range(num_templates):
        data = [overlaps[j][i, :].T for j in range(size)]
        data = hstack(data)
        new_overlaps += [data]

    return new_overlaps


class CircusOMPPeeler(BaseTemplateMatching):
    """
    Orthogonal Matching Pursuit inspired from Spyking Circus sorter

    https://elifesciences.org/articles/34518

    This is an Orthogonal Template Matching algorithm. For speed and
    memory optimization, templates are automatically sparsified. Signal
    is convolved with the templates, and as long as some scalar products
    are higher than a given threshold, we use a Cholesky decomposition
    to compute the optimal amplitudes needed to reconstruct the signal.
    With a vicinity, each selection only re-fits the nearby selected
    templates to the residual, as in LocOMP (Mailhé et al., ICASSP 2009,
    https://hal.science/hal-00461092).

    IMPORTANT NOTE: small chunks are more efficient for such Peeler,
    consider using 100ms chunk
    """

    name = "circus-omp"
    need_noise_levels = False
    params_doc = """
        amplitude : tuple
            (Minimal, Maximal) amplitudes allowed for every template
        max_failures : int
            Stopping criteria of the OMP algorithm, as number of retry while updating amplitudes
        rank : int, default: 5
            Number of components used internally by the SVD
        vicinity : int, default: 2
            Size of the window around a spike, in template widths. A pass selects at most one spike per
            window, and each selection re-fits the spikes already selected in its window that share a
            channel with it. With 0, each selection re-fits all spikes selected so far
        ignore_inds : list
            List of template indices to ignore during the matching
        precomputed : dict | None
            If not None, a dict with precomputed values for the templates
        engine : string in ["numpy", "torch", "auto"]. Default "auto"
            The engine to use for the convolutions
        torch_device : string in ["cpu", "cuda", None]. Default "cpu"
            Controls torch device if the torch engine is selected
        shared_memory : bool, default True
            If True, the overlaps are stored in shared memory, which is more efficient when
            using numerous cores
        """

    _more_output_keys = [
        "norms",
        "temporal",
        "spatial",
        "singular",
        "units_overlaps",
        "unit_overlaps_indices",
        "normed_templates",
        "overlaps",
    ]

    def __init__(
        self,
        recording,
        templates,
        return_output=True,
        amplitudes=[0.6, np.inf],
        stop_criteria="max_failures",
        max_failures=5,
        omp_min_sps=0.1,
        relative_error=5e-5,
        rank=5,
        ignore_inds=[],
        vicinity=2,
        precomputed=None,
        engine="numpy",
        shared_memory=True,
        torch_device="cpu",
    ):

        BaseTemplateMatching.__init__(self, recording, templates, return_output=return_output)

        self.num_channels = recording.get_num_channels()
        self.num_samples = templates.num_samples
        self.nbefore = templates.nbefore
        self.nafter = templates.nafter
        self.shared_memory = shared_memory
        self.sampling_frequency = recording.get_sampling_frequency()
        self.vicinity = vicinity * self.num_samples
        assert engine in ["numpy", "torch", "auto"], "engine should be numpy, torch or auto"
        if engine == "auto":
            if HAVE_TORCH:
                self.engine = "torch"
            else:
                self.engine = "numpy"
        else:
            if engine == "torch":
                assert HAVE_TORCH, "please install torch to use the torch engine"
            self.engine = engine

        assert torch_device in ["cuda", "cpu", None]
        self.torch_device = torch_device

        self.amplitudes = amplitudes
        self.stop_criteria = stop_criteria
        self.max_failures = max_failures
        self.omp_min_sps = omp_min_sps
        self.relative_error = relative_error
        self.rank = rank

        self.num_templates = len(templates.unit_ids)

        if precomputed is None:
            self._prepare_templates()
        else:
            for key in self._more_output_keys:
                assert precomputed[key] is not None, "If templates are provided, %d should also be there" % key
                setattr(self, key, precomputed[key])

        if self.shared_memory:
            self.max_overlaps = max([len(o) for o in self.overlaps])
            num_samples = len(self.overlaps[0][0])
            from spikeinterface.core.core_tools import make_shared_array

            arr, shm = make_shared_array((self.num_templates, self.max_overlaps, num_samples), dtype=np.float32)
            for i in range(self.num_templates):
                n_overlaps = len(self.unit_overlaps_indices[i])
                arr[i, :n_overlaps] = self.overlaps[i]
            self.overlaps = arr
            self.shm = shm

        self.ignore_inds = np.array(ignore_inds)

        # the row of template j in the overlaps of template i, -1 when they share no channel
        self.unit_overlaps_tables = np.full((self.num_templates, self.num_templates), -1)
        for i in range(self.num_templates):
            self.unit_overlaps_tables[i, self.unit_overlaps_indices[i]] = np.arange(len(self.unit_overlaps_indices[i]))

        self.margin = 2 * self.num_samples
        self.is_pushed = False

    def _prepare_templates(self):

        assert self.stop_criteria in ["max_failures", "omp_min_sps", "relative_error"]

        if self.templates.sparsity is None:
            sparsity = np.ones((self.num_templates, self.num_channels), dtype=bool)
        else:
            sparsity = self.templates.sparsity.mask

        # units_overlaps = np.sum(np.logical_and(sparsity[:, np.newaxis, :], sparsity[np.newaxis, :, :]), axis=2)
        self.unit_overlaps_indices = {}
        self.units_overlaps = {}
        for i in range(self.num_templates):
            self.units_overlaps[i] = np.sum(np.logical_and(sparsity[i, :], sparsity), axis=1) > 0
            self.unit_overlaps_indices[i] = np.flatnonzero(self.units_overlaps[i])

        templates_array = self.templates.get_dense_templates().copy()
        # Then we keep only the strongest components
        self.temporal, self.singular, self.spatial, templates_array = compress_templates(templates_array, self.rank)

        self.normed_templates = np.zeros(templates_array.shape, dtype=np.float32)
        self.norms = np.zeros(self.num_templates, dtype=np.float32)

        # And get the norms, saving compressed templates for CC matrix
        for count in range(self.num_templates):
            template = templates_array[count][:, sparsity[count]]
            self.norms[count] = np.linalg.norm(template)
            self.normed_templates[count][:, sparsity[count]] = template / self.norms[count]

        self.temporal /= self.norms[:, np.newaxis, np.newaxis]
        self.temporal = np.flip(self.temporal, axis=1)

        self.overlaps = []
        self.max_similarity = np.zeros((self.num_templates, self.num_templates), dtype=np.float32)
        for i in range(self.num_templates):
            num_overlaps = np.sum(self.units_overlaps[i])
            overlapping_units = np.flatnonzero(self.units_overlaps[i])

            # Reconstruct unit template from SVD Matrices
            data = self.temporal[i] * self.singular[i][np.newaxis, :]
            template_i = np.matmul(data, self.spatial[i, :, :])
            template_i = np.flipud(template_i)

            unit_overlaps = np.zeros([num_overlaps, 2 * self.num_samples - 1], dtype=np.float32)

            for count, j in enumerate(overlapping_units):
                overlapped_channels = sparsity[j]
                visible_i = template_i[:, overlapped_channels]

                spatial_filters = self.spatial[j, :, overlapped_channels]
                spatially_filtered_template = np.matmul(visible_i, spatial_filters)
                visible_i = spatially_filtered_template * self.singular[j]

                for rank in range(visible_i.shape[1]):
                    unit_overlaps[count, :] += np.convolve(visible_i[:, rank], self.temporal[j][:, rank], mode="full")

                self.max_similarity[i, j] = np.max(unit_overlaps[count])

            self.overlaps.append(unit_overlaps)

        if self.amplitudes is None:
            distances = np.sort(self.max_similarity, axis=1)[:, ::-1]
            distances = 1 - distances[:, 1] / 2
            self.amplitudes = np.zeros((self.num_templates, 2))
            self.amplitudes[:, 0] = distances
            self.amplitudes[:, 1] = np.inf

        self.spatial = np.moveaxis(self.spatial, [0, 1, 2], [1, 0, 2])
        self.temporal = np.moveaxis(self.temporal, [0, 1, 2], [1, 2, 0])
        self.singular = self.singular.T[:, :, np.newaxis]

    def _push_to_torch(self):
        if self.engine == "torch":
            self.spatial = torch.as_tensor(self.spatial, device=self.torch_device)
            self.singular = torch.as_tensor(self.singular, device=self.torch_device)
            self.temporal = torch.as_tensor(self.temporal.copy(), device=self.torch_device).swapaxes(0, 1)
            self.temporal = torch.flip(self.temporal, (2,))
        self.is_pushed = True

    def get_extra_outputs(self):
        output = {}
        for key in self._more_output_keys:
            if key == "overlaps" and self.shared_memory:
                output[key] = self.overlaps.copy()
            else:
                output[key] = getattr(self, key)
        return output

    def get_margin(self):
        return self.margin

    def _get_gram(self, selection):
        """Gram matrix of the normalized templates (template, peak) in selection, from the overlaps."""
        templates, peaks = selection
        delta_t = peaks[np.newaxis, :] - peaks[:, np.newaxis]
        rows = self.unit_overlaps_tables[templates[:, np.newaxis], templates[np.newaxis, :]]
        i, j = np.nonzero((rows >= 0) & (np.abs(delta_t) < self.num_samples))
        lags = self.num_samples - 1 + delta_t[i, j]
        gram = np.zeros(delta_t.shape)
        if self.shared_memory:
            gram[i, j] = self.overlaps[templates[i], rows[i, j], lags]
        else:
            gram[i, j] = [self.overlaps[t][r, lag] for t, r, lag in zip(templates[i], rows[i, j], lags)]
        # the overlaps of i with j and of j with i agree up to rounding
        return (gram + gram.T) / 2

    def compute_matching(self, traces, start_frame, end_frame, segment_index):
        from scipy.linalg import get_lapack_funcs, get_blas_funcs, solve_triangular, cho_factor, cho_solve
        from scipy import ndimage

        if not self.is_pushed:
            self._push_to_torch()

        (potrs,) = get_lapack_funcs(("potrs",), dtype=np.float32)
        (nrm2,) = get_blas_funcs(("nrm2",), dtype=np.float32)

        omp_tol = np.finfo(np.float32).eps
        neighbor_window = self.num_samples - 1

        if isinstance(self.amplitudes, list):
            min_amplitude, max_amplitude = self.amplitudes
        else:
            min_amplitude, max_amplitude = self.amplitudes[:, 0], self.amplitudes[:, 1]
            min_amplitude = min_amplitude[:, np.newaxis]
            max_amplitude = max_amplitude[:, np.newaxis]

        if self.engine == "torch":
            blank = np.zeros((neighbor_window, self.num_channels), dtype=np.float32)
            traces = np.vstack((blank, traces, blank))
            num_timesteps = traces.shape[0]
            torch_traces = torch.as_tensor(traces.T[np.newaxis, :, :], device=self.torch_device)
            num_templates, num_channels = self.temporal.shape[0], self.temporal.shape[1]
            spatially_filtered_data = torch.matmul(self.spatial, torch_traces)
            scaled_filtered_data = (spatially_filtered_data * self.singular).swapaxes(0, 1)
            scaled_filtered_data_ = scaled_filtered_data.reshape(1, num_templates * num_channels, num_timesteps)
            scalar_products = conv1d(scaled_filtered_data_, self.temporal, groups=num_templates, padding="valid")
            scalar_products = scalar_products.cpu().numpy()[0, :, self.num_samples - 1 : -neighbor_window]
        else:
            num_timesteps = traces.shape[0]
            num_peaks = num_timesteps - neighbor_window
            conv_shape = (self.num_templates, num_peaks)
            scalar_products = np.zeros(conv_shape, dtype=np.float32)
            # Filter using overlap-and-add convolution
            spatially_filtered_data = np.matmul(self.spatial, traces.T[np.newaxis, :, :])
            scaled_filtered_data = spatially_filtered_data * self.singular
            from scipy.signal import oaconvolve

            objective_by_rank = oaconvolve(scaled_filtered_data, self.temporal, axes=2, mode="valid")
            scalar_products += np.sum(objective_by_rank, axis=0)

        num_peaks = scalar_products.shape[1]

        # Filter using overlap-and-add convolution
        if len(self.ignore_inds) > 0:
            scalar_products[self.ignore_inds] = -np.inf
            not_ignored = ~np.isin(np.arange(self.num_templates), self.ignore_inds)

        num_spikes = 0

        spikes = np.empty(scalar_products.size, dtype=spike_dtype)

        all_selections = np.empty((2, scalar_products.size), dtype=np.int32)
        final_amplitudes = np.zeros(scalar_products.shape, dtype=np.float32)
        num_selection = 0
        selection = all_selections[:, :0]  # empty until the first peak is picked

        if self.vicinity == 0:
            M = np.zeros((self.num_templates, self.num_templates), dtype=np.float32)
            full_sps = scalar_products.copy()
        else:
            is_selected = np.zeros(scalar_products.shape, dtype=bool)

        if self.stop_criteria == "omp_min_sps":
            stop_criteria = self.omp_min_sps * np.maximum(self.norms, np.sqrt(self.num_channels * self.num_samples))
        elif self.stop_criteria == "max_failures":
            num_valids = 0
            nb_failures = self.max_failures
        elif self.stop_criteria == "relative_error":
            if len(self.ignore_inds) > 0:
                new_error = np.linalg.norm(scalar_products[not_ignored])
            else:
                new_error = np.linalg.norm(scalar_products)
            delta_error = np.inf

        do_loop = True

        while do_loop:
            best_cluster_inds = np.argmax(scalar_products, axis=0, keepdims=True)
            products = np.take_along_axis(scalar_products, best_cluster_inds, axis=0)

            result = ndimage.maximum_filter(products[0], size=self.vicinity, mode="constant", cval=0)
            cond_1 = products[0] / self.norms[best_cluster_inds[0]] > 0.25
            cond_2 = np.abs(products[0] - result) < 1e-9
            peak_indices = np.flatnonzero(cond_1 * cond_2)

            if len(peak_indices) == 0:
                break

            for peak_index in peak_indices:
                best_cluster_ind = best_cluster_inds[0, peak_index]

                if self.vicinity > 0:
                    # LocOMP: a template is selected at most once at a given time, and each selection re-fits the
                    # selected templates in its vicinity that share a channel with it to the current residual
                    if not is_selected[best_cluster_ind, peak_index]:
                        is_selected[best_cluster_ind, peak_index] = True
                        all_selections[:, num_selection] = [best_cluster_ind, peak_index]
                        num_selection += 1

                    selection = all_selections[:, :num_selection]
                    nearby = np.flatnonzero(np.abs(selection[1] - peak_index) < self.vicinity)
                    nearby = nearby[self.units_overlaps[best_cluster_ind][selection[0, nearby]]]
                    sub_selection = selection[:, nearby]

                    gram = self._get_gram(sub_selection)
                    residual_sps = scalar_products[sub_selection[0], sub_selection[1]].astype(np.float64)
                    try:
                        factor = cho_factor(gram, lower=True, check_finite=False)
                        coefficients = cho_solve(factor, residual_sps, check_finite=False)
                    except np.linalg.LinAlgError:  # linearly dependent templates
                        coefficients = np.linalg.lstsq(gram, residual_sps, rcond=None)[0]

                    diff_amplitudes = (coefficients / self.norms[sub_selection[0]]).astype(np.float32)
                    final_amplitudes[sub_selection[0], sub_selection[1]] += diff_amplitudes
                else:
                    if num_selection > 0:
                        delta_t = selection[1] - peak_index
                        idx = np.flatnonzero((delta_t < self.num_samples) & (delta_t > -self.num_samples))
                        myline = neighbor_window + delta_t[idx]
                        myindices = selection[0, idx]

                        if self.shared_memory:
                            n_overlaps = len(self.unit_overlaps_indices[best_cluster_ind])
                            local_overlaps = self.overlaps[best_cluster_ind, :n_overlaps]
                        else:
                            local_overlaps = self.overlaps[best_cluster_ind]

                        overlapping_templates = self.unit_overlaps_indices[best_cluster_ind]
                        table = self.unit_overlaps_tables[best_cluster_ind]

                        if num_selection == M.shape[0]:
                            Z = np.zeros((2 * num_selection, 2 * num_selection), dtype=np.float32)
                            Z[:num_selection, :num_selection] = M
                            M = Z

                        mask = np.isin(myindices, overlapping_templates)
                        a, b = myindices[mask], myline[mask]
                        M[num_selection, idx[mask]] = local_overlaps[table[a], b]

                        solve_triangular(
                            M[:num_selection, :num_selection],
                            M[num_selection, :num_selection],
                            trans=0,
                            lower=1,
                            overwrite_b=True,
                            check_finite=False,
                        )

                        v = nrm2(M[num_selection, :num_selection]) ** 2
                        Lkk = 1 - v
                        if Lkk <= omp_tol:  # selected atoms are dependent
                            break
                        M[num_selection, num_selection] = np.sqrt(Lkk)
                    else:
                        M[0, 0] = 1

                    all_selections[:, num_selection] = [best_cluster_ind, peak_index]
                    num_selection += 1

                    selection = all_selections[:, :num_selection]
                    res_sps = full_sps[selection[0], selection[1]]
                    new_amplitudes, _ = potrs(M[:num_selection, :num_selection], res_sps, lower=True, overwrite_b=False)
                    sub_selection = selection
                    new_amplitudes /= self.norms[sub_selection[0]]

                    diff_amplitudes = new_amplitudes - final_amplitudes[sub_selection[0], sub_selection[1]]
                    final_amplitudes[sub_selection[0], sub_selection[1]] = new_amplitudes

                modified = np.flatnonzero(np.abs(diff_amplitudes) > omp_tol)

                for i in modified:
                    tmp_best, tmp_peak = sub_selection[:, i].tolist()
                    diff_amp = diff_amplitudes[i] * self.norms[tmp_best]
                    if self.shared_memory:
                        n_overlaps = len(self.unit_overlaps_indices[tmp_best])
                        local_overlaps = self.overlaps[tmp_best, :n_overlaps]
                    else:
                        local_overlaps = self.overlaps[tmp_best]
                    overlapping_templates = self.unit_overlaps_indices[tmp_best]
                    tmp = tmp_peak - neighbor_window
                    idx = [max(0, tmp), min(num_peaks, tmp_peak + self.num_samples)]
                    tdx = [idx[0] - tmp, idx[1] - tmp]
                    to_add = diff_amp * local_overlaps[:, tdx[0] : tdx[1]]
                    scalar_products[overlapping_templates, idx[0] : idx[1]] -= to_add

            # We stop when updates do not modify the chosen spikes anymore
            if self.stop_criteria == "omp_min_sps":
                is_valid = scalar_products > stop_criteria[:, np.newaxis]
                do_loop = np.any(is_valid)
            elif self.stop_criteria == "max_failures":
                is_valid = (final_amplitudes > min_amplitude) * (final_amplitudes < max_amplitude)
                new_num_valids = np.sum(is_valid)
                if (new_num_valids - num_valids) > 0:
                    nb_failures = self.max_failures
                else:
                    nb_failures -= 1
                num_valids = new_num_valids
                do_loop = nb_failures > 0
            elif self.stop_criteria == "relative_error":
                previous_error = new_error
                if len(self.ignore_inds) > 0:
                    new_error = np.linalg.norm(scalar_products[not_ignored])
                else:
                    new_error = np.linalg.norm(scalar_products)
                delta_error = np.abs(new_error / previous_error - 1)
                do_loop = delta_error > self.relative_error

        is_valid = (final_amplitudes > min_amplitude) * (final_amplitudes < max_amplitude)
        valid_indices = np.where(is_valid)

        num_spikes = len(valid_indices[0])
        spikes["sample_index"][:num_spikes] = valid_indices[1] + self.nbefore
        spikes["channel_index"][:num_spikes] = 0
        spikes["cluster_index"][:num_spikes] = valid_indices[0]
        spikes["amplitude"][:num_spikes] = final_amplitudes[valid_indices[0], valid_indices[1]]

        spikes = spikes[:num_spikes]
        order = np.argsort(spikes["sample_index"])
        spikes = spikes[order]

        return spikes

    def clean(self):
        if self.shared_memory and self.shm is not None:
            self.overlaps = None
            self.shm.close()
            self.shm.unlink()
            self.shm = None

    def __del__(self):
        if self.shared_memory and self.shm is not None:
            self.overlaps = None
            self.shm.close()
            self.shm = None
