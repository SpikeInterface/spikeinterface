from typing import Literal

import numpy as np

from .basesorting import BaseSorting
from .baserecording import BaseRecording
from .job_tools import _shared_job_kwargs_doc
from .core_tools import ms_to_samples

_sparsity_doc = """
    method : str
        * "best_channels" : N best channels with the largest amplitude. Use the "num_channels" argument to specify the
                           number of channels.
        * "closest_channels" : N closest channels according to the distance. Use the "num_channels" argument to specify the
                           number of channels.
        * "radius" : radius around the best channel. Use the "radius_um" argument to specify the radius in um.
        * "snr" : threshold based on template signal-to-noise ratio. Use the "threshold" argument
                 to specify the SNR threshold (in units of noise levels) and the "amplitude_mode" argument
                 to specify the mode to compute the amplitude of the templates.
        * "amplitude" : threshold based on the amplitude values on every channels. Use the "amplitude_mode" argument
                     to specify the mode to compute the amplitude of the templates.
        * "energy" : threshold based on the expected energy that should be present on the channels,
                    given their noise levels. Use the "threshold" argument to specify the energy threshold
                    (in units of noise levels)
        * "by_property" : sparsity is given by a property of the recording and sorting (e.g. "group").
                         In this case the sparsity for each unit is given by the channels that have the same property
                         value as the unit. Use the "by_property" argument to specify the property name.

    num_channels : int
        Number of channels for "best_channels" method.
    radius_um : float
        Radius in um for "radius" method.
    threshold : float
        Threshold for "snr" and "energy" (in units of noise levels) (in units of amplitude).
        For the "snr" method, the template amplitude mode is controlled by the "amplitude_mode" argument.
    amplitude_mode : "extremum" | "at_index" | "peak_to_peak"
        Mode to compute the amplitude of the templates for the "snr", "amplitude", and "best_channels" methods.
    by_property : object
        Property name for "by_property" method.
"""


class ChannelSparsity:
    """
    Handle channel sparsity for a set of units. That is, for every unit,
    it indicates which channels are used to represent the waveform and the rest
    of the non-represented channels are assumed to be zero.

    Internally, sparsity is stored as a boolean mask.

    The ChannelSparsity object can also provide other sparsity representations:

        * ChannelSparsity.unit_id_to_channel_ids : unit_id to channel_ids
        * ChannelSparsity.unit_id_to_channel_indices : unit_id channel_inds

    By default it is constructed with a boolean array:

    >>> sparsity = ChannelSparsity(mask, unit_ids, channel_ids)

    But can be also constructed from a dictionary:

    >>> sparsity = ChannelSparsity.from_unit_id_to_channel_ids(unit_id_to_channel_ids, unit_ids, channel_ids)

    Parameters
    ----------
    mask : np.array of bool
        The sparsity mask (num_units, num_channels)
    unit_ids : list or array
        Unit ids vector or list
    channel_ids : list or array
        Channel ids vector or list

    Examples
    --------

    The class can also be used to construct/estimate the sparsity from a SortingAnalyzer or a Templates
    with several methods:

    Using the N best channels (largest template amplitude):

    >>> sparsity = ChannelSparsity.from_best_channels(sorting_analyzer, num_channels)

    Using a neighborhood by radius:

    >>> sparsity = ChannelSparsity.from_radius(sorting_analyzer, radius_um)

    Using a SNR threshold:
    >>> sparsity = ChannelSparsity.from_snr(sorting_analyzer, threshold)

    Using a template energy threshold:
    >>> sparsity = ChannelSparsity.from_energy(sorting_analyzer, threshold)

    Using a recording/sorting property (e.g. "group"):

    >>> sparsity = ChannelSparsity.from_property(sorting_analyzer, by_property="group")

    """

    def __init__(self, mask, unit_ids, channel_ids):
        self.unit_ids = np.asarray(unit_ids)
        self.channel_ids = np.asarray(channel_ids)
        self.mask = np.asarray(mask, dtype="bool")
        assert self.mask.shape[0] == self.unit_ids.shape[0]
        assert self.mask.shape[1] == self.channel_ids.shape[0]

        # Those are computed at first call
        self._unit_id_to_channel_ids = None
        self._unit_id_to_channel_indices = None

        self.num_channels = self.channel_ids.size
        self.num_units = self.unit_ids.size
        if self.mask.shape[0]:
            self.max_num_active_channels = self.mask.sum(axis=1).max()
        else:
            # empty sorting without units
            self.max_num_active_channels = 0

    def __repr__(self):
        density = np.mean(self.mask)
        txt = f"ChannelSparsity - units: {self.num_units} - channels: {self.num_channels} - density, P(x=1): {density:0.2f}"
        return txt

    def __eq__(self, other):
        return (
            isinstance(other, ChannelSparsity)
            and np.array_equal(self.channel_ids, other.channel_ids)
            and np.array_equal(self.unit_ids, other.unit_ids)
            and np.array_equal(self.mask, other.mask)
        )

    @property
    def unit_id_to_channel_ids(self):
        if self._unit_id_to_channel_ids is None:
            self._unit_id_to_channel_ids = {}
            for unit_ind, unit_id in enumerate(self.unit_ids):
                channel_inds = np.flatnonzero(self.mask[unit_ind, :])
                self._unit_id_to_channel_ids[unit_id] = self.channel_ids[channel_inds]
        return self._unit_id_to_channel_ids

    @property
    def unit_id_to_channel_indices(self):
        if self._unit_id_to_channel_indices is None:
            self._unit_id_to_channel_indices = {}
            for unit_ind, unit_id in enumerate(self.unit_ids):
                channel_inds = np.flatnonzero(self.mask[unit_ind, :])
                self._unit_id_to_channel_indices[unit_id] = channel_inds
        return self._unit_id_to_channel_indices

    def sparsify_waveforms(self, waveforms: np.ndarray, unit_id: str | int) -> np.ndarray:
        """
        Sparsify the waveforms according to a unit_id corresponding sparsity.


        Given a unit_id, this method selects only the active channels for
        that unit and removes the rest.

        Parameters
        ----------
        waveforms : np.array
            Dense waveforms with shape (num_waveforms, num_samples, num_channels) or a
            single dense waveform (template) with shape (num_samples, num_channels).
        unit_id : str
            The unit_id for which to sparsify the waveform.

        Returns
        -------
        sparsified_waveforms : np.array
            Sparse waveforms with shape (num_waveforms, num_samples, num_active_channels)
            or a single sparsified waveform (template) with shape (num_samples, num_active_channels).
        """

        non_zero_indices = self.unit_id_to_channel_indices[unit_id]
        sparsified_waveforms = waveforms[..., non_zero_indices]

        return sparsified_waveforms

    def densify_waveforms(self, waveforms: np.ndarray, unit_id: str | int) -> np.ndarray:
        """
        Densify sparse waveforms that were sparisified according to a unit's channel sparsity.

        Given a unit_id its sparsified waveform, this method places the waveform back
        into its original form within a dense array.

        Parameters
        ----------
        waveforms : np.array
            The sparsified waveforms array of shape (num_waveforms, num_samples, num_active_channels) or a single
            sparse waveform (template) with shape (num_samples, num_active_channels).
        unit_id : str
            The unit_id that was used to sparsify the waveform.

        Returns
        -------
        densified_waveforms : np.array
            The densified waveforms array of shape (num_waveforms, num_samples, num_channels) or a single dense
            waveform (template) with shape (num_samples, num_channels).

        """

        non_zero_indices = self.unit_id_to_channel_indices[unit_id]
        num_active_channels = len(non_zero_indices)

        if not self.are_waveforms_sparse(waveforms=waveforms, unit_id=unit_id):
            error_message = (
                "Waveforms do not seem to be in the sparsity shape for this unit_id. The number of active channels is "
                f"{num_active_channels}, but the waveform has non-zero values outside of those active channels: \n"
                f"{waveforms[..., num_active_channels:]}"
            )
            raise ValueError(error_message)

        densified_shape = waveforms.shape[:-1] + (self.num_channels,)
        densified_waveforms = np.zeros(shape=densified_shape, dtype=waveforms.dtype)
        # Maps the active channels to their original indices
        densified_waveforms[..., non_zero_indices] = waveforms[..., :num_active_channels]

        return densified_waveforms

    def are_waveforms_dense(self, waveforms: np.ndarray) -> bool:
        return waveforms.shape[-1] == self.num_channels

    def are_waveforms_sparse(self, waveforms: np.ndarray, unit_id: str | int) -> bool:
        non_zero_indices = self.unit_id_to_channel_indices[unit_id]
        num_active_channels = len(non_zero_indices)

        # If any channel is non-zero outside of the active channels, then the waveforms are not sparse
        excess_zeros = waveforms[..., num_active_channels:].sum()

        return int(excess_zeros) == 0

    def sparsify_templates(self, templates_array: np.ndarray) -> np.ndarray:
        assert templates_array.shape[0] == self.num_units
        assert templates_array.shape[2] == self.num_channels

        max_num_active_channels = self.max_num_active_channels
        sparsified_shape = (self.num_units, templates_array.shape[1], max_num_active_channels)
        sparse_templates = np.zeros(shape=sparsified_shape, dtype=templates_array.dtype)
        for unit_index, unit_id in enumerate(self.unit_ids):
            template = templates_array[unit_index, ...]
            sparse_template = self.sparsify_waveforms(waveforms=template[np.newaxis, :, :], unit_id=unit_id)
            sparse_templates[unit_index, :, : sparse_template.shape[2]] = sparse_template

        return sparse_templates

    def densify_templates(self, templates_array: np.ndarray) -> np.ndarray:
        assert templates_array.shape[0] == self.num_units

        densified_shape = (self.num_units, templates_array.shape[1], self.num_channels)
        dense_templates = np.zeros(shape=densified_shape, dtype=templates_array.dtype)
        for unit_index, unit_id in enumerate(self.unit_ids):
            sparse_template = templates_array[unit_index, ...]
            dense_template = self.densify_waveforms(waveforms=sparse_template[np.newaxis, :, :], unit_id=unit_id)
            dense_templates[unit_index, :, :] = dense_template

        return dense_templates

    @classmethod
    def from_unit_id_to_channel_ids(cls, unit_id_to_channel_ids, unit_ids, channel_ids):
        """
        Create a sparsity object from dict unit_id to channel_ids.
        """
        unit_ids = list(unit_ids)
        channel_ids = list(channel_ids)
        mask = np.zeros((len(unit_ids), len(channel_ids)), dtype="bool")
        for unit_id, chan_ids in unit_id_to_channel_ids.items():
            unit_ind = unit_ids.index(unit_id)
            channel_inds = [channel_ids.index(chan_id) for chan_id in chan_ids]
            mask[unit_ind, channel_inds] = True
        return cls(mask, unit_ids, channel_ids)

    def to_dict(self):
        """
        Return a serializable dict.
        """
        return dict(
            unit_id_to_channel_ids={k: list(v) for k, v in self.unit_id_to_channel_ids.items()},
            channel_ids=list(self.channel_ids),
            unit_ids=list(self.unit_ids),
        )

    @classmethod
    def from_dict(cls, dictionary: dict):
        unit_id_to_channel_ids_corrected = {}
        for unit_id in dictionary["unit_ids"]:
            if unit_id in dictionary["unit_id_to_channel_ids"]:
                unit_id_to_channel_ids_corrected[unit_id] = dictionary["unit_id_to_channel_ids"][unit_id]
            else:
                unit_id_to_channel_ids_corrected[unit_id] = dictionary["unit_id_to_channel_ids"][str(unit_id)]
        dictionary["unit_id_to_channel_ids"] = unit_id_to_channel_ids_corrected

        return cls.from_unit_id_to_channel_ids(**dictionary)

    ## Some convenient function to compute sparsity from several strategy
    @classmethod
    def from_best_channels(cls, templates_or_sorting_analyzer, num_channels, peak_sign=None, amplitude_mode="extremum"):
        """
        Construct sparsity from N best channels with the largest amplitude.
        Use the "num_channels" argument to specify the number of channels.

        Parameters
        ----------
        templates_or_sorting_analyzer : Templates | SortingAnalyzer
            A Templates or a SortingAnalyzer object.
        num_channels : int
            Number of channels for "best_channels" method.
        peak_sign : "neg" | "pos" | "both"
            Sign of the template to compute best channels.
        amplitude_mode : "extremum" | "at_index" | "peak_to_peak", default: "extremum"
            Mode to compute the amplitude of the templates.

        Returns
        -------
        sparsity : ChannelSparsity
            The estimated sparsity
        """
        from .template_tools import get_template_amplitudes

        mask = np.zeros(
            (templates_or_sorting_analyzer.unit_ids.size, templates_or_sorting_analyzer.channel_ids.size), dtype="bool"
        )
        peak_values = get_template_amplitudes(
            templates_or_sorting_analyzer, peak_sign=peak_sign, peak_mode=amplitude_mode
        )
        for unit_ind, unit_id in enumerate(templates_or_sorting_analyzer.unit_ids):
            chan_inds = np.argsort(np.abs(peak_values[unit_id]))[::-1]
            chan_inds = chan_inds[:num_channels]
            mask[unit_ind, chan_inds] = True
        return cls(mask, templates_or_sorting_analyzer.unit_ids, templates_or_sorting_analyzer.channel_ids)

    ## Some convenient function to compute sparsity from several strategy
    @classmethod
    def from_closest_channels(cls, templates_or_sorting_analyzer, num_channels, peak_sign=None, peak_mode=None):
        """
        Construct sparsity from N closest channels
        Use the "num_channels" argument to specify the number of channels.

        Parameters
        ----------
        templates_or_sorting_analyzer : Templates | SortingAnalyzer
            A Templates or a SortingAnalyzer object.
        num_channels : int
            Number of channels for "best_channels" method.
        peak_sign : "neg" | "pos" | "both"
            Sign of the template to compute best channels.

        Returns
        -------
        sparsity : ChannelSparsity
            The estimated sparsity
        """
        from .template import Templates

        mask = np.zeros(
            (templates_or_sorting_analyzer.unit_ids.size, templates_or_sorting_analyzer.channel_ids.size), dtype="bool"
        )
        channel_locations = templates_or_sorting_analyzer.get_channel_locations()
        distances = np.linalg.norm(channel_locations[:, np.newaxis] - channel_locations[np.newaxis, :], axis=2)
        if isinstance(templates_or_sorting_analyzer, Templates):
            best_chan = templates_or_sorting_analyzer.get_main_channels(
                with_dict=True, peak_sign=peak_sign, peak_mode=peak_mode
            )
        else:
            best_chan = templates_or_sorting_analyzer.get_main_channels(with_dict=True)

        for unit_ind, unit_id in enumerate(templates_or_sorting_analyzer.unit_ids):
            chan_ind = best_chan[unit_id]
            chan_inds = np.argsort(distances[chan_ind])
            closest_chan_inds = chan_inds[:num_channels]
            mask[unit_ind, closest_chan_inds] = True
        return cls(mask, templates_or_sorting_analyzer.unit_ids, templates_or_sorting_analyzer.channel_ids)

    @classmethod
    def from_radius_and_main_channel(cls, unit_ids, channel_ids, main_channel_indices, channel_locations, radius_um):
        """
        Construct sparsity from a radius around the main channel.
        Use the "radius_um" argument to specify the radius in um.

        Parameters
        ----------
        unit_ids : np.ndarray
            All unit ids of underlying sorting
        channel_ids : np.ndarray
            All channel ids of underlying recording
        main_channel_indices : np.array
            Main channel index per units.
        channel_locations : np.array
            Channel locations of underlying recording.
        radius_um : float
            Radius in um for "radius" method.


        Returns
        -------
        sparsity : ChannelSparsity
            The estimated sparsity.
        """
        mask = np.zeros((len(unit_ids), len(channel_ids)), dtype="bool")
        distances = np.linalg.norm(channel_locations[:, np.newaxis] - channel_locations[np.newaxis, :], axis=2)
        for unit_ind, main_chan in enumerate(main_channel_indices):
            (chan_inds,) = np.nonzero(distances[main_chan, :] <= radius_um)
            mask[unit_ind, chan_inds] = True
        return cls(mask, unit_ids, channel_ids)

    @classmethod
    def from_radius(cls, templates_or_sorting_analyzer, radius_um, peak_sign=None, peak_mode=None):
        """
        Construct sparsity from a radius around the main channel.
        Use the "radius_um" argument to specify the radius in um.

        Parameters
        ----------
        templates_or_sorting_analyzer : Templates | SortingAnalyzer
            A Templates or a SortingAnalyzer object.
        radius_um : float
            Radius in um for "radius" method.

        Returns
        -------
        sparsity : ChannelSparsity
            The estimated sparsity.
        """
        from .template import Templates

        if isinstance(templates_or_sorting_analyzer, Templates):
            main_channel_indices = templates_or_sorting_analyzer.get_main_channels(
                outputs="index", peak_sign=peak_sign, peak_mode=peak_mode
            )
        else:
            main_channel_indices = templates_or_sorting_analyzer.get_main_channels(outputs="index")
        channel_locations = templates_or_sorting_analyzer.get_channel_locations()
        return cls.from_radius_and_main_channel(
            templates_or_sorting_analyzer.unit_ids,
            templates_or_sorting_analyzer.channel_ids,
            main_channel_indices,
            channel_locations,
            radius_um,
        )

    @classmethod
    def from_snr(
        cls,
        templates_or_sorting_analyzer,
        threshold,
        amplitude_mode=None,
        peak_sign=None,
        noise_levels=None,
    ):
        """
        Construct sparsity from a thresholds based on template signal-to-noise ratio.
        Use the "threshold" argument to specify the SNR threshold.

        Parameters
        ----------
        templates_or_sorting_analyzer : Templates | SortingAnalyzer
            A Templates or a SortingAnalyzer object.
        threshold : float
            Threshold for "snr" method (in units of noise levels).
        noise_levels : np.ndarray | None, default: None
            Noise levels required for the "snr" method. You can use the
            `get_noise_levels()` function to compute them.
            If the input is a `SortingAnalyzer`, the noise levels are automatically retrieved
            if the `noise_levels` extension is present.
        peak_sign : "neg" | "pos" | "both"
            Sign of the template to compute amplitudes.
        amplitude_mode : None | "extremum" | "at_index" | "peak_to_peak", default: None
            Mode to compute the amplitude of the templates for the "snr" method.

        Returns
        -------
        sparsity : ChannelSparsity
            The estimated sparsity.
        """
        from .template_tools import get_template_amplitudes
        from .sortinganalyzer import SortingAnalyzer
        from .template import Templates

        assert templates_or_sorting_analyzer.sparsity is None, (
            "To compute sparsity you need a dense SortingAnalyzer or Templates"
        )

        unit_ids = templates_or_sorting_analyzer.unit_ids
        channel_ids = templates_or_sorting_analyzer.channel_ids

        if isinstance(templates_or_sorting_analyzer, SortingAnalyzer):
            ext = templates_or_sorting_analyzer.get_extension("noise_levels")
            assert ext is not None, "To compute sparsity from snr you need to compute 'noise_levels' first"
            noise_levels = ext.data["noise_levels"]
        elif isinstance(templates_or_sorting_analyzer, Templates):
            assert noise_levels is not None, "To compute sparsity from snr you need to provide noise_levels"

        mask = np.zeros((unit_ids.size, channel_ids.size), dtype="bool")

        peak_values = get_template_amplitudes(
            templates_or_sorting_analyzer, peak_sign=peak_sign, peak_mode=amplitude_mode
        )

        for unit_ind, unit_id in enumerate(unit_ids):
            chan_inds = np.nonzero((np.abs(peak_values[unit_id]) / noise_levels) >= threshold)
            mask[unit_ind, chan_inds] = True
        return cls(mask, unit_ids, channel_ids)

    @classmethod
    def from_amplitude(cls, templates_or_sorting_analyzer, threshold, amplitude_mode=None, peak_sign=None):
        """
        Construct sparsity from a threshold based on template amplitude.
        The amplitude is computed with the specified amplitude mode and it is assumed
        that the amplitude is in uV. The input `Templates` or `SortingAnalyzer` object must
        have scaled templates.

        Parameters
        ----------
        templates_or_sorting_analyzer : Templates | SortingAnalyzer
            A Templates or a SortingAnalyzer object.
        threshold : float
            Threshold for "amplitude" method (in uV).
        amplitude_mode : None | "extremum" | "at_index" | "peak_to_peak", default: None
            Mode to compute the amplitude of the templates.

        Returns
        -------
        sparsity : ChannelSparsity
            The estimated sparsity.
        """
        from .template_tools import get_template_amplitudes
        from .sortinganalyzer import SortingAnalyzer
        from .template import Templates

        assert templates_or_sorting_analyzer.sparsity is None, (
            "To compute sparsity you need a dense SortingAnalyzer or Templates"
        )

        unit_ids = templates_or_sorting_analyzer.unit_ids
        channel_ids = templates_or_sorting_analyzer.channel_ids

        if isinstance(templates_or_sorting_analyzer, SortingAnalyzer):
            assert templates_or_sorting_analyzer.return_in_uV, (
                "To compute sparsity from amplitude you need to have scaled templates. "
                "You can set `return_in_uV=True` when computing the templates."
            )
        elif isinstance(templates_or_sorting_analyzer, Templates):
            assert templates_or_sorting_analyzer.is_in_uV, (
                "To compute sparsity from amplitude you need to have scaled templates. "
                "You can set `is_in_uV=True` when creating the Templates object."
            )

        mask = np.zeros((unit_ids.size, channel_ids.size), dtype="bool")

        peak_values = get_template_amplitudes(
            templates_or_sorting_analyzer, peak_sign=peak_sign, peak_mode=amplitude_mode
        )

        for unit_ind, unit_id in enumerate(unit_ids):
            chan_inds = np.nonzero((np.abs(peak_values[unit_id])) >= threshold)
            mask[unit_ind, chan_inds] = True
        return cls(mask, unit_ids, channel_ids)

    @classmethod
    def from_energy(cls, sorting_analyzer, threshold):
        """
        Construct sparsity from a threshold based on per channel energy ratio.
        Use the "threshold" argument to specify the SNR threshold.
        This method requires the "waveforms" and "noise_levels" extensions to be computed.

        Parameters
        ----------
        sorting_analyzer : SortingAnalyzer
            A SortingAnalyzer object.
        threshold : float
            Threshold for "energy" method (in units of noise levels).

        Returns
        -------
        sparsity : ChannelSparsity
            The estimated sparsity.
        """
        assert sorting_analyzer.sparsity is None, "To compute sparsity with energy you need a dense SortingAnalyzer"

        mask = np.zeros((sorting_analyzer.unit_ids.size, sorting_analyzer.channel_ids.size), dtype="bool")

        # noise_levels
        ext = sorting_analyzer.get_extension("noise_levels")
        assert ext is not None, "To compute sparsity from energy you need to compute 'noise_levels' first"
        noise_levels = ext.data["noise_levels"]

        # waveforms
        ext_waveforms = sorting_analyzer.get_extension("waveforms")
        assert ext_waveforms is not None, "To compute sparsity from energy you need to compute 'waveforms' first"
        namples = ext_waveforms.nbefore + ext_waveforms.nafter

        noise = np.sqrt(namples) * noise_levels

        for unit_ind, unit_id in enumerate(sorting_analyzer.unit_ids):
            wfs = ext_waveforms.get_waveforms_one_unit(unit_id, force_dense=True)
            energies = np.linalg.norm(wfs, axis=(0, 1))
            chan_inds = np.nonzero(energies / (noise * np.sqrt(len(wfs))) >= threshold)
            mask[unit_ind, chan_inds] = True
        return cls(mask, sorting_analyzer.unit_ids, sorting_analyzer.channel_ids)

    @classmethod
    def from_property(cls, sorting, recording, by_property):
        """
        Construct sparsity witha property of the recording and sorting(e.g. "group").
        Use the "by_property" argument to specify the property name.

        Parameters
        ----------
        sorting : Sorting
            A Sorting object.
        recording : Recording
            A Recording object.
        by_property : object
            Property name for "by_property" method. Both the recording and sorting must have this property set.

        Returns
        -------
        sparsity : ChannelSparsity
            The estimated sparsity.
        """
        # check consistency
        assert by_property in recording.get_property_keys(), f"Property {by_property} is not a recording property"
        assert by_property in sorting.get_property_keys(), f"Property {by_property} is not a sorting property"

        mask = np.zeros((sorting.unit_ids.size, recording.channel_ids.size), dtype="bool")
        rec_by = recording.split_by(by_property)
        for unit_ind, unit_id in enumerate(sorting.unit_ids):
            unit_property = sorting.get_property(by_property)[unit_ind]
            assert unit_property in rec_by.keys(), (
                f"Unit property {unit_property} cannot be found in the recording properties"
            )
            chan_inds = recording.ids_to_indices(rec_by[unit_property].get_channel_ids())
            mask[unit_ind, chan_inds] = True
        return cls(mask, sorting.unit_ids, recording.channel_ids)

    @classmethod
    def create_dense(cls, sorting_analyzer):
        """
        Create a sparsity object with all selected channel for all units.

        Parameters
        ----------
        sorting_analyzer : SortingAnalyzer
            A SortingAnalyzer object.

        Returns
        -------
        sparsity : ChannelSparsity
            The full sparsity.
        """
        mask = np.ones((sorting_analyzer.unit_ids.size, sorting_analyzer.channel_ids.size), dtype="bool")
        return cls(mask, sorting_analyzer.unit_ids, sorting_analyzer.channel_ids)


def compute_sparsity(
    templates_or_sorting_analyzer: "Templates | SortingAnalyzer",
    noise_levels: np.ndarray | None = None,
    method: Literal[
        "radius", "best_channels", "closest_channels", "snr", "amplitude", "energy", "by_property"
    ] = "radius",
    peak_sign: None | Literal["neg", "pos", "both"] = None,
    amplitude_mode: None | Literal["extremum", "at_index", "peak_to_peak"] = None,
    num_channels: int | None = 5,
    radius_um: float | None = 100.0,
    threshold: float | None = 5,
    by_property: str | None = None,
) -> ChannelSparsity:
    """
    Compute channel sparsity from a `SortingAnalyzer` for each template with several methods.

    Parameters
    ----------
    templates_or_sorting_analyzer : Templates | SortingAnalyzer
        A Templates or a SortingAnalyzer object.
        Some methods accept both objects ("best_channels", "radius", )
        Other methods require only SortingAnalyzer because internally the recording is needed.

    {}

    Returns
    -------
    sparsity : ChannelSparsity
        The estimated sparsity
    """

    # Can't be done at module because this is a cyclic import, too bad
    from .template import Templates
    from .waveforms_extractor_backwards_compatibility import MockWaveformExtractor
    from .sortinganalyzer import SortingAnalyzer

    if isinstance(templates_or_sorting_analyzer, MockWaveformExtractor):
        # to keep backward compatibility
        templates_or_sorting_analyzer = templates_or_sorting_analyzer.sorting_analyzer

    if method in (
        "best_channels",
        "closest_channels",
        "radius",
        "snr",
        "amplitude",
    ):
        assert isinstance(templates_or_sorting_analyzer, (Templates, SortingAnalyzer)), (
            f"compute_sparsity(method='{method}') need Templates or SortingAnalyzer"
        )
        if isinstance(templates_or_sorting_analyzer, Templates):
            assert peak_sign is not None, (
                "When using `compute_sparsity` with a Templates object, `peak_sign` must be specified."
            )
            assert amplitude_mode is not None, (
                "When using `compute_sparsity` with a Templates object, `amplitude_mode` must be specified."
            )
    else:
        assert isinstance(templates_or_sorting_analyzer, SortingAnalyzer), (
            f"compute_sparsity(method='{method}') need SortingAnalyzer"
        )
        assert peak_sign is None, (
            "When using `compute_sparsity` with an analyzer, `peak_sign` must be None. The `peak_sign is set when you create the analyzer."
        )
        assert amplitude_mode is None, (
            "When using `compute_sparsity` with an analyzer, `amplitude_mode` must be None. The `peak_mode` is set when you create the analyzer."
        )

    if method == "best_channels":
        assert num_channels is not None, "For the 'best_channels' method, 'num_channels' needs to be given"
        sparsity = ChannelSparsity.from_best_channels(
            templates_or_sorting_analyzer, num_channels, amplitude_mode=amplitude_mode, peak_sign=peak_sign
        )
    elif method == "closest_channels":
        assert num_channels is not None, "For the 'closest_channels' method, 'num_channels' needs to be given"
        sparsity = ChannelSparsity.from_closest_channels(
            templates_or_sorting_analyzer, num_channels, peak_sign=peak_sign, peak_mode=amplitude_mode
        )
    elif method == "radius":
        assert radius_um is not None, "For the 'radius' method, 'radius_um' needs to be given"
        sparsity = ChannelSparsity.from_radius(
            templates_or_sorting_analyzer, radius_um, peak_sign=peak_sign, peak_mode=amplitude_mode
        )
    elif method == "snr":
        assert threshold is not None, "For the 'snr' method, 'threshold' needs to be given"
        sparsity = ChannelSparsity.from_snr(
            templates_or_sorting_analyzer,
            threshold,
            noise_levels=noise_levels,
            peak_sign=peak_sign,
            amplitude_mode=amplitude_mode,
        )
    elif method == "amplitude":
        assert threshold is not None, "For the 'amplitude' method, 'threshold' needs to be given"
        sparsity = ChannelSparsity.from_amplitude(
            templates_or_sorting_analyzer,
            threshold,
            amplitude_mode=amplitude_mode,
            peak_sign=peak_sign,
        )
    elif method == "energy":
        assert threshold is not None, "For the 'energy' method, 'threshold' needs to be given"
        sparsity = ChannelSparsity.from_energy(templates_or_sorting_analyzer, threshold)
    elif method == "by_property":
        assert by_property is not None, "For the 'by_property' method, 'by_property' needs to be given"
        sparsity = ChannelSparsity.from_property(
            templates_or_sorting_analyzer.sorting, templates_or_sorting_analyzer.recording, by_property
        )
    else:
        raise ValueError(f"compute_sparsity() method={method} does not exists")

    return sparsity


compute_sparsity.__doc__ = compute_sparsity.__doc__.format(_sparsity_doc)


def estimate_sparsity(
    sorting: BaseSorting,
    recording: BaseRecording,
    num_spikes_for_sparsity: int = 100,
    ms_before: float = 1.0,
    ms_after: float = 2.5,
    method: Literal["radius", "best_channels", "closest_channels", "amplitude", "snr", "by_property"] = "radius",
    peak_sign: Literal["neg", "pos", "both"] = "both",
    radius_um: float = 100.0,
    num_channels: int = 5,
    threshold: float | None = 5,
    amplitude_mode: Literal["extremum", "peak_to_peak"] = "extremum",
    by_property: str | None = None,
    noise_levels: np.ndarray | list | None = None,
    main_channel_indices: np.ndarray | list | None = None,
    **job_kwargs,
):
    """
    Estimate the sparsity without needing a SortingAnalyzer or Templates object.
    In case the sparsity method needs templates, they are computed on-the-fly.
    For the "snr" method, `noise_levels` must passed with the `noise_levels` argument.
    These can be computed with the `get_noise_levels()` function.

    If main_channel_indices are given and method="radius" then there is no need to estimate
    the templates; otherwise the templates must be estimated using
    `estimate_templates_with_accumulator()`  which is fast and parallel but needs to traverse
    the recording.

    Note that the "energy" method is not supported because it requires a `SortingAnalyzer` object.

    Parameters
    ----------
    sorting : BaseSorting
        The sorting
    recording : BaseRecording
        The recording
    num_spikes_for_sparsity : int, default: 100
        How many spikes per units to compute the sparsity
    ms_before : float, default: 1.0
        Cut out in ms before spike time
    ms_after : float, default: 2.5
        Cut out in ms after spike time
    noise_levels : np.ndarray | None, default: None
        Noise levels required for the "snr" and "energy" methods. You can use the
        `get_noise_levels()` function to compute them. They must be in uV if the recording has gains and offsets.
    main_channel_indices : np.array | None, default: None
        Main channel indices for the case of method="radius"
    {}

    Returns
    -------
    sparsity : ChannelSparsity
        The estimated sparsity
    """
    # Can't be done at module because this is a cyclic import, too bad
    from .template import Templates
    from .template_tools import _get_templates_array_from_recording_and_sorting

    assert method in ("radius", "best_channels", "closest_channels", "snr", "amplitude", "by_property"), (
        f"method={method} is not available for `estimate_sparsity()`. "
        "Available methods are 'radius', 'best_channels', 'snr', 'amplitude', 'by_property'"
    )

    if method == "radius" and main_channel_indices is not None:
        assert len(main_channel_indices) == len(sorting.unit_ids)
        # The recording accessor defaults to xy, even when the attached probe
        # has physical 3-D contact positions.
        axes = "xyz" if len(recording.get_probes()) == 1 and recording.get_probe().ndim == 3 else "xy"
        chan_locs = recording.get_channel_locations(axes=axes)
        sparsity = ChannelSparsity.from_radius_and_main_channel(
            sorting.unit_ids, recording.channel_ids, main_channel_indices, chan_locs, radius_um
        )

    elif method != "by_property":
        if len(recording.get_probes()) == 1:
            # Preserve the original probe geometry, including z coordinates.
            probe = recording.get_probe()
        else:
            all_locations = recording.get_channel_locations()
            if len(all_locations) != len(set(map(tuple, all_locations))):
                # If contact locations are not unique across probes in the probe group, we create a dummy probe with
                # shifted locations to avoid overlapping channels, by adding a 300um x/y shift for each probe.
                # This is necessary for the sparsity computation to work correctly.
                shift = 300
                all_locations_shifted = np.zeros_like(all_locations)
                for i, probe in enumerate(recording.get_probes()):
                    n_contacts = probe.get_contact_count()
                    probe_locations_shifted = probe.contact_positions.copy()
                    probe_locations_shifted[:, 0] += shift * i
                    probe_locations_shifted[:, 1] += shift * i
                    all_locations_shifted[i * n_contacts : (i + 1) * n_contacts] = probe_locations_shifted
                    all_locations = all_locations_shifted
            probe = recording.create_dummy_probe_from_locations(all_locations)

        # the "amplitude" threshold and the default noise levels are in uV
        return_in_uV = recording.has_scaleable_traces()
        templates_array = _get_templates_array_from_recording_and_sorting(
            recording,
            sorting,
            ms_before,
            ms_after,
            num_spikes_for_sparsity,
            2205,
            return_in_uV=return_in_uV,
            **job_kwargs,
        )

        nbefore = ms_to_samples(ms_before, recording.sampling_frequency)

        templates = Templates(
            templates_array=templates_array,
            sampling_frequency=recording.sampling_frequency,
            nbefore=nbefore,
            sparsity_mask=None,
            channel_ids=recording.channel_ids,
            unit_ids=sorting.unit_ids,
            probe=probe,
        )

        if method == "best_channels":
            assert num_channels is not None, "For the 'best_channels' method, 'num_channels' needs to be given"
            sparsity = ChannelSparsity.from_best_channels(
                templates, num_channels, peak_sign=peak_sign, amplitude_mode=amplitude_mode
            )
        elif method == "closest_channels":
            assert num_channels is not None, "For the 'closest_channels' method, 'num_channels' needs to be given"
            sparsity = ChannelSparsity.from_closest_channels(
                templates, num_channels, peak_sign=peak_sign, peak_mode=amplitude_mode
            )
        elif method == "radius":
            assert radius_um is not None, "For the 'radius' method, 'radius_um' needs to be given"
            sparsity = ChannelSparsity.from_radius(templates, radius_um, peak_sign=peak_sign, peak_mode=amplitude_mode)
        elif method == "snr":
            assert threshold is not None, "For the 'snr' method, 'threshold' needs to be given"
            assert noise_levels is not None, (
                "For the 'snr' method, 'noise_levels' needs to be given. You can use the "
                "`get_noise_levels()` function to compute them."
            )
            sparsity = ChannelSparsity.from_snr(
                templates,
                threshold,
                noise_levels=noise_levels,
                peak_sign=peak_sign,
                amplitude_mode=amplitude_mode,
            )
        elif method == "amplitude":
            assert threshold is not None, "For the 'amplitude' method, 'threshold' needs to be given"
            sparsity = ChannelSparsity.from_amplitude(
                templates, threshold, amplitude_mode=amplitude_mode, peak_sign=peak_sign
            )
        else:
            raise ValueError(f"compute_sparsity() method={method} does not exists")
    else:
        assert by_property is not None, "For the 'by_property' method, 'by_property' needs to be given"
        sparsity = ChannelSparsity.from_property(sorting, recording, by_property)

    return sparsity


estimate_sparsity.__doc__ = estimate_sparsity.__doc__.format(_shared_job_kwargs_doc)
