import warnings

import numpy as np

from spikeinterface.core.core_tools import define_function_handling_dict_from_class
from spikeinterface.core import (
    get_chunk_with_margin,
    ensure_chunk_size,
    get_global_job_kwargs,
    is_set_global_job_kwargs_set,
)

from .basepreprocessor import BasePreprocessor, BasePreprocessorSegment

HIGHPASS_ERROR_THRESHOLD_HZ = 100
MARGIN_TO_CHUNK_PERCENT_WARNING = 0.2  # 20%
NUM_CHANNELS_PER_BLOCK = 16


_common_filter_docs = """**filter_kwargs : dict
        Certain keyword arguments for `scipy.signal` filters:
            filter_order : order
                The order of the filter. Note as filtering is applied with scipy's
                `filtfilt` functions (i.e. acausal, zero-phase) the effective
                order will be double the `filter_order`.
            filter_mode :  "sos" | "ba", default: "sos"
                Filter form of the filter coefficients:
                - second-order sections ("sos")
                - numerator/denominator : ("ba")
            ftype : str, default: "butter"
                Filter type for `scipy.signal.iirfilter` e.g. "butter", "cheby1"."""


class FilterRecording(BasePreprocessor):
    """
    A generic filter class based on:
        For filter coefficient generation:
            * scipy.signal.iirfilter
        For filter application:
            * scipy.signal.filtfilt or scipy.signal.sosfiltfilt when direction = "forward-backward"
            * scipy.signal.lfilter or scipy.signal.sosfilt when direction = "forward" or "backward"
            * overlap-save FFT convolution (`spikeinterface.core.numerics.OverlapSaveConvolver`) when direction = "center"

    BandpassFilterRecording is built on top of it.

    Parameters
    ----------
    recording : Recording
        The recording extractor to be re-referenced
    band : float or list, default: [300.0, 6000.0]
        If float, cutoff frequency in Hz for "highpass" filter type
        If list. band (low, high) in Hz for "bandpass" filter type
    btype : "bandpass" | "highpass", default: "bandpass"
        Type of the filter
    margin_ms : float, default: None
        Margin in ms on border to avoid border effect.
        Must be provided by sub-class, except with direction="center", where None uses half the kernel.
    coeff : array | None, default: None
        Filter coefficients in the filter_mode form.
    dtype : dtype or None, default: None
        The dtype of the returned traces. If None, the dtype of the parent recording is used
    add_reflect_padding : Bool, default False
        If True, uses a left and right margin during calculation.
    filter_order : order
        The order of the filter for `scipy.signal.iirfilter`
    filter_mode :  "sos" | "ba", default: "sos"
        Filter form of the filter coefficients for `scipy.signal.iirfilter`:
        - second-order sections ("sos")
        - numerator/denominator : ("ba")
    ftype : str, default: "butter"
        Filter type for `scipy.signal.iirfilter` e.g. "butter", "cheby1".
    direction : "forward" | "backward" | "forward-backward" | "center", default: "forward-backward"
        Direction of filtering:
        - "forward" - filter is applied to the timeseries in one direction, creating phase shifts
        - "backward" - the timeseries is reversed, the filter is applied and filtered timeseries reversed again. Creates phase shifts in the opposite direction to "forward"
        - "forward-backward" - Applies the filter in the forward and backward direction, resulting in zero-phase filtering. Note this doubles the effective filter order.
        - "center" - Applies a symmetric, odd-length FIR filter (`filter_mode="ba"` with `a=[1]`) once, aligned on its
          middle tap, resulting in zero-phase filtering with the designed response. Requires `coeff`.

    Returns
    -------
    filter_recording : FilterRecording
        The filtered recording extractor object
    """

    def __init__(
        self,
        recording,
        band=(300.0, 6000.0),
        btype="bandpass",
        filter_order=5,
        ftype="butter",
        filter_mode="sos",
        margin_ms=None,
        add_reflect_padding=False,
        coeff=None,
        dtype=None,
        direction="forward-backward",
    ):
        from scipy.signal import iirfilter

        assert filter_mode in ("sos", "ba"), "'filter' mode must be 'sos' or 'ba'"
        if direction not in ("forward", "backward", "forward-backward", "center"):
            raise ValueError(
                f"direction must be 'forward', 'backward', 'forward-backward' or 'center', got {direction!r}"
            )
        fs = recording.get_sampling_frequency()
        if direction == "center":
            if coeff is None or filter_mode != "ba" or np.size(coeff[1]) != 1:
                raise ValueError("direction='center' requires an FIR filter: coeff with filter_mode='ba' and a=[1]")
            taps = np.asarray(coeff[0], dtype=float)
            if taps.ndim != 1 or taps.size % 2 == 0 or not np.allclose(taps, taps[::-1]):
                raise ValueError("direction='center' requires an odd-length, symmetric (linear-phase) FIR kernel")
        if coeff is None:
            assert btype in ("bandpass", "highpass"), "'bytpe' must be 'bandpass' or 'highpass'"
            # coefficient
            # self.coeff is 'sos' or 'ab' style
            filter_coeff = iirfilter(
                filter_order, band, fs=fs, analog=False, btype=btype, ftype=ftype, output=filter_mode
            )
        else:
            filter_coeff = coeff
            if not isinstance(coeff, list):
                if filter_mode == "ba":
                    coeff = [np.asarray(c).tolist() for c in coeff]
                else:
                    coeff = coeff.tolist()
        dtype = fix_dtype(recording, dtype)

        BasePreprocessor.__init__(self, recording, dtype=dtype)
        self.annotate(is_filtered=True)

        if "offset_to_uV" in self.get_property_keys():
            self.set_channel_offsets(0)

        if direction == "center" and margin_ms is None:
            margin = taps.size // 2
        else:
            assert margin_ms is not None, "margin_ms must be provided!"
            margin = int(margin_ms * fs / 1000.0)
        if direction == "center" and margin < taps.size // 2:
            raise ValueError(f"margin_ms must cover half the kernel, {taps.size // 2} samples, got {margin}")

        global_job_kwargs_chunk_size = ensure_chunk_size(recording, **get_global_job_kwargs())
        if is_set_global_job_kwargs_set() and margin > MARGIN_TO_CHUNK_PERCENT_WARNING * global_job_kwargs_chunk_size:
            warnings.warn(
                f"The margin size ({margin} samples) is more than {int(MARGIN_TO_CHUNK_PERCENT_WARNING * 100)}% "
                f"of the global chunk size {global_job_kwargs_chunk_size} samples. This may lead to performance bottlenecks when "
                f"chunking. Consider increasing the chunk_size or chunk_duration to minimize margin overhead."
            )
        self.margin_samples = margin
        for parent_segment in recording.segments:
            self.add_recording_segment(
                FilterRecordingSegment(
                    parent_segment,
                    filter_coeff,
                    filter_mode,
                    margin,
                    dtype,
                    add_reflect_padding=add_reflect_padding,
                    direction=direction,
                )
            )

        self._kwargs = dict(
            recording=recording,
            band=band,
            btype=btype,
            filter_order=filter_order,
            ftype=ftype,
            filter_mode=filter_mode,
            coeff=coeff,
            margin_ms=margin_ms,
            add_reflect_padding=add_reflect_padding,
            dtype=dtype.str,
            direction=direction,
        )


class FilterRecordingSegment(BasePreprocessorSegment):
    def __init__(
        self,
        parent_recording_segment,
        coeff,
        filter_mode,
        margin,
        dtype,
        add_reflect_padding=False,
        direction="forward-backward",
    ):
        BasePreprocessorSegment.__init__(self, parent_recording_segment)
        self.coeff = coeff
        self.filter_mode = filter_mode
        self.direction = direction
        self.margin = margin
        self.add_reflect_padding = add_reflect_padding
        self.dtype = dtype
        if direction == "center":
            from spikeinterface.core.numerics import OverlapSaveConvolver

            b, a = coeff
            self._convolver = OverlapSaveConvolver(np.asarray(b) / np.ravel(a)[0])

    def get_traces(self, start_frame, end_frame, channel_indices):
        traces_chunk, left_margin, right_margin = get_chunk_with_margin(
            self.parent_recording_segment,
            start_frame,
            end_frame,
            channel_indices,
            self.margin,
            add_reflect_padding=self.add_reflect_padding,
        )

        traces_dtype = traces_chunk.dtype
        # if uint --> force int
        if traces_dtype.kind == "u":
            traces_chunk = traces_chunk.astype("float32")

        if self.direction == "center":
            return self._convolve_centered(traces_chunk, left_margin, right_margin)

        from scipy.signal import sosfiltfilt, filtfilt, sosfilt, lfilter

        # Channels are filtered independently, so filtering in blocks gives the same result with a
        # much lower peak memory (scipy makes several float copies of its input)
        num_samples = traces_chunk.shape[0] - left_margin - right_margin
        num_channels = traces_chunk.shape[1]
        filtered_traces = np.empty((num_samples, num_channels), dtype=self.dtype)

        for channel_index in range(0, num_channels, NUM_CHANNELS_PER_BLOCK):
            channel_slice = slice(channel_index, channel_index + NUM_CHANNELS_PER_BLOCK)
            block = traces_chunk[:, channel_slice]

            if self.direction == "forward-backward":
                if self.filter_mode == "sos":
                    filtered_block = sosfiltfilt(self.coeff, block, axis=0)
                elif self.filter_mode == "ba":
                    b, a = self.coeff
                    filtered_block = filtfilt(b, a, block, axis=0)
            else:
                if self.direction == "backward":
                    block = np.flip(block, axis=0)

                if self.filter_mode == "sos":
                    filtered_block = sosfilt(self.coeff, block, axis=0)
                elif self.filter_mode == "ba":
                    b, a = self.coeff
                    filtered_block = lfilter(b, a, block, axis=0)

                if self.direction == "backward":
                    filtered_block = np.flip(filtered_block, axis=0)

            filtered_block = filtered_block[left_margin : filtered_block.shape[0] - right_margin, :]

            if np.issubdtype(self.dtype, np.integer):
                filtered_block = filtered_block.round()

            filtered_traces[:, channel_slice] = filtered_block

        return filtered_traces

    def _convolve_centered(self, traces_chunk, left_margin, right_margin):
        # Each output sample needs half_taps input samples on each side. Margins can be longer, which are cut, or
        # shorter at the recording's edges, where the input is zero as in oaconvolve(mode="same").
        half_taps = self._convolver.kernel.size // 2
        num_samples = traces_chunk.shape[0] - left_margin - right_margin
        start = max(0, left_margin - half_taps)
        stop = traces_chunk.shape[0] - max(0, right_margin - half_taps)
        traces_chunk = traces_chunk[start:stop]
        pad = (max(0, half_taps - left_margin), max(0, half_taps - right_margin))
        if pad != (0, 0):
            traces_chunk = np.pad(traces_chunk, (pad, (0, 0)))
        filtered_traces = np.empty((num_samples, traces_chunk.shape[1]), dtype=self.dtype)
        return self._convolver(traces_chunk, filtered_traces)


# FilterRecording arguments that configure only the IIR design; method="fir" would silently ignore them.
_IIR_ONLY_DEFAULTS = dict(filter_order=5, ftype="butter", filter_mode="sos", coeff=None, direction="forward-backward")


def _fir_filter_kwargs(filter_kwargs):
    for name, default in _IIR_ONLY_DEFAULTS.items():
        value = filter_kwargs.get(name, default)
        if value is not default and (default is None or value != default):
            raise ValueError(f"{name} applies to method='iir' only")
    return {name: value for name, value in filter_kwargs.items() if name not in _IIR_ONLY_DEFAULTS}


class BandpassFilterRecording(FilterRecording):
    """
    Bandpass filter of a recording

    Parameters
    ----------
    recording : Recording
        The recording extractor to be re-referenced
    freq_min : float
        The highpass cutoff frequency in Hz
    freq_max : float
        The lowpass cutoff frequency in Hz
    margin_ms : float | str, default: "auto"
        Margin in ms on border to avoid border effect.
        If "auto", margin is computed as 3 times the filter highpass cutoff period.
    dtype : dtype or None
        The dtype of the returned traces. If None, the dtype of the parent recording is used
    ignore_low_freq_error : bool, default: False
        If True, does not raise an error if freq_min is too low for the sampling frequency.
    method : "iir" | "fir", default: "iir"
        "iir" designs a `ftype` filter with `scipy.signal.iirfilter` and applies it with `direction`. "fir" applies a
        linear-phase Kaiser bandpass from ``design_fir_bandpass`` with ``direction="center"``: it is -6 dB at
        `freq_min` and `freq_max` and at least `stopband_db` down beyond the transition bands. With "fir",
        `margin_ms` is ignored, and `filter_order`, `ftype`, `filter_mode`, `coeff` and `direction` must be left at
        their defaults.
    transition_low_hz, transition_high_hz : float, default: 175.0, 2000.0
        For `method="fir"`, the width of the transition band centered on each cutoff, in Hz.
    stopband_db : float, default: 45.0
        For `method="fir"`, the least attenuation in both stopbands, in dB.
    {}

    Returns
    -------
    filter_recording : BandpassFilterRecording
        The bandpass-filtered recording extractor object
    """

    def __init__(
        self,
        recording,
        freq_min=300.0,
        freq_max=6000.0,
        margin_ms="auto",
        dtype=None,
        ignore_low_freq_error=False,
        _skip_margin_warning_for_old_version=False,
        method="iir",
        transition_low_hz=175.0,
        transition_high_hz=2000.0,
        stopband_db=45.0,
        **filter_kwargs,
    ):
        if method not in ("iir", "fir"):
            raise ValueError(f"method must be 'iir' or 'fir', got {method!r}")
        if method == "fir":
            from .filter_design import design_fir_bandpass

            fs = recording.get_sampling_frequency()
            taps = design_fir_bandpass(freq_min, freq_max, fs, transition_low_hz, transition_high_hz, stopband_db)
            FilterRecording.__init__(
                self,
                recording,
                coeff=(taps, [1.0]),
                filter_mode="ba",
                direction="center",
                dtype=dtype,
                **_fir_filter_kwargs(filter_kwargs),
            )
        else:
            if margin_ms == "auto":
                margin_ms = adjust_margin_ms_for_highpass(freq_min)
            highpass_check(
                freq_min,
                margin_ms,
                ignore_low_freq_error=ignore_low_freq_error,
                skip_warning=_skip_margin_warning_for_old_version,
            )
            FilterRecording.__init__(
                self, recording, band=[freq_min, freq_max], margin_ms=margin_ms, dtype=dtype, **filter_kwargs
            )
        dtype = fix_dtype(recording, dtype)
        self._kwargs = dict(
            recording=recording,
            freq_min=freq_min,
            freq_max=freq_max,
            margin_ms=margin_ms,
            dtype=dtype.str,
            ignore_low_freq_error=ignore_low_freq_error,
            method=method,
            transition_low_hz=transition_low_hz,
            transition_high_hz=transition_high_hz,
            stopband_db=stopband_db,
        )
        self._kwargs.update(filter_kwargs)

    @classmethod
    def _handle_kwargs_backward_compatibility(cls, old_kwargs, full_dict):
        new_kwargs = old_kwargs.copy()
        is_lfp_case = old_kwargs["freq_min"] < HIGHPASS_ERROR_THRESHOLD_HZ
        if "ignore_low_freq_error" not in new_kwargs:
            new_kwargs["ignore_low_freq_error"] = True
            if is_lfp_case:
                new_kwargs["_skip_margin_warning_for_old_version"] = False
            else:
                new_kwargs["_skip_margin_warning_for_old_version"] = True
        return new_kwargs


class HighpassFilterRecording(FilterRecording):
    """
    Highpass filter of a recording

    Parameters
    ----------
    recording : Recording
        The recording extractor to be re-referenced
    freq_min : float
        The highpass cutoff frequency in Hz
    margin_ms : float | str, default: "auto"
        Margin in ms on border to avoid border effect.
        If "auto", margin is computed as 3 times the filter highpass cutoff period.
    dtype : dtype or None
        The dtype of the returned traces. If None, the dtype of the parent recording is used
    ignore_low_freq_error : bool, default: False
        If True, does not raise an error if freq_min is too low for the sampling frequency.
    method : "iir" | "fir", default: "iir"
        "iir" designs a `ftype` filter with `scipy.signal.iirfilter` and applies it with `direction`. "fir" applies a
        linear-phase Kaiser highpass from ``design_fir_highpass`` with ``direction="center"``: it is -6 dB at
        `freq_min` and at least `stopband_db` down below the transition band. With "fir", `margin_ms` is ignored, and
        `filter_order`, `ftype`, `filter_mode`, `coeff` and `direction` must be left at their defaults.
    transition_low_hz : float, default: 175.0
        For `method="fir"`, the width of the transition band centered on `freq_min`, in Hz.
    stopband_db : float, default: 45.0
        For `method="fir"`, the least attenuation in the stopband, in dB.
    {}

    Returns
    -------
    filter_recording : HighpassFilterRecording
        The highpass-filtered recording extractor object
    """

    def __init__(
        self,
        recording,
        freq_min=300.0,
        margin_ms="auto",
        dtype=None,
        ignore_low_freq_error=False,
        _skip_margin_warning_for_old_version=False,
        method="iir",
        transition_low_hz=175.0,
        stopband_db=45.0,
        **filter_kwargs,
    ):
        if method not in ("iir", "fir"):
            raise ValueError(f"method must be 'iir' or 'fir', got {method!r}")
        if method == "fir":
            from .filter_design import design_fir_highpass

            taps = design_fir_highpass(freq_min, recording.get_sampling_frequency(), transition_low_hz, stopband_db)
            FilterRecording.__init__(
                self,
                recording,
                coeff=(taps, [1.0]),
                filter_mode="ba",
                direction="center",
                dtype=dtype,
                **_fir_filter_kwargs(filter_kwargs),
            )
        else:
            if margin_ms == "auto":
                margin_ms = adjust_margin_ms_for_highpass(freq_min)
            highpass_check(
                freq_min,
                margin_ms,
                ignore_low_freq_error=ignore_low_freq_error,
                skip_warning=_skip_margin_warning_for_old_version,
            )
            FilterRecording.__init__(
                self, recording, band=freq_min, margin_ms=margin_ms, dtype=dtype, btype="highpass", **filter_kwargs
            )
        dtype = fix_dtype(recording, dtype)
        self._kwargs = dict(
            recording=recording,
            freq_min=freq_min,
            margin_ms=margin_ms,
            dtype=dtype.str,
            ignore_low_freq_error=ignore_low_freq_error,
            method=method,
            transition_low_hz=transition_low_hz,
            stopband_db=stopband_db,
        )
        self._kwargs.update(filter_kwargs)

    @classmethod
    def _handle_kwargs_backward_compatibility(cls, old_kwargs, full_dict):
        new_kwargs = old_kwargs.copy()
        is_lfp_case = old_kwargs["freq_min"] < HIGHPASS_ERROR_THRESHOLD_HZ
        if "ignore_low_freq_error" not in new_kwargs:
            new_kwargs["ignore_low_freq_error"] = True
            if is_lfp_case:
                new_kwargs["_skip_margin_warning_for_old_version"] = False
            else:
                new_kwargs["_skip_margin_warning_for_old_version"] = True
        return new_kwargs


class NotchFilterRecording(FilterRecording):
    """
    Parameters
    ----------
    recording : RecordingExtractor
        The recording extractor to be notch-filtered
    freq : int or float
        The target frequency in Hz of the notch filter
    q : int
        The quality factor of the notch filter
    dtype : None | dtype, default: None
        dtype of recording. If None, will take from `recording`
    margin_ms : float | str, default: "auto"
        Margin in ms on border to avoid border effect

    Returns
    -------
    filter_recording : NotchFilterRecording
        The notch-filtered recording extractor object
    """

    def __init__(self, recording, freq=3000, q=30, margin_ms="auto", dtype=None, **filter_kwargs):
        from scipy.signal import iirnotch

        if margin_ms == "auto":
            margin_ms = adjust_margin_ms_for_notch(q, freq)

        fn = 0.5 * float(recording.get_sampling_frequency())
        coeff = iirnotch(freq / fn, q)

        dtype = fix_dtype(recording, dtype)

        # if uint --> unsupported
        if dtype.kind == "u":
            raise TypeError(
                "The notch filter only supports signed types. Use the 'dtype' argument"
                "to specify a signed type (e.g. 'int16', 'float32')"
            )

        FilterRecording.__init__(
            self, recording, coeff=coeff, filter_mode="ba", margin_ms=margin_ms, dtype=dtype, **filter_kwargs
        )
        self.annotate(is_filtered=True)
        self._kwargs = dict(recording=recording, freq=freq, q=q, margin_ms=margin_ms, dtype=dtype.str)
        self._kwargs.update(filter_kwargs)


# functions for API
filter = define_function_handling_dict_from_class(source_class=FilterRecording, name="filter")
bandpass_filter = define_function_handling_dict_from_class(source_class=BandpassFilterRecording, name="bandpass_filter")
notch_filter = define_function_handling_dict_from_class(source_class=NotchFilterRecording, name="notch_filter")
highpass_filter = define_function_handling_dict_from_class(source_class=HighpassFilterRecording, name="highpass_filter")


def causal_filter(
    recording,
    direction="forward",
    band=(300.0, 6000.0),
    btype="bandpass",
    filter_order=5,
    ftype="butter",
    filter_mode="sos",
    margin_ms=5.0,
    add_reflect_padding=False,
    coeff=None,
    dtype=None,
):
    """
    Generic causal filter built on top of the filter function.

    Parameters
    ----------
    recording : Recording
        The recording extractor to be re-referenced
    direction : "forward" | "backward", default: "forward"
        Direction of causal filter. The "backward" option flips the traces in time before applying the filter
        and then flips them back.
    band : float or list, default: [300.0, 6000.0]
        If float, cutoff frequency in Hz for "highpass" filter type
        If list. band (low, high) in Hz for "bandpass" filter type
    btype : "bandpass" | "highpass", default: "bandpass"
        Type of the filter
    margin_ms : float, default: 5.0
        Margin in ms on border to avoid border effect
    coeff : array | None, default: None
        Filter coefficients in the filter_mode form.
    dtype : dtype or None, default: None
        The dtype of the returned traces. If None, the dtype of the parent recording is used
    add_reflect_padding : Bool, default False
        If True, uses a left and right margin during calculation.
    filter_order : order
        The order of the filter for `scipy.signal.iirfilter`
    filter_mode :  "sos" | "ba", default: "sos"
        Filter form of the filter coefficients for `scipy.signal.iirfilter`:
        - second-order sections ("sos")
        - numerator/denominator : ("ba")
    ftype : str, default: "butter"
        Filter type for `scipy.signal.iirfilter` e.g. "butter", "cheby1".

    Returns
    -------
    filter_recording : FilterRecording
        The causal-filtered recording extractor object
    """
    assert direction in ["forward", "backward"], "Direction must be either 'forward' or 'backward'"
    return filter(
        recording=recording,
        direction=direction,
        band=band,
        btype=btype,
        filter_order=filter_order,
        ftype=ftype,
        filter_mode=filter_mode,
        margin_ms=margin_ms,
        add_reflect_padding=add_reflect_padding,
        coeff=coeff,
        dtype=dtype,
    )


bandpass_filter.__doc__ = bandpass_filter.__doc__.format(_common_filter_docs)
highpass_filter.__doc__ = highpass_filter.__doc__.format(_common_filter_docs)


def adjust_margin_ms_for_highpass(freq_min, multiplier=5):
    margin_ms = multiplier * (1000.0 / freq_min)
    return margin_ms


def adjust_margin_ms_for_notch(q, f0, multiplier=5):
    margin_ms = (multiplier / np.pi) * (q / f0) * 1000.0
    return margin_ms


def highpass_check(freq_min, margin_ms, ignore_low_freq_error=False, skip_warning=False):
    if freq_min < HIGHPASS_ERROR_THRESHOLD_HZ:
        if not ignore_low_freq_error:
            raise ValueError(
                f"The freq_min ({freq_min} Hz) is too low and may cause artifacts during chunk processing. "
                f"You can set 'ignore_low_freq_error=True' to bypass this error, but make sure you understand the implications. "
                f"It is recommended to use large chunks when processing/saving your filtered recording to minimize IO overhead."
                f"Refer to this documentation on LFP filtering and chunking artifacts for more details: "
                f"https://spikeinterface.readthedocs.io/en/latest/forhowto/plot_extract_lfps.html. "
            )
    if margin_ms == "auto":
        margin_ms = adjust_margin_ms_for_highpass(freq_min)
    else:
        auto_margin_ms = adjust_margin_ms_for_highpass(freq_min)
        if margin_ms < auto_margin_ms and not skip_warning:
            warnings.warn(
                f"The provided margin_ms ({margin_ms} ms) is smaller than the recommended margin for the given freq_min ({freq_min} Hz). "
                f"This may lead to artifacts at the edges of chunks during processing. "
                f"Consider increasing the margin_ms to at least {auto_margin_ms} ms."
            )


def fix_dtype(recording, dtype):
    """
    Fix recording dtype for preprocessing, by always returning a numpy.dtype.
    If `dtype` is not provided, the recording dtype is returned.
    If the dtype is unsigned, it raises a ValueError.

    Parameters
    ----------
    recording : BaseRecording
        The recording to fix the dtype for
    dtype : str | numpy.dtype
        A specified dtype to return as numpy.dtype

    Returns
    -------
    fixed_dtype : numpy.dtype
        The fixed numpy.dtype
    """
    if dtype is None:
        dtype = recording.get_dtype()
    dtype = np.dtype(dtype)

    # if uint --> force int
    if dtype.kind == "u":
        raise ValueError(
            "Unsigned types are not supported, since they don't interact well with "
            "various preprocessing steps. You can use "
            "`spikeinterface.preprocessing.unsigned_to_signed` to convert the recording to a signed type."
            "For more information, please see "
            "https://spikeinterface.readthedocs.io/en/stable/how_to/unsigned_to_signed.html"
        )

    return dtype
