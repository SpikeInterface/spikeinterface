"""Convolution of every column of a ``(T, C)`` array with one FIR kernel, tested against ``scipy.signal.oaconvolve``.

``oaconvolve`` recomputes the kernel's spectrum on every call. A filter applies the same kernel to every chunk of a
recording, so ``OverlapSaveConvolver`` computes the spectrum once per FFT length and reuses it. It also transforms
the channels in blocks small enough to stay in cache, and writes each block straight into the output array.
"""

import math

import numpy as np

# Bytes of signal and spectrum per channel block; 1 MB fits in the L2 cache of current cores.
_BLOCK_BYTES = 1 << 20


def _overlap_save_fft_length(signal_length, num_taps):
    """FFT length minimizing FFT work per output sample, as ``oaconvolve`` chooses it, but fast for a real FFT.

    ``oaconvolve`` allows lengths with a factor of 7 or 11, which are fast for a complex FFT and slow for ``rfft``.
    """
    import scipy.fft
    from scipy.special import lambertw

    whole = int(scipy.fft.next_fast_len(signal_length, real=True))
    if num_taps == 1 or num_taps >= signal_length / 2:
        return whole
    overlap = num_taps - 1
    optimal = -overlap * lambertw(-1 / (2 * math.e * overlap), k=-1).real
    return min(whole, int(scipy.fft.next_fast_len(math.ceil(optimal), real=True)))


class OverlapSaveConvolver:
    """Convolve the columns of 2D arrays with one kernel, caching the kernel's spectrum.

    ``convolver(traces, out)`` writes ``oaconvolve(traces, kernel[:, None], mode="valid", axes=0)`` into ``out``,
    which has ``len(traces) - len(kernel) + 1`` rows. Integer ``out`` receives the result rounded. The computation is
    in float32 for input of at most 16 bits, and in float64 otherwise.

    Parameters
    ----------
    kernel : array-like
        Kernel of shape ``(num_taps,)``.
    """

    def __init__(self, kernel):
        self.kernel = np.asarray(kernel, dtype=np.float64)
        if self.kernel.ndim != 1 or self.kernel.size == 0:
            raise ValueError(f"kernel must have shape (num_taps,), got {self.kernel.shape}")
        # Keyed by FFT length and dtype. Two threads missing at once compute the same spectrum, which is harmless.
        self._spectra = {}

    def _get_spectrum(self, fft_length, real_dtype):
        import scipy.fft

        key = (fft_length, real_dtype)
        spectrum = self._spectra.get(key)
        if spectrum is None:
            complex_dtype = np.result_type(real_dtype, np.complex64)
            spectrum = scipy.fft.rfft(self.kernel, n=fft_length).astype(complex_dtype)[:, np.newaxis]
            self._spectra[key] = spectrum
        return spectrum

    def __call__(self, traces, out):
        import scipy.fft

        num_taps = self.kernel.size
        num_out, num_channels = traces.shape[0] - num_taps + 1, traces.shape[1]
        if out.shape != (num_out, num_channels):
            raise ValueError(f"out must have shape {(num_out, num_channels)}, got {out.shape}")
        if num_out <= 0 or num_channels == 0:
            return out

        real_dtype = np.result_type(traces.dtype, np.float32)
        fft_length = _overlap_save_fft_length(traces.shape[0], num_taps)
        step = fft_length - num_taps + 1
        spectrum_kernel = self._get_spectrum(fft_length, real_dtype)
        # The real block and its half-length complex spectrum take two real values per sample.
        block_channels = max(1, _BLOCK_BYTES // (2 * real_dtype.itemsize * fft_length))
        round_to_integer = np.issubdtype(out.dtype, np.integer)

        buffer = np.empty((fft_length, min(block_channels, num_channels)), dtype=real_dtype)
        for c0 in range(0, num_channels, block_channels):
            c1 = min(num_channels, c0 + block_channels)
            block = buffer[:, : c1 - c0]
            for t0 in range(0, num_out, step):
                num_block_out = min(step, num_out - t0)
                num_block_in = num_block_out + num_taps - 1
                block[:num_block_in] = traces[t0 : t0 + num_block_in, c0:c1]
                block[num_block_in:] = 0
                spectrum = scipy.fft.rfft(block, axis=0)
                spectrum *= spectrum_kernel
                # The first num_taps - 1 samples of each circular convolution wrap around and are discarded.
                result = scipy.fft.irfft(spectrum, n=fft_length, axis=0, overwrite_x=True)
                valid = result[num_taps - 1 : num_taps - 1 + num_block_out]
                if round_to_integer:
                    np.rint(valid, out=valid)
                out[t0 : t0 + num_block_out, c0:c1] = valid
        return out
