from spikeinterface.core.generate import InjectTemplatesRecording


def analyse_residual(
    analyzer,
    detect_peaks_kwargs=dict(
        method="locally_exclusive",
        peak_sign="both",
        detect_threshold=6.0,
    ),
    **job_kwargs,
):
    """
    This create the residual by removing each spike from the recording.
    This take in account the spike amplitude scaling, analyzer need "amplitude_scalings" extensions.
    Then a peak detector is run on this residual traces and then number of peaks can be analyzed (the less the better).

    This residual is not perfect at the moment because it do not take in the account the jitter per spikes
    and so the residual can be high for high amplitude when there is a inherent jitter per spike.

    Parameters
    ----------
    analyzer : SortingAnalyzer

    Returns
    -------
    residual : Recording
        The residual
    peaks : np.array
        The peaks vector detected on the residual.

    """
    from spikeinterface.sortingcomponents.peak_detection import detect_peaks

    residual = make_residual_recording(analyzer)

    peaks = detect_peaks(residual, **detect_peaks_kwargs, **job_kwargs)

    return residual, peaks


def make_residual_recording(analyzer):
    """
    This make a lazy recording residual from an analyzer.

    Parameters
    ----------
    analyzer : SortingAnalyzer

    Returns
    -------
    residual : Recording
        The residual
    """

    templates = analyzer.get_extension("templates").get_templates(outputs="Templates")
    neg_templates_array = templates.templates_array.copy()
    neg_templates_array *= -1
    if templates.is_in_uV and analyzer.recording.has_scaleable_traces():
        # the traces of the parent recording are in raw units
        neg_templates_array = neg_templates_array / analyzer.recording.get_channel_gains()

    amplitude_factor = analyzer.get_extension("amplitude_scalings").get_data()

    residual = InjectTemplatesRecording(
        analyzer.sorting,
        neg_templates_array,
        nbefore=templates.nbefore,
        parent_recording=analyzer.recording,
        amplitude_factor=amplitude_factor,
    )
    residual.name = "ResidualRecording"

    return residual
