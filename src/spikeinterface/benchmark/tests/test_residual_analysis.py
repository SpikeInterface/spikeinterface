from spikeinterface.core import create_sorting_analyzer, generate_ground_truth_recording
from spikeinterface.sortingcomponents.peak_detection import detect_peaks

from spikeinterface.benchmark import analyse_residual

job_kwargs = dict(n_jobs=1, progress_bar=False)


def test_analyse_residual():
    recording, sorting = generate_ground_truth_recording(durations=[10.0], num_channels=8, num_units=4, seed=0)
    analyzer = create_sorting_analyzer(sorting, recording, sparse=False)
    analyzer.compute(["random_spikes", "templates", "noise_levels"])
    analyzer.compute("amplitude_scalings", handle_collisions=False, **job_kwargs)
    _, residual_peaks = analyse_residual(analyzer, **job_kwargs)

    # most of the peaks are removed with the spikes of the sorting
    peaks = detect_peaks(
        recording,
        method="locally_exclusive",
        method_kwargs=dict(peak_sign="both", detect_threshold=6.0),
        job_kwargs=job_kwargs,
    )
    assert residual_peaks.size < 0.1 * peaks.size


if __name__ == "__main__":
    test_analyse_residual()
