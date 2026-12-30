import pytest


from spikeinterface.benchmark.tests.common_benchmark_testing import make_dataset

from spikeinterface.benchmark import analyse_residual, make_residual_recording
from spikeinterface.core import create_sorting_analyzer, generate_ground_truth_recording
from spikeinterface.preprocessing import scale

job_kwargs = dict(n_jobs=-1, progress_bar=True)


@pytest.mark.skip()
def test_analyse_residual():
    _, _, analyzer = make_dataset()
    if not analyzer.has_extension("amplitude_scalings"):
        analyzer.compute("amplitude_scalings", **job_kwargs)
    print(analyzer)
    residual, peaks = analyse_residual(analyzer, **job_kwargs)
    # print(residual)
    # print(peaks)


def test_make_residual_recording_with_gain():
    recording, sorting = generate_ground_truth_recording(durations=[10.0], num_channels=8, num_units=4, seed=0)

    # same traces in uV, stored with different gains
    residual_traces = []
    for gain in (1.0, 0.195):
        raw_recording = scale(recording, gain=1 / gain, dtype="float32")
        raw_recording.set_channel_gains(gain)
        raw_recording.set_channel_offsets(0.0)
        analyzer = create_sorting_analyzer(sorting, raw_recording, sparse=False)
        analyzer.compute(["random_spikes", "templates"])
        analyzer.compute("amplitude_scalings", handle_collisions=False)
        residual_traces.append(make_residual_recording(analyzer).get_traces(return_in_uV=True))

    assert abs(residual_traces[0] - residual_traces[1]).max() < 0.01


if __name__ == "__main__":
    test_analyse_residual()
