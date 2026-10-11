import pytest

from spikeinterface.core.testing import check_recordings_equal
from spikeinterface.core import create_sorting_analyzer, aggregate_channels
from spikeinterface.generation import generate_recording, generate_ground_truth_recording
from spikeinterface.preprocessing import (
    apply_preprocessing_pipeline,
    preprocessor_dict,
    whiten,
    detect_and_remove_bad_channels,
    bandpass_filter,
    common_reference,
    notch_filter,
)
from spikeinterface.preprocessing.pipeline import (
    pp_names_to_functions,
    get_preprocessing_list_from_file,
    get_preprocessing_list_from_analyzer,
)


def test_pipeline_equiv_to_step():
    """
    For each preprocessing step, we create a preprocessed recording using 1) the apply_pipline function
    2) the preprocessor classes. We test that the two outputs are equal when the input is either
    a recording or a dict of recording.
    """

    single_group_rec = generate_recording(durations=[1])

    rec_groups = generate_recording(durations=[1])
    rec_groups.set_property(key="group", values=[0, 1])

    # Set some properties that some of the preprocessing steps rely on
    single_group_rec.set_property("gain_to_physical_unit", [2.0, 1.5])
    single_group_rec.set_property("offset_to_physical_unit", [0.0, 1.0])
    single_group_rec.set_property("gain_to_uV", [2.0, 1.5])
    single_group_rec.set_property("offset_to_uV", [0.0, 1.0])

    rec_groups.set_property("gain_to_physical_unit", [2.0, 1.5])
    rec_groups.set_property("offset_to_physical_unit", [0.0, 1.0])
    rec_groups.set_property("gain_to_uV", [2.0, 1.5])
    rec_groups.set_property("offset_to_uV", [0.0, 1.0])

    for rec in [single_group_rec, rec_groups.split_by("group")]:
        for _, pp_wrapper in preprocessor_dict.items():
            pp_name = pp_wrapper.__name__
            pp_class = pp_names_to_functions[pp_name]

            # each of these methods require a more bespoke recording, or a deep learning model
            if pp_name in [
                "phase_shift",
                "deepinterpolate",
                "highpass_spatial_filter",
                "unsigned_to_signed",
                "interpolate_bad_channels",
                "drop_page_cache",
            ]:
                continue

            pp_dict = {pp_name: {}}

            if pp_name in [
                "normalize_by_quantile",
                "center",
                "zscore",
                "whiten",
                "detect_and_remove_bad_channels",
                "detect_and_interpolate_bad_channels",
                "detect_and_remove_artifacts",
            ]:  # These steps aren't deterministic (because they sample random chunks),
                # so make sure that both pipeline and class get the same seed.
                pp_dict[pp_name] = {"seed": 1205}
                pp_rec_from_class = pp_class(rec, seed=1205)
            elif pp_name == "blank_saturation":
                pp_dict[pp_name] = {"abs_threshold": 1.0}
                pp_rec_from_class = pp_class(rec, abs_threshold=1.0)
            elif pp_name == "silence_periods":
                pp_dict[pp_name] = {"list_periods": [(0, 0.5)]}
                pp_rec_from_class = pp_class(rec, list_periods=[(0, 0.5)])
            elif pp_name == "remove_artifacts":
                pp_dict[pp_name] = {"list_triggers": [0.5]}
                pp_rec_from_class = pp_class(rec, list_triggers=[0.5])
            elif pp_name == "fir_filter":
                pp_dict[pp_name] = {"taps": [0.25, 0.5, 0.25]}
                pp_rec_from_class = pp_class(rec, taps=[0.25, 0.5, 0.25])
            elif pp_name == "zero_channel_pad":
                pp_dict[pp_name] = {"num_channels": 2}
                pp_rec_from_class = pp_class(rec, num_channels=2)
            elif pp_name == "resample":
                pp_dict[pp_name] = {"resample_rate": 10_000}
                pp_rec_from_class = pp_class(rec, resample_rate=10_000)
            elif pp_name == "decimate":
                pp_dict[pp_name] = {"decimation_factor": 2}
                pp_rec_from_class = pp_class(rec, decimation_factor=2)
            elif pp_name == "filter":
                pp_dict[pp_name] = {"margin_ms": 5.0}
                pp_rec_from_class = pp_class(rec, margin_ms=5.0)
            else:
                pp_rec_from_class = pp_class(rec)

            pp_rec_from_pipeline = apply_preprocessing_pipeline(rec, pp_dict)

            if isinstance(pp_rec_from_pipeline, dict):
                check_recordings_equal(pp_rec_from_pipeline[0], pp_rec_from_class[0])
                check_recordings_equal(pp_rec_from_pipeline[1], pp_rec_from_class[1])
            else:
                check_recordings_equal(pp_rec_from_pipeline, pp_rec_from_class)


def test_three_preprocessing_steps():
    """
    Apply three preprocessing steps using the `apply_pipline` function and doing
    so directly, then check the results are identical.
    """

    rec = generate_recording(durations=[1])

    pipeline_dict = {
        "common_reference": {},
        "bandpass_filter": {},
        "whiten": {"seed": 1205},
    }

    pp_rec_from_pipeline = apply_preprocessing_pipeline(rec, pipeline_dict)
    pp_rec_from_functions = whiten(bandpass_filter(common_reference(rec)), seed=1205)

    check_recordings_equal(pp_rec_from_pipeline, pp_rec_from_functions)

    rec_groups = generate_recording(durations=[1])
    rec_groups.set_property(key="group", values=[0, 1])
    dict_of_recs = rec_groups.split_by("group")

    pp_list_of_recs_from_pipeline = apply_preprocessing_pipeline(dict_of_recs, pipeline_dict)
    pp_list_of_recs_from_functions = whiten(bandpass_filter(common_reference(dict_of_recs)), seed=1205)

    check_recordings_equal(pp_list_of_recs_from_pipeline[0], pp_list_of_recs_from_functions[0])
    check_recordings_equal(pp_list_of_recs_from_pipeline[1], pp_list_of_recs_from_functions[1])


def test_kwargs_are_propagated():
    """
    Apply a preprocessing step, `bandpass_filter`, with default kwargs and non-default
    kwargs and check that arguments are propagated as expected.
    """

    rec = generate_recording(durations=[1])
    pipeline_dict = {"bandpass_filter": {}}

    bp_rec_default = apply_preprocessing_pipeline(rec, pipeline_dict)

    kwargs = bp_rec_default._kwargs
    assert kwargs["freq_min"] == 300.0

    pipeline_dict_non_default = {"bandpass_filter": {"freq_min": 500.0}}

    bp_rec_non_default = apply_preprocessing_pipeline(rec, pipeline_dict_non_default)
    non_default_kwargs = bp_rec_non_default._kwargs

    assert non_default_kwargs["freq_min"] == 500.0


def test_loading_provenance(create_cache_folder):
    """
    Makes a preprocessed recording using a Pipeline and saves it. Then reloads the preprocessed
    recording using `get_preprocessing_list_from_file`, either ignoring or applying the
    precomputed kwargs. These reloaded recordings should be the same as the original preprocessed
    recording.
    """

    cache_folder = create_cache_folder / "preprocessed_rec_for_pipeline"

    rec, _ = generate_ground_truth_recording(seed=0, num_channels=6)
    rec = rec.save(folder=cache_folder / "recording_provenance")
    pp_rec = detect_and_remove_bad_channels(
        bandpass_filter(common_reference(rec, operator="average")),
        noisy_channel_threshold=0.3,
        # this seed is for detect_bad_channels_kwargs this ensure the same random_chunk_kwargs
        # when several run
        seed=2205,
    )
    pp_rec.save(folder=cache_folder / "preprocessed_recording")

    loaded_pp_list = get_preprocessing_list_from_file(cache_folder / "preprocessed_recording" / "provenance.json")

    pipeline_rec_applying_precomputed_kwargs = apply_preprocessing_pipeline(
        rec,
        loaded_pp_list,
        apply_precomputed_kwargs=True,
    )
    pipeline_rec_ignoring_precomputed_kwargs = apply_preprocessing_pipeline(
        rec, loaded_pp_list, apply_precomputed_kwargs=False
    )

    check_recordings_equal(pipeline_rec_applying_precomputed_kwargs, pp_rec)
    check_recordings_equal(pipeline_rec_ignoring_precomputed_kwargs, pp_rec)


def test_loading_from_analyzer(create_cache_folder):
    """
    Tests the `get_preprocessing_list_from_analyzer` function, which constructs a preprocessing pipeline
    list from a saved sorting analyzer (either binary folder or zarr). This test creates a preprocessed recording,
    uses this to create a sorting analyzer and saves binary and zarr versions of the analyzer. Then we generate
    the preprocessing dict from the analyzer, and apply it to the original recording to check that it's the same
    as the preprocessed recording made earlier.
    """

    cache_folder = create_cache_folder
    recording, sorting = generate_ground_truth_recording()
    # Make it JSON-serializable by saving it to a folder and reloading it
    recording = recording.save(folder=cache_folder / "recording")

    preprocessing_dict = {"common_reference": {}, "highpass_filter": {"freq_min": 301.0}}
    pp_recording = apply_preprocessing_pipeline(recording, preprocessing_dict)

    analyzer_binary_folder = cache_folder / "binary_format"
    _ = create_sorting_analyzer(
        sorting=sorting, recording=pp_recording, format="binary_folder", folder=analyzer_binary_folder
    )
    pp_list_from_binary = get_preprocessing_list_from_analyzer(analyzer_binary_folder)
    pp_recording_from_binary = apply_preprocessing_pipeline(recording, pp_list_from_binary)
    check_recordings_equal(pp_recording, pp_recording_from_binary)

    analyzer_zarr_folder = cache_folder / "zarr_format.zarr"
    _ = create_sorting_analyzer(sorting=sorting, recording=pp_recording, format="zarr", folder=analyzer_zarr_folder)
    pp_list_from_zarr = get_preprocessing_list_from_analyzer(analyzer_zarr_folder)
    pp_recording_from_zarr = apply_preprocessing_pipeline(recording, pp_list_from_zarr)
    check_recordings_equal(pp_recording, pp_recording_from_zarr)


@pytest.mark.parametrize("dump_format", ["json", "pkl"])
def test_loading_provenance_with_repeated_and_aggregated_steps(create_cache_folder, dump_format):
    """
    The steps read from a file keep their order when a preprocessor is used twice, and the steps applied
    to each group of an aggregated recording are kept once. Different steps per group raise an error.
    """
    folder = create_cache_folder / f"pipeline_repeated_steps_{dump_format}"
    rec = generate_recording(num_channels=4, durations=[1], seed=0).save(folder=folder / "rec")
    rec.set_property("group", [0, 0, 1, 1])

    def dump_and_load(recording, name):
        dump_file = folder / f"{name}.{dump_format}"
        if dump_format == "json":
            recording.dump_to_json(dump_file)
        else:
            recording.dump_to_pickle(dump_file)
        return get_preprocessing_list_from_file(dump_file)

    repeated_rec = notch_filter(bandpass_filter(notch_filter(rec, freq=50.0)), freq=100.0)
    pp_list = dump_and_load(repeated_rec, "repeated")
    assert [(step["name"], step["params"].get("freq")) for step in pp_list] == [
        ("notch_filter", 50.0),
        ("bandpass_filter", None),
        ("notch_filter", 100.0),
    ]
    check_recordings_equal(apply_preprocessing_pipeline(rec, pp_list), repeated_rec)

    aggregated_rec = common_reference(
        aggregate_channels({group: bandpass_filter(sub_rec) for group, sub_rec in rec.split_by("group").items()})
    )
    pp_list = dump_and_load(aggregated_rec, "aggregated")
    assert [step["name"] for step in pp_list] == ["bandpass_filter", "common_reference"]
    check_recordings_equal(apply_preprocessing_pipeline(rec, pp_list), aggregated_rec)

    sub_recs = rec.split_by("group")
    different_steps_rec = aggregate_channels([bandpass_filter(sub_recs[0]), notch_filter(sub_recs[1], freq=50.0)])
    with pytest.raises(ValueError, match="different preprocessing steps"):
        dump_and_load(different_steps_rec, "different_steps")


def test_pipeline_recording_arg_substitution(create_cache_folder):
    """
    Tests that if a preprocessing step in the pipeline has an argument that is a string of the form "pipeline[preprocessor_name]",
    then this string is replaced by the recording output by the preprocessor with name "preprocessor_name". This allows users to
    use outputs of previous preprocessors as arguments for later preprocessors in the same pipeline.
    """
    from spikeinterface.preprocessing.filter import BandpassFilterRecording
    from spikeinterface.preprocessing.common_reference import CommonReferenceRecording
    from spikeinterface.preprocessing.detect_artifacts import DetectAndRemoveArtifactsRecording

    rec = generate_recording(durations=[1])

    # "recording" argument is protected, as it is the default argument for the recording to preprocess
    pipeline_dict_wrong = {
        "common_reference": {},
        "bandpass_filter": {"recording": "pipeline[raw]"},
    }
    with pytest.raises(ValueError):
        pp_rec_from_pipeline = apply_preprocessing_pipeline(rec, pipeline_dict_wrong)

    # The argument using the pipeline substitution must be a string with "recording" as substring
    pipeline_dict_wrong2 = {
        "common_reference": {},
        "bandpass_filter": {"freq_min": "pipeline[raw]"},
    }
    with pytest.raises(ValueError):
        pp_rec_from_pipeline = apply_preprocessing_pipeline(rec, pipeline_dict_wrong2)

    # Correct usage: the "recording_to_detect" argument for the "detect_and_remove_artifacts" step is set to be the
    # output of the "bandpass_filter" step, which is correctly substituted when applying the pipeline.
    # The "recording" argument for the "detect_and_remove_artifacts" step should be set to the output of the
    # "common_reference" step, as this is the last preprocessor in the pipeline before it.
    pipeline_dict_correct = {
        "bandpass_filter": {},
        "common_reference": {},
        "detect_and_remove_artifacts": {"recording_to_detect": "pipeline[bandpass_filter]"},
    }
    pp_rec_from_pipeline = apply_preprocessing_pipeline(rec, pipeline_dict_correct)
    # Check that the recording argument for detect step is common ref,
    # and that the recording_to_detect argument for detect_and_remove_artifacts is also the output of bandpass_filter
    assert isinstance(pp_rec_from_pipeline._kwargs["recording_to_detect"], BandpassFilterRecording)
    assert isinstance(pp_rec_from_pipeline._kwargs["recording"], CommonReferenceRecording)
    assert isinstance(pp_rec_from_pipeline, DetectAndRemoveArtifactsRecording)

    # Test dumping the pipeline to pickle and loading it back with the correct substitution still works
    pp_rec_from_pipeline.dump_to_pickle(create_cache_folder / "pipeline_substitution_test.pkl")
    pp_rec_from_pkl = get_preprocessing_list_from_file(create_cache_folder / "pipeline_substitution_test.pkl")
    pp_rec_from_pipeline_substitution = apply_preprocessing_pipeline(
        rec, pp_rec_from_pkl, apply_precomputed_kwargs=True
    )
    assert isinstance(pp_rec_from_pipeline_substitution._kwargs["recording_to_detect"], BandpassFilterRecording)
    assert isinstance(pp_rec_from_pipeline_substitution._kwargs["recording"], CommonReferenceRecording)
    assert isinstance(pp_rec_from_pipeline_substitution, DetectAndRemoveArtifactsRecording)
    check_recordings_equal(pp_rec_from_pipeline, pp_rec_from_pipeline_substitution)


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    tmp_folder = Path(tempfile.mkdtemp())
    test_loading_provenance(tmp_folder)
