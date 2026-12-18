import pytest

from spikeinterface.curation import unitrefine_label_units
from spikeinterface.metrics import get_template_metric_list


def test_unitrefine_label_units_hf(sorting_analyzer_for_unitrefine_curation):
    """Test the `unitrefine_label_units` function."""
    sorting_analyzer_for_unitrefine_curation.compute(
        {
            "spike_amplitudes": {},
            "template_metrics": {"metric_names": get_template_metric_list()},
            "quality_metrics": {},
        }
    )

    # test passing both classifiers
    labels = unitrefine_label_units(
        sorting_analyzer_for_unitrefine_curation,
        noise_neural_classifier="SpikeInterface/UnitRefine_noise_neural_classifier_lightweight",
        sua_mua_classifier="SpikeInterface/UnitRefine_sua_mua_classifier_lightweight",
    )

    assert "unitrefine_label" in labels.columns
    assert "unitrefine_probability" in labels.columns
    assert labels.shape[0] == len(sorting_analyzer_for_unitrefine_curation.sorting.unit_ids)

    # test only noise neural classifier
    labels = unitrefine_label_units(
        sorting_analyzer_for_unitrefine_curation,
        noise_neural_classifier="SpikeInterface/UnitRefine_noise_neural_classifier_lightweight",
        sua_mua_classifier=None,
    )

    assert "unitrefine_label" in labels.columns
    assert "unitrefine_probability" in labels.columns
    assert labels.shape[0] == len(sorting_analyzer_for_unitrefine_curation.sorting.unit_ids)

    # test only sua mua classifier
    labels = unitrefine_label_units(
        sorting_analyzer_for_unitrefine_curation,
        noise_neural_classifier=None,
        sua_mua_classifier="SpikeInterface/UnitRefine_sua_mua_classifier_lightweight",
    )

    assert "unitrefine_label" in labels.columns
    assert "unitrefine_probability" in labels.columns
    assert labels.shape[0] == len(sorting_analyzer_for_unitrefine_curation.sorting.unit_ids)

    # test passing none
    with pytest.raises(ValueError):
        _ = unitrefine_label_units(
            sorting_analyzer_for_unitrefine_curation,
            noise_neural_classifier=None,
            sua_mua_classifier=None,
        )

    # test warnings when unexpected labels are returned
    with pytest.warns(UserWarning):
        _ = unitrefine_label_units(
            sorting_analyzer_for_unitrefine_curation,
            noise_neural_classifier="SpikeInterface/UnitRefine_sua_mua_classifier_lightweight",
            sua_mua_classifier=None,
        )

    with pytest.warns(UserWarning):
        _ = unitrefine_label_units(
            sorting_analyzer_for_unitrefine_curation,
            noise_neural_classifier=None,
            sua_mua_classifier="SpikeInterface/UnitRefine_noise_neural_classifier_lightweight",
        )


def test_unitrefine_label_units_with_local_models(sorting_analyzer_for_unitrefine_curation, trained_pipeline_path):
    # test with trained local models
    sorting_analyzer_for_unitrefine_curation.compute(
        "template_metrics", metric_names=["half_width", "peak_to_trough_duration", "number_of_peaks"]
    )
    sorting_analyzer_for_unitrefine_curation.compute("quality_metrics")

    # test passing model folder
    _ = unitrefine_label_units(
        sorting_analyzer_for_unitrefine_curation,
        noise_neural_classifier=trained_pipeline_path,
    )

    # test passing model folder
    _ = unitrefine_label_units(
        sorting_analyzer_for_unitrefine_curation,
        noise_neural_classifier=trained_pipeline_path / "best_model.skops",
    )
