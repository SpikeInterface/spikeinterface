import pytest

import numpy as np

from spikeinterface.core import Templates, ms_to_samples
from spikeinterface.core.generate import (
    generate_ground_truth_recording,
    generate_sorting,
    generate_templates,
    generate_unit_locations,
)
from spikeinterface.preprocessing.motion import correct_motion
from spikeinterface.generation.hybrid_tools import (
    estimate_templates_from_recording,
    generate_hybrid_recording,
    relocate_templates,
)


def _make_templates(num_units=10, num_channels=16, ms_before=1.0, ms_after=3.0, seed=0):
    """Helper to build a Templates object (with probe) from a generated recording."""
    rec, _ = generate_ground_truth_recording(
        sampling_frequency=20000, durations=[5], num_channels=num_channels, seed=seed
    )
    channel_locations = rec.get_channel_locations()
    unit_locations = generate_unit_locations(num_units, channel_locations=channel_locations, seed=seed)
    templates_array = generate_templates(
        channel_locations, unit_locations, rec.sampling_frequency, ms_before, ms_after, seed=seed
    )
    nbefore = ms_to_samples(ms_before, rec.sampling_frequency)
    templates = Templates(templates_array, rec.sampling_frequency, nbefore, True, None, None, None, rec.get_probe())
    return templates


def test_generate_hybrid_no_motion():
    rec, _ = generate_ground_truth_recording(sampling_frequency=20000, seed=0)
    hybrid, _ = generate_hybrid_recording(rec, seed=0)
    assert rec.get_num_channels() == hybrid.get_num_channels()
    assert rec.get_num_frames() == hybrid.get_num_frames()
    assert rec.get_num_segments() == hybrid.get_num_segments()
    assert np.array_equal(rec.get_channel_locations(), hybrid.get_channel_locations())


def test_generate_hybrid_with_sorting():
    gt_sorting = generate_sorting(durations=[10], num_units=20, sampling_frequency=20000, seed=0)
    rec, _ = generate_ground_truth_recording(durations=[10], sampling_frequency=20000, sorting=gt_sorting, seed=0)
    hybrid, sorting_hybrid = generate_hybrid_recording(rec, sorting=gt_sorting)
    assert rec.get_num_channels() == hybrid.get_num_channels()
    assert rec.get_num_frames() == hybrid.get_num_frames()
    assert rec.get_num_segments() == hybrid.get_num_segments()
    assert np.array_equal(rec.get_channel_locations(), hybrid.get_channel_locations())
    assert sorting_hybrid.get_num_units() == hybrid.drifting_templates.num_units


def test_generate_hybrid_motion():
    rec, _ = generate_ground_truth_recording(sampling_frequency=20000, durations=[10], num_channels=16, seed=0)
    _, motion_info = correct_motion(
        rec,
        output_motion_info=True,
        preset="nonrigid_fast_and_accurate",
        estimate_motion_kwargs={"win_step_um": 20, "win_scale_um": 20},
    )
    motion = motion_info["motion"]
    hybrid, sorting_hybrid = generate_hybrid_recording(rec, motion=motion, seed=0)
    assert rec.get_num_channels() == hybrid.get_num_channels()
    assert rec.get_num_frames() == hybrid.get_num_frames()
    assert rec.get_num_segments() == hybrid.get_num_segments()
    assert np.array_equal(rec.get_channel_locations(), hybrid.get_channel_locations())
    assert sorting_hybrid.get_num_units() == len(hybrid.drifting_templates.unit_ids)


def test_generate_hybrid_from_templates():
    num_units = 10
    ms_before = 2
    ms_after = 4
    rec, _ = generate_ground_truth_recording(sampling_frequency=20000, seed=0)
    channel_locations = rec.get_channel_locations()
    unit_locations = generate_unit_locations(num_units, channel_locations=channel_locations, seed=0)
    templates_array = generate_templates(
        channel_locations, unit_locations, rec.sampling_frequency, ms_before, ms_after, seed=0
    )
    nbefore = ms_to_samples(ms_before, rec.sampling_frequency)
    templates = Templates(templates_array, rec.sampling_frequency, nbefore, True, None, None, None, rec.get_probe())
    hybrid, sorting_hybrid = generate_hybrid_recording(rec, templates=templates, relocate_units=False, seed=0)
    # use allclose (not array_equal): interpolation onto the target probe introduces platform-dependent
    # float noise (e.g. macOS Accelerate BLAS), even though the templates are injected at their own locations
    assert np.allclose(hybrid.drifting_templates.templates_array, templates.templates_array)
    assert rec.get_num_channels() == hybrid.get_num_channels()
    assert rec.get_num_frames() == hybrid.get_num_frames()
    assert rec.get_num_segments() == hybrid.get_num_segments()
    assert np.array_equal(rec.get_channel_locations(), hybrid.get_channel_locations())
    assert sorting_hybrid.get_num_units() == num_units


def test_relocate_templates_correctness():
    # place units near the middle of the probe so a moderate displacement stays on the probe
    # (no border clipping), then check the templates are physically moved along the depth axis
    # by an amount within [min_displacement, max_displacement].
    rec, _ = generate_ground_truth_recording(sampling_frequency=20000, durations=[5], num_channels=16, seed=0)
    channel_locations = rec.get_channel_locations()
    unit_locations = np.array(
        [[0.0, 60.0, 10.0], [20.0, 80.0, 10.0], [0.0, 70.0, 10.0], [20.0, 50.0, 10.0], [0.0, 90.0, 10.0]]
    )
    num_units = len(unit_locations)
    templates_array = generate_templates(channel_locations, unit_locations, rec.sampling_frequency, 1.0, 3.0, seed=0)
    nbefore = ms_to_samples(1.0, rec.sampling_frequency)
    templates = Templates(templates_array, rec.sampling_frequency, nbefore, True, None, None, None, rec.get_probe())

    min_displacement, max_displacement = 10.0, 20.0
    relocated = relocate_templates(
        templates,
        min_displacement=min_displacement,
        max_displacement=max_displacement,
        favor_borders=False,
        margin=0.0,
        seed=0,
    )

    # energy-weighted center of mass of each template, per axis
    locs = templates.get_channel_locations()

    def center_of_mass(tmp):
        weights = np.ptp(tmp.templates_array, axis=1)  # (num_units, num_channels)
        com_x = (weights * locs[:, 0]).sum(axis=1) / weights.sum(axis=1)
        com_y = (weights * locs[:, 1]).sum(axis=1) / weights.sum(axis=1)
        return com_x, com_y

    com_x_before, com_y_before = center_of_mass(templates)
    com_x_after, com_y_after = center_of_mass(relocated)

    depth_shift = np.abs(com_y_after - com_y_before)
    lateral_shift = np.abs(com_x_after - com_x_before)

    # allow a small tolerance for interpolation smearing onto discrete channels
    tol = 2.0
    assert np.all(depth_shift >= min_displacement - tol)
    assert np.all(depth_shift <= max_displacement + tol)
    # the move is along the depth ("y") direction only
    assert np.all(lateral_shift < 1.0)


def test_generate_hybrid_relocate_units():
    templates = _make_templates(num_units=10)
    rec, _ = generate_ground_truth_recording(sampling_frequency=20000, durations=[10], num_channels=16, seed=0)
    hybrid, sorting_hybrid = generate_hybrid_recording(rec, templates=templates, relocate_units=True, seed=0)
    assert rec.get_num_channels() == hybrid.get_num_channels()
    assert rec.get_num_frames() == hybrid.get_num_frames()
    assert sorting_hybrid.get_num_units() == templates.num_units


def test_generate_hybrid_with_unit_locations():
    num_units = 10
    templates = _make_templates(num_units=num_units)
    rec, _ = generate_ground_truth_recording(sampling_frequency=20000, durations=[10], num_channels=16, seed=0)
    # margin_um=0 keeps unit_locations within the (small) probe's footprint, so relocation stays interpolatable
    unit_locations = generate_unit_locations(
        num_units, channel_locations=rec.get_channel_locations(), margin_um=0, seed=1
    )
    hybrid, sorting_hybrid = generate_hybrid_recording(rec, templates=templates, unit_locations=unit_locations, seed=0)
    assert sorting_hybrid.get_num_units() == num_units
    assert np.array_equal(sorting_hybrid.get_property("gt_unit_locations"), unit_locations)


def test_generate_hybrid_reproducible():
    # the seed must propagate to the internal generate_unit_locations() call so that two calls
    # with the same seed produce identical recordings (default path, templates auto-generated).
    rec, _ = generate_ground_truth_recording(sampling_frequency=20000, durations=[5], num_channels=16, seed=0)
    hybrid_a, _ = generate_hybrid_recording(rec, seed=0)
    hybrid_b, _ = generate_hybrid_recording(rec, seed=0)
    traces_a = hybrid_a.get_traces(start_frame=0, end_frame=2000)
    traces_b = hybrid_b.get_traces(start_frame=0, end_frame=2000)
    assert np.array_equal(traces_a, traces_b)


@pytest.mark.skip("Spykingcircus2 is not stable enought for estimating templates from recording")
def test_estimate_templates_from_recording(create_cache_folder):
    cache_folder = create_cache_folder
    rec, _ = generate_ground_truth_recording(num_units=10, sampling_frequency=20000, seed=0)
    templates = estimate_templates_from_recording(
        rec, run_sorter_kwargs=dict(folder=cache_folder / "sc", remove_existing_folder=True)
    )
    assert len(templates.templates_array) > 0


if __name__ == "__main__":
    from pathlib import Path

    cache_folder = Path(__file__).resolve().parents[4] / "cache_folder" / "generation"

    # test_generate_hybrid_no_motion()
    # test_generate_hybrid_motion()
    test_estimate_templates_from_recording(cache_folder)
    # test_generate_hybrid_with_sorting()
