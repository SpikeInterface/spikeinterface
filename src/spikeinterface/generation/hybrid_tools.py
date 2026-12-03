import warnings
from typing import Literal

import numpy as np

from spikeinterface.core import BaseRecording, BaseSorting, Templates, ms_to_samples
from spikeinterface.core.core_tools import _ensure_seed
from spikeinterface.core.generate import (
    generate_unit_locations,
    generate_sorting,
    synthesize_amplitude_factor,
)

from spikeinterface.core.motion import Motion
from spikeinterface.generation.drift_tools import (
    InjectDriftingTemplatesRecording,
    check_relocation_within_source_hull,
    generate_drifting_templates_by_interpolation,
    generate_drifting_templates_synthetic,
    make_linear_displacement,
    move_all_dense_templates_by_displacement,
)


def estimate_templates_from_recording(
    recording: BaseRecording,
    ms_before: float = 2,
    ms_after: float = 2,
    sorter_name: str = "spykingcircus2",
    run_sorter_kwargs: dict | None = None,
    job_kwargs: dict | None = None,
):
    """
    Get dense templates from a recording. Internally, SpyKING CIRCUS 2 is used by default
    with the only twist that the template matching step is not launched. Instead, a Template
    object is returned based on the results of the clustering. Other sorters can be invoked
    with the `sorter_name` and `run_sorter_kwargs` parameters.

    Parameters
    ----------
    recording : BaseRecording
        The recording to get templates from.
    ms_before : float
        The time before peaks of templates.
    ms_after : float
        The time after peaks of templates.
    sorter_name : str
        The sorter to be used in order to get some fast clustering.
    run_sorter_kwargs : dict
        The parameters to provide to the run_sorter function of spikeinterface.
    job_kwargs : dict
        The job keyword arguments to be used in the estimation of the templates.

    Returns
    -------
    templates: Templates
        The estimated templates
    """
    from spikeinterface.core.waveform_tools import estimate_templates
    from spikeinterface.sorters.runsorter import run_sorter

    if sorter_name == "spykingcircus2":
        if "matching" not in run_sorter_kwargs:
            run_sorter_kwargs["matching"] = {"method": None}

    run_sorter_kwargs = run_sorter_kwargs or {}
    sorting = run_sorter(sorter_name, recording, **run_sorter_kwargs)

    spikes = sorting.to_spike_vector()
    unit_ids = sorting.unit_ids
    sampling_frequency = recording.get_sampling_frequency()
    nbefore = ms_to_samples(ms_before, sampling_frequency)
    nafter = ms_to_samples(ms_after, sampling_frequency)

    job_kwargs = job_kwargs or {}
    templates_array = estimate_templates(recording, spikes, unit_ids, nbefore, nafter, return_in_uV=False, **job_kwargs)

    sparsity_mask = None
    channel_ids = recording.channel_ids
    probe = recording.get_probe()

    templates = Templates(
        templates_array, sampling_frequency, nbefore, True, sparsity_mask, channel_ids, unit_ids, probe=probe
    )

    return templates


def select_templates(
    templates: Templates,
    min_amplitude: float | None = None,
    max_amplitude: float | None = None,
    min_depth: float | None = None,
    max_depth: float | None = None,
    amplitude_function: Literal["ptp", "min", "max"] = "ptp",
    depth_direction: Literal["x", "y"] = "y",
):
    """
    Select templates from an existing Templates object based on amplitude and depth.

    Parameters
    ----------
    templates : Templates
        The input templates.
    min_amplitude : float | None, default: None
        The minimum amplitude of the templates.
    max_amplitude : float | None, default: None
        The maximum amplitude of the templates.
    min_depth : float | None, default: None
        The minimum depth of the templates.
    max_depth : float | None, default: None
        The maximum depth of the templates.
    amplitude_function : "ptp" | "min" | "max", default: "ptp"
        The function to use to compute the amplitude of the templates. Can be "ptp", "min" or "max".
    depth_direction : "x" | "y", default: "y"
        The direction in which to move the templates. Can be "x" or "y".

    Returns
    -------
    Templates
        The selected templates
    """
    assert min_amplitude is not None or max_amplitude is not None or min_depth is not None or max_depth is not None, (
        "At least one of min_amplitude, max_amplitude, min_depth, max_depth should be provided"
    )
    # get template amplitudes and depth
    main_channel_indices = templates.get_main_channels(outputs="index", with_dict=False)

    mask = np.ones(templates.num_units, dtype=bool)
    if min_amplitude is not None or max_amplitude is not None:
        # filter amplitudes
        if amplitude_function == "ptp":
            amp_fun = np.ptp
        elif amplitude_function == "min":
            amp_fun = np.min
        elif amplitude_function == "max":
            amp_fun = np.max
        amplitudes = np.zeros(templates.num_units)
        templates_array = templates.templates_array
        for i in range(templates.num_units):
            amplitudes[i] = amp_fun(templates_array[i, :, main_channel_indices[i]])
        if min_amplitude is not None:
            mask &= amplitudes >= min_amplitude
        if max_amplitude is not None:
            mask &= amplitudes <= max_amplitude
    if min_depth is not None or max_depth is not None:
        assert templates.probe is not None, "Templates should have a probe to filter based on depth"
        depth_dimension = ["x", "y"].index(depth_direction)
        channel_depths = templates.get_channel_locations()[:, depth_dimension]
        unit_depths = channel_depths[main_channel_indices]
        if min_depth is not None:
            mask &= unit_depths >= min_depth
        if max_depth is not None:
            mask &= unit_depths <= max_depth
    if np.sum(mask) == 0:
        warnings.warn("No templates left after filtering")
        return None
    filtered_unit_ids = templates.unit_ids[mask]
    filtered_templates = templates.select_units(filtered_unit_ids)

    return filtered_templates


def scale_template_to_range(
    templates: Templates,
    min_amplitude: float,
    max_amplitude: float,
    amplitude_function: Literal["ptp", "min", "max"] = "ptp",
):
    """
    Scale templates to have a range with the provided minimum and maximum amplitudes.

    Parameters
    ----------
    templates : Templates
        The input templates.
    min_amplitude : float
        The minimum amplitude of the output templates after scaling.
    max_amplitude : float
        The maximum amplitude of the output templates after scaling.
    amplitude_function : "ptp" | "min" | "max", default: "ptp"
        The function to use to compute the amplitude of the templates. Can be "ptp", "min" or "max".

    Returns
    -------
    Templates
        The scaled templates.
    """
    main_channel_indices = templates.get_main_channels(outputs="index", with_dict=False)

    # get amplitudes
    if amplitude_function == "ptp":
        amp_fun = np.ptp
    elif amplitude_function == "min":
        amp_fun = np.min
    elif amplitude_function == "max":
        amp_fun = np.max
    amplitudes = np.zeros(templates.num_units)
    templates_array = templates.templates_array
    for i in range(templates.num_units):
        amplitudes[i] = amp_fun(templates_array[i, :, main_channel_indices[i]])

    # scale templates to meet min_amplitude and max_amplitude range
    min_scale = np.min(amplitudes) / min_amplitude
    max_scale = np.max(amplitudes) / max_amplitude
    m = (max_scale - min_scale) / (np.max(amplitudes) - np.min(amplitudes))
    scales = m * (amplitudes - np.min(amplitudes)) + min_scale

    scaled_templates_array = templates.templates_array / scales[:, None, None]

    return Templates(
        templates_array=scaled_templates_array,
        sampling_frequency=templates.sampling_frequency,
        nbefore=templates.nbefore,
        sparsity_mask=templates.sparsity_mask,
        channel_ids=templates.channel_ids,
        unit_ids=templates.unit_ids,
        probe=templates.probe,
    )


def relocate_templates(
    templates: Templates,
    min_displacement: float,
    max_displacement: float,
    margin: float = 0.0,
    favor_borders: bool = True,
    depth_direction: Literal["x", "y"] = "y",
    seed: int | None = None,
):
    """
    Relocates templates to have a minimum and maximum displacement.

    Parameters
    ----------
    templates : Templates
        The input templates
    min_displacement : float
        The minimum displacement of the templates
    max_displacement : float
        The maximum displacement of the templates
    margin : float, default: 0.0
        The margin to keep between the templates and the borders of the probe.
        If greater than 0, the templates are allowed to go beyond the borders of the probe.
    favor_borders : bool, default: True
        If True, the templates are always moved to the borders of the probe if this is
        possible based on the min_displacement and max_displacement constraints.
        This avoids a bias in moving templates towards the center of the probe.
    depth_direction : "x" | "y", default: "y"
        The direction in which to move the templates. Can be "x" or "y"
    seed : int or None, default: None
        Seed for random initialization.


    Returns
    -------
    Templates
        The relocated templates.
    """
    seed = _ensure_seed(seed)

    main_channel_indices = templates.get_main_channels(outputs="index", with_dict=False)
    depth_dimension = ["x", "y"].index(depth_direction)
    channel_depths = templates.get_channel_locations()[:, depth_dimension]
    unit_depths = channel_depths[main_channel_indices]

    assert margin >= 0, "margin should be positive"
    top_margin = np.max(channel_depths) + margin
    bottom_margin = np.min(channel_depths) - margin

    templates_array_moved = np.zeros_like(templates.templates_array, dtype=templates.templates_array.dtype)

    rng = np.random.default_rng(seed)
    displacements = rng.uniform(low=min_displacement, high=max_displacement, size=templates.num_units)
    for i in range(templates.num_units):
        # by default, displacement is positive
        displacement = displacements[i]
        unit_depth = unit_depths[i]
        if not favor_borders:
            displacement *= rng.choice([-1.0, 1.0])
            if unit_depth + displacement > top_margin:
                displacement = -displacement
            elif unit_depth - displacement < bottom_margin:
                displacement = -displacement
        else:
            # check if depth is closer to top or bottom
            if unit_depth > (top_margin - bottom_margin) / 2:
                # if over top margin, move down
                if unit_depth + displacement > top_margin:
                    displacement = -displacement
            else:
                # if within bottom margin, move down
                if unit_depth - displacement >= bottom_margin:
                    displacement = -displacement
        displacement_vector = np.zeros(2)
        displacement_vector[depth_dimension] = displacement
        templates_array_moved[i] = move_all_dense_templates_by_displacement(
            templates.templates_array[i][None],
            displacements=displacement_vector[None],
            source_probe=templates.probe,
        )[0]

    return Templates(
        templates_array=templates_array_moved,
        sampling_frequency=templates.sampling_frequency,
        nbefore=templates.nbefore,
        sparsity_mask=templates.sparsity_mask,
        channel_ids=templates.channel_ids,
        unit_ids=templates.unit_ids,
        probe=templates.probe,
    )


def generate_hybrid_recording(
    recording: BaseRecording,
    sorting: BaseSorting | None = None,
    templates: Templates | None = None,
    relocate_units: bool = True,
    motion: Motion | None = None,
    unit_locations: np.ndarray | None = None,
    drift_step_um: float = 1.0,
    amplitude_std: float = 0.05,
    amplitude_factor: np.ndarray | None = None,
    generate_sorting_kwargs: dict = dict(num_units=10, firing_rates=15, refractory_period_ms=4.0, seed=2205),
    generate_unit_locations_kwargs: dict = dict(margin_um=10.0, minimum_z=5.0, maximum_z=50.0, minimum_distance=20),
    generate_templates_kwargs: dict = dict(ms_before=1.0, ms_after=3.0),
    seed: int | None = None,
) -> tuple[BaseRecording, BaseSorting]:
    """
    Generate an hybrid recording with spike given sorting+templates.

    The function starts from an existing recording and injects hybrid units in it.
    The templates can be provided or generated. If the templates are not provided,
    they are generated (using the `spikeinterface.core.generate.generate_templates()` function
    and with arguments provided in `generate_templates_kwargs`).
    The sorting can be provided or generated. If the sorting is not provided, it is generated
    (using the `spikeinterface.core.generate.generate_sorting` function and with arguments
    provided in `generate_sorting_kwargs`).
    The injected spikes can optionally follow a motion pattern provided by a Motion object.

    Parameters
    ----------
    recording : BaseRecording
        The recording to inject units in.
    sorting : Sorting | None, default: None
        An external sorting object. If not provide, one is generated.
    templates : Templates | None, default: None
        The templates of units.
        If None they are generated.
    relocate_units : bool, default: True
        If True and `unit_locations` is None, units are injected at random locations on the recording probe
        (see `generate_unit_locations_kwargs`). If False, the provided templates are injected at their own
        location (main channel). Ignored when `templates` is None, since synthetic templates always need
        generated locations.
    motion : Motion | None, default: None
        The motion object to use for the drifting templates.
    unit_locations : np.array, default: None
        The locations at which the templates should be injected. If not provided, they are randomly generated,
        unless `relocate_units` is False.
    drift_step_um : float, default: 1.0
        The step in um to use for the drifting templates.
    amplitude_std : float, default: 0.05
        The standard deviation of the modulation to apply to the spikes when injecting them
        into the recording.
    generate_sorting_kwargs : dict
        When sorting is not provide, this dict is used to generated a Sorting.
    generate_unit_locations_kwargs : dict
        Dict used to generated template when template not provided.
    generate_templates_kwargs : dict
        Dict used to generated template when template not provided.
    seed : int or None
        Seed for random initialization.
        If None a different Recording is generated at every call.
        Note: even with None a generated recording keep internally a seed to regenerate the same signal after dump/load.

    Returns
    -------
    recording: InjectDriftingTemplatesRecording
        The generated hybrid recording extractor.
    sorting: Sorting
        The generated sorting extractor for the injected units.
    """

    # if None so the same seed will be used for all steps
    seed = _ensure_seed(seed)
    rng = np.random.default_rng(seed)

    sampling_frequency = recording.sampling_frequency
    probe = recording.get_probe()
    num_segments = recording.get_num_segments()
    num_samples = np.array([recording.get_num_samples(segment_index) for segment_index in range(num_segments)])
    # since the recording can have timestamps with some small gaps, we use the number of samples to compute
    # the duration used for the sorting generation
    durations = num_samples / sampling_frequency
    channel_locations = probe.contact_positions

    assert templates is not None or sorting is not None or generate_sorting_kwargs is not None, (
        "Provide templates or sorting or generate_sorting_kwargs"
    )

    # check num_units
    num_units = None
    if templates is not None:
        assert isinstance(templates, Templates), "templates should be a Templates object"
        num_units = templates.num_units
    if sorting is not None:
        assert isinstance(sorting, BaseSorting), "sorting should be a Sorting object"
        if num_units is not None:
            assert num_units == sorting.get_num_units(), "num_units should be the same in templates and sorting"
        else:
            num_units = sorting.get_num_units()
    if num_units is None:
        assert "num_units" in generate_sorting_kwargs, "num_units should be provided in generate_sorting_kwargs"
        num_units = generate_sorting_kwargs["num_units"]
    else:
        generate_sorting_kwargs["num_units"] = num_units

    # handle units location
    if unit_locations is not None:
        assert len(unit_locations) == num_units, "unit_locations and num_units should have the same length"
    elif relocate_units or templates is None:
        # propagate the seed so that the hybrid recording is reproducible (unless a seed is
        # explicitly provided in generate_unit_locations_kwargs)
        generate_unit_locations_kwargs = {"seed": seed, **generate_unit_locations_kwargs}
        unit_locations = generate_unit_locations(num_units, channel_locations, **generate_unit_locations_kwargs)
    else:
        # We use the channel locations of the main channels of the templates as source locations for interpolation
        main_channel_indices = templates.get_main_channels("both", "extremum", outputs="index")
        unit_locations = templates.probe.contact_positions[main_channel_indices]

    # handle motion and displacement
    if motion is None:
        # make a one bin motion with no displacement
        displacements = np.zeros((1, 2))
        motion = Motion(
            displacement=[np.zeros((2, 1)) for _ in range(num_segments)],
            temporal_bins_s=[np.array([0, duration]) for duration in durations],
            spatial_bins_um=np.array([0]),
            direction="y",
        )
    else:
        assert num_segments == motion.num_segments, "recording and motion should have the same number of segments"
        dim = motion.dim
        motion_array_concat = np.concatenate(motion.displacement)
        max_motion = np.max(np.abs(motion_array_concat))
        if dim == 0:
            start = np.array([-max_motion, 0])
            stop = np.array([max_motion, 0])
        elif dim == 1:
            start = np.array([0, -max_motion])
            stop = np.array([0, max_motion])
        elif dim == 2:
            raise NotImplementedError("3D motion not implemented yet")
        num_step = int((stop - start)[dim] / drift_step_um)
        num_step = max(1, num_step)
        displacements = make_linear_displacement(start, stop, num_step=num_step)

    # calculate displacement vectors for each segment and unit
    # for each unit, we interpolate the motion at its location
    displacement_sampling_frequency = 1.0 / np.diff(motion.temporal_bins_s[0])[0]
    displacement_vectors = []
    for segment_index in range(motion.num_segments):
        temporal_bins_segment = motion.temporal_bins_s[segment_index]
        displacement_vector = np.zeros((len(temporal_bins_segment), 2, num_units))
        for unit_index in range(num_units):
            motion_for_unit = motion.get_displacement_at_time_and_depth(
                times_s=temporal_bins_segment,
                locations_um=unit_locations[unit_index],
                segment_index=segment_index,
                grid=True,
            )
            displacement_vector[:, motion.dim, unit_index] = motion_for_unit[motion.dim, :]
        displacement_vectors.append(displacement_vector)
    # since displacement is estimated by interpolation for each unit, the unit factor is an eye
    displacement_unit_factor = np.eye(num_units)

    # generate synthetic drifting templates or interpolate from the input templates
    if templates is None:
        drifting_templates, _ = generate_drifting_templates_synthetic(
            probe, unit_locations, displacements, sampling_frequency, generate_templates_kwargs, seed
        )
    else:
        if recording.has_scaleable_traces() and templates.is_in_uV:
            # In this case we "unscale" the templates, so we don't need to scale the recording to uV during injection.
            templates_array = templates.templates_array
            templates_array = (templates_array - recording.get_channel_offsets()) / recording.get_channel_gains()
            # make a copy of the templates and reset templates_array (might have scaled templates)
            templates_ = templates.select_units(templates.unit_ids)
            templates_.templates_array = templates_array
        else:
            templates_ = templates

        check_relocation_within_source_hull(templates_, probe, unit_locations, displacements)

        drifting_templates = generate_drifting_templates_by_interpolation(
            templates_, probe, unit_locations, displacements, interpolation_method="cubic"
        )

    if sorting is None:
        generate_sorting_kwargs = generate_sorting_kwargs.copy()
        generate_sorting_kwargs["durations"] = durations
        generate_sorting_kwargs["sampling_frequency"] = sampling_frequency
        generate_sorting_kwargs["seed"] = seed
        sorting = generate_sorting(**generate_sorting_kwargs)
    else:
        assert sorting.sampling_frequency == sampling_frequency

    num_spikes = sorting.to_spike_vector().size
    distances = np.linalg.norm(unit_locations[:, np.newaxis, :2] - channel_locations[np.newaxis, :, :], axis=2)
    main_channel_indices = np.argmin(distances, axis=1)
    main_channel_ids = recording.channel_ids[main_channel_indices]
    sorting.set_property("gt_unit_locations", unit_locations)
    sorting.set_property("main_channel_id", main_channel_ids)

    amplitude_factor = synthesize_amplitude_factor(
        num_spikes,
        amplitude_factor=amplitude_factor,
        amplitude_std=amplitude_std,
        seed=rng,
    )

    hybrid_recording = InjectDriftingTemplatesRecording(
        sorting=sorting,
        parent_recording=recording,
        drifting_templates=drifting_templates,
        displacement_vectors=displacement_vectors,
        displacement_sampling_frequency=displacement_sampling_frequency,
        displacement_unit_factor=displacement_unit_factor,
        num_samples=num_samples.astype("int64"),
        amplitude_factor=amplitude_factor,
    )

    return hybrid_recording, sorting
