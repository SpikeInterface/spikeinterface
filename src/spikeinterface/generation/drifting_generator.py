"""
This module implements generation of more realistic signal than `spikeinterface.core.generate`

  * drift
  * correlated noise
  * far neuron noise
  * true template or synthetic templates

"""

from __future__ import annotations
import numpy as np

from probeinterface import generate_multi_columns_probe, get_probe, generate_tetrode

from spikeinterface import Templates
from spikeinterface.core import ms_to_samples
from spikeinterface.core.core_tools import _ensure_seed
from spikeinterface.core.generate import (
    generate_unit_locations,
    generate_sorting,
    generate_templates,
    synthesize_amplitude_factor,
    _ensure_unit_params,
)
from .drift_tools import DriftingTemplates, make_linear_displacement, InjectDriftingTemplatesRecording
from spikeinterface.core.generate import InjectTemplatesRecording, setup_inject_templates_recording
from .noise_tools import generate_noise
from probeinterface import Probe


def _make_probe_by_name(probe_name: str):
    """
    Generates a probe from probeinterface library, using the manufacturer name combined with the probe name, e.g.
        - 'cambridgeneurotech/ASSY-37-H7b'
        - 'cambridgeneurotech#ASSY-37-H7b'
        - 'imec#NP1000"

    This function replace the old `_toy_probes` dict that generate probe using `generate_multi_columns_probe()`
    """
    if probe_name == "Neuropixels1-384":
        probe = get_probe("imec", "NP1000")
        probe = probe.get_slice(np.arange(384))
    elif probe_name == "Neuropixels1-128":
        probe = get_probe("imec", "NP1000")
        probe = probe.get_slice(np.arange(128))
    elif probe_name == "Neuropixels2-384":
        probe = get_probe("imec", "NP2000")
        probe = probe.get_slice(np.arange(384))
    elif probe_name == "Neuropixels2-128":
        probe = get_probe("imec", "NP2000")
        probe = probe.get_slice(np.arange(128))
    elif probe_name == "Neuronexus-32":
        # this probe was not existing really, it was a 'generic' 32 channels
        # lets keep as before
        probe = generate_multi_columns_probe(
            num_columns=3,
            num_contact_per_column=[10, 12, 10],
            xpitch=30,
            ypitch=30,
            y_shift_per_column=[0, -15, 0],
            contact_shapes="circle",
            contact_shape_params={"radius": 8},
        )
    elif probe_name == "tetrode":
        probe = generate_tetrode()
    elif probe_name == "sinaps-128":
        probe = get_probe("sinaps-research-platform", "p1024s1NHP")
        order = np.argsort(probe.contact_ids.astype("int64"))
        probe = probe.get_slice(order[:128])
    elif "/" in probe_name:
        manufacturer, probe_name_ = probe_name.split("/")
        probe = get_probe(manufacturer, probe_name_)
    elif "#" in probe_name:
        manufacturer, probe_name_ = probe_name.split("#")
        probe = get_probe(manufacturer, probe_name_)
    else:
        raise ValueError("wrong probe_name")

    return probe


def make_one_displacement_vector(
    drift_mode="zigzag",
    duration=600.0,
    amplitude_factor=1.0,
    displacement_sampling_frequency=5.0,
    t_start_drift=None,
    t_end_drift=None,
    period_s=200,
    # amplitude_um=20.,
    bump_interval_s=(30, 90.0),
    seed=None,
):
    """
    Generates a toy displacement vector with zigzag or bumps patterns.
    This displacement vector has no amplitude, this generate only the shape
    in the range [-0.5, 0.5]

    Parameters
    ----------
    drift_mode : "zigzag" | "bumps" | "random_walk", default: "zigzag"
        The drift mode.
    duration : float, default: 600
        Duration in seconds
    amplitude_factor : float, default: 1
        The amplitude factor of the drift.
    displacement_sampling_frequency : float, default: 5
        Sample rate of the vector.
    t_start_drift : float | None, default: None
        Time in s when drift starts.
    t_end_drift : float | None, default: None
        Time in s when drift ends.
    period_s : float, default: 200.
        Period of the zigzag in seconds
    bump_interval_s : tuple, default: (30, 90.)
        Range interval between random bumps in seconds.
    seed : None | int
        The seed for the random bumps.

    Returns
    -------
    displacement_vector: np.array
        The displacement vector in micrometers
    """
    from scipy.signal import sawtooth

    t_start_drift = 0.0 if t_start_drift is None else t_start_drift
    t_end_drift = duration if t_end_drift is None else t_end_drift
    assert t_start_drift < duration, "'t_start_drift' must preceed 'duration'!"
    assert t_end_drift <= duration, "'t_end_drift' must preceed 'duration'!"
    start_drift_index = int(t_start_drift * displacement_sampling_frequency)
    end_drift_index = int(t_end_drift * displacement_sampling_frequency)

    num_samples = int(np.ceil(displacement_sampling_frequency * duration))
    displacement_vector = np.zeros(num_samples, dtype="float32")

    if drift_mode == "zigzag":
        times = np.arange(end_drift_index - start_drift_index) / displacement_sampling_frequency

        freq = 1.0 / period_s
        triangle = np.abs(sawtooth(2 * np.pi * freq * times + np.pi / 2))
        # triangle *= amplitude_um
        # triangle -= amplitude_um / 2.0
        triangle -= 0.5

        displacement_vector[start_drift_index:end_drift_index] = triangle
        displacement_vector[end_drift_index:] = triangle[-1]

    elif drift_mode == "bump":
        drift_times = np.arange(0, duration, 1 / displacement_sampling_frequency)

        min_bump_interval, max_bump_interval = bump_interval_s

        rg = np.random.default_rng(seed=seed)
        diff = rg.uniform(min_bump_interval, max_bump_interval, size=int(duration / min_bump_interval))
        bumps_times = np.cumsum(diff) + t_start_drift
        bumps_times = bumps_times[bumps_times < t_end_drift]

        # displacement_vector = np.zeros(drift_times.size) - amplitude_um / 2
        displacement_vector = np.zeros(drift_times.size)
        for i in range(bumps_times.size - 1):
            ind0 = int(bumps_times[i] * displacement_sampling_frequency)
            ind1 = int(bumps_times[i + 1] * displacement_sampling_frequency)
            if i % 2 == 0:
                displacement_vector[ind0:ind1] = 0.5
            else:
                displacement_vector[ind0:ind1] = -0.5

    elif drift_mode == "random_walk":
        rg = np.random.default_rng(seed=seed)
        steps = rg.integers(low=0, high=1, size=num_samples, endpoint=True)
        steps = steps.astype("float64")
        # 0 -> -1 and 1 -> 1
        steps = steps * 2 - 1
        steps[:start_drift_index] = 0
        steps[end_drift_index:] = 0
        displacement_vector = np.cumsum(steps, dtype="float64")
        displacement_vector /= np.max(np.abs(displacement_vector)) * 2

    else:
        raise ValueError("drift_mode must be 'zigzag' or 'bump' or 'random_walk'")

    return displacement_vector * amplitude_factor


def generate_displacement_vector(
    duration,
    unit_locations,
    displacement_sampling_frequency=5.0,
    drift_start_um=[0, 30.0],
    drift_stop_um=[0, -30.0],
    drift_step_um=1,
    motion_list=[
        dict(
            drift_mode="zigzag",
            amplitude_factor=1.0,
            non_rigid_gradient=None,
            t_start_drift=60.0,
            t_end_drift=None,
            period_s=200,
        ),
    ],
    seed=None,
):
    """
    This creates displacement vectors and related per-unit factors.
    This can be used to create complex drift on a linear motion but with multiple
    motion shapes, like zigzag + bumps for example.

    This is needed by InjectDriftingTemplatesRecording.

    The amplitude of the drift is controlled by `drift_start_um` and `drift_stop_um`.
    These are the boundaries of the motion.

    Parameters
    ----------
    duration : float
        Duration of the displacement vector in seconds
    unit_locations : np.array
        The unit location with shape (num_units, 2)
    displacement_sampling_frequency : float, default: 5.
        The sampling frequency of the displacement vector
    drift_start_um : list of float, default: [0, 20.]
        The start boundary of the motion in the x and y direction.
    drift_stop_um : list of float, default: [0, -20.]
        The stop boundary of the motion in the x and y direction.
    drift_step_um : float, default: 1
        Use to create the displacements_steps array.
        This ensures an odd number of steps
    motion_list : list of dict
        List of dicts containing individual motion vector parameters.
        len(motion_list) == displacement_vectors.shape[2]
    seed : None | seed, default: None
        Random seed for `make_one_displacement_vector`

    Returns
    -------
    unit_displacements : numpy.ndarray
        The final per unit, displacement vector with shape (num_times, num_units, 2)
    displacement_vectors : numpy.ndarray
        The drift vector is a numpy array with shape (num_times, 2, num_motions)
        num_motions is generally 1, but can be > 1 in case of combining several drift vectors
    displacement_unit_factor : numpy array | None, default: None
        A array containing the factor per unit of each drift (num_units, num_motions).
        This is used to create non-rigid drift with a factor gradient of depending on the unit positions
    displacement_sampling_frequency : float
        The sampling frequency of drift vector
    displacements_steps : numpy array
        Position of the motion steps (from start to step) with shape (num_step, 2)
    """

    drift_start_um = np.asanyarray(drift_start_um, dtype=float)
    drift_stop_um = np.asanyarray(drift_stop_um, dtype=float)

    num_step = np.linalg.norm(drift_stop_um - drift_start_um) / drift_step_um
    num_step = int(num_step // 2 * 2 + 1)

    displacements_steps = make_linear_displacement(drift_start_um, drift_stop_um, num_step=num_step)

    mid = (drift_start_um + drift_stop_um) / 2

    num_motion = len(motion_list)
    num_units = unit_locations.shape[0]
    displacement_unit_factor = np.zeros((num_units, num_motion))
    displacement_vectors = []
    for m, motion_kwargs in enumerate(motion_list):
        motion_kwargs = motion_kwargs.copy()
        non_rigid_gradient = motion_kwargs.pop("non_rigid_gradient", None)
        one_displacement = make_one_displacement_vector(
            duration=duration,
            displacement_sampling_frequency=displacement_sampling_frequency,
            **motion_kwargs,
            seed=seed,
        )

        one_displacement = one_displacement[:, np.newaxis] * (drift_stop_um - drift_start_um) + mid

        displacement_vectors.append(one_displacement[:, :, np.newaxis])

        if non_rigid_gradient is None:
            displacement_unit_factor[:, m] = 1
        else:
            displacement_unit_factor[:, m] = calculate_displacement_unit_factor(
                non_rigid_gradient, unit_locations, drift_start_um, drift_stop_um
            )

    displacement_vectors = np.concatenate(displacement_vectors, axis=2)

    # unit_displacements is the sum of all displacements (times, units, direction_x_y)
    unit_displacements = np.zeros((displacement_vectors.shape[0], num_units, 2))
    for direction in (0, 1):
        # x and y
        for i in range(displacement_vectors.shape[2]):
            m = displacement_vectors[:, direction, i][:, np.newaxis] * displacement_unit_factor[:, i][np.newaxis, :]
            unit_displacements[:, :, direction] += m

        lim0 = min(drift_start_um[direction], drift_stop_um[direction])
        lim1 = max(drift_start_um[direction], drift_stop_um[direction])
        if np.min(unit_displacements[:, :, direction]) < lim0 or np.max(unit_displacements[:, :, direction]) > lim1:
            raise ValueError(
                "unit_displacements is too big when combining several motion (with motion_list)."
                "Please consider a smaller 'amplitude_factor' for each motion"
            )

    return (
        unit_displacements,
        displacement_vectors,
        displacement_unit_factor,
        displacement_sampling_frequency,
        displacements_steps,
    )


def calculate_displacement_unit_factor(
    non_rigid_gradient: float, unit_locations: np.array, drift_start_um: np.array, drift_stop_um: np.array
) -> np.array:
    """
    Introduces a non-rigid drift across the probe, this is a linear
    scaling of the displacement based on the unit position.

    To introduce non-rigid drift, a set of scaling factors (one per unit)
    are generated. These scale the displacement applied to each unit
    as a function of unit position. The smaller the `non_rigid_gradient`,
    the larger the influence of the unit position is on scaling the
    displacement (more non-linearity).

    The projections of the gradient vector (x, y)
    and unit locations (x, y) are normalised to range between
    0 and 1 (i.e. based on relative location to the gradient).
    When all projections are equal, including for a single unit,
    all factors are 1 and the displacement is rigid.

    Parameters
    ----------

    non_rigid_gradient : float
        A number in the range [0, 1] by which to scale the scaling factors
        that are based on unit location. This sets the weighting given to the factors
        based on unit locations. When 1, the factors will all equal 1 (no effect),
        when 0, the scaling factor based on unit location will be used directly.
        Smaller number results in more nonlinearity.
    unit_locations : np.array
        The unit location with shape (num_units, 2)
    drift_start_um : np.array
        The start boundary of the motion in the x and y direction.
    drift_stop_um : np.array
        The stop boundary of the motion in the x and y direction.

    Returns
    -------
    displacement_unit_factor : np.array
        An array of scaling factors (one per unit) by which
        to scale the displacement.
    """
    gradient_direction = drift_stop_um - drift_start_um
    gradient_direction /= np.linalg.norm(gradient_direction)

    proj = np.dot(unit_locations, gradient_direction)
    projection_range = np.max(proj) - np.min(proj)
    if projection_range == 0:
        return np.ones_like(proj)
    factors = (proj - np.min(proj)) / projection_range

    if non_rigid_gradient < 0:  # reverse
        factors = 1 - factors

    f = np.abs(non_rigid_gradient)

    displacement_unit_factor = factors * (1 - f) + f

    return displacement_unit_factor


def generate_drifting_recording(
    num_units=250,
    duration=600.0,
    sampling_frequency=30000.0,
    probe_name="Neuropixels1-128",
    probe=None,
    generate_probe_kwargs=None,
    unit_locations=None,
    generate_unit_locations_kwargs=dict(
        margin_um=20.0,
        minimum_z=5.0,
        maximum_z=45.0,
        minimum_distance=18.0,
        max_iteration=100,
        distance_strict=False,
        distribution="uniform",
        # distribution="multimodal",
        # num_modes=2,
    ),
    displacement_data=None,
    generate_displacement_vector_kwargs=dict(
        displacement_sampling_frequency=5.0,
        drift_start_um=[0, 20],
        drift_stop_um=[0, -20],
        drift_step_um=1,
        motion_list=[
            dict(
                drift_mode="zigzag",
                non_rigid_gradient=None,
                t_start_drift=60.0,
                t_end_drift=None,
                period_s=200,
            ),
        ],
    ),
    generate_templates_kwargs=dict(
        ms_before=1.5,
        ms_after=3.0,
        mode="ellipsoid",
        unit_params=dict(
            alpha=(100.0, 500.0),
            spatial_decay=(10, 45),
            ellipse_shrink=(0.4, 1),
            ellipse_angle=(0, np.pi * 2),
        ),
    ),
    sorting=None,
    generate_sorting_kwargs=dict(firing_rates=(2.0, 8.0), refractory_period_ms=4.0),
    noise=None,
    generate_noise_kwargs=dict(noise_levels=(6.0, 8.0), spatial_decay=25.0),
    amplitude_std: float | None = None,
    amplitude_factor: np.ndarray | None = None,
    extra_outputs=False,
    seed=None,
    static_only=False,
):
    """
    Generated two synthetic recordings: one static and one drifting but with same
    units and same spiketrains.

    Parameters
    ----------
    num_units : int, default: 250
        Number of units.
    duration : float, default: 600.
        The duration in seconds.
    sampling_frequency : float, default: 30000.
        The sampling frequency.
    probe: Probe object, default None
        If provided, the Probe geometry to consider
    probe_name : str, default: "Neuropixels1-128"
        The probe type if generate_probe_kwargs is None and probe is None.
    generate_probe_kwargs : None or dict
        A dict to generate the probe, this supersede probe_name when not None.
    unit_locations: array, default None
        The unit locations of the cells
    generate_unit_locations_kwargs : dict
        Parameters given to generate_unit_locations() if unit_locations is None
    displacement_data: tuple of arrays, default None
        The output of generate_displacement_vector(), if precomputed by the user
    generate_displacement_vector_kwargs : dict
        Parameters given to generate_displacement_vector() if displacement_data is None
    generate_templates_kwargs : dict
        Parameters given to generate_templates()
    sorting: NumpySorting, default None
        The sorting to generate data from
    generate_sorting_kwargs : dict
        Parameters given to generate_sorting() if sorting is None
    noise: NoiseGenerator, default None
        Noise generator used to generate background noise
    generate_noise_kwargs : dict
        Parameters given to generate_noise() if no noise is None
    amplitude_std : float | None, default: None
        The standard deviation of the modulation to apply to the spikes when injecting them
        into the recording. If None, every spike has its template's amplitude.
    amplitude_factor: np.ndarray, optional
        Optional fixed per-spike amplitude modulation
    extra_outputs : bool, default False
        Return optionally a dict with more variables.
    seed : None or int
        A unique seed for all steps.
    static_only : bool, default False
        If True, only generate the static recording and return it.

    Returns
    -------
    static_recording : Recording
        A generated recording with no motion.
    drifting_recording : Recording
        A generated recording with motion.
    sorting : Sorting
        The ground truth sorting object.
        Same for both recordings.
    extra_infos:
        If extra_outputs=True, then return also a dict that contain various information like:

            * displacement_vectors
            * displacement_sampling_frequency
            * unit_locations
            * displacement_unit_factor
            * unit_displacements

        This can be helpful for motion benchmark.
    """

    seed = _ensure_seed(seed)

    if sorting is None:
        sorting = generate_sorting(
            num_units=num_units,
            sampling_frequency=sampling_frequency,
            durations=[
                duration,
            ],
            **generate_sorting_kwargs,
            seed=seed,
        )
    else:
        num_units = sorting.get_num_units()
        sampling_frequency = sorting.sampling_frequency
        if sorting._recording is not None:
            assert sorting.get_total_duration() == duration, (
                "Sorting should have the same duration as the generated data"
            )

    # probe
    if probe is None:
        probe = generate_probe(generate_probe_kwargs, probe_name)

    channel_locations = probe.contact_positions

    # unit locations
    if unit_locations is None:
        unit_locations = generate_unit_locations(
            num_units,
            channel_locations,
            seed=seed,
            **generate_unit_locations_kwargs,
        )
    else:
        assert len(unit_locations) == num_units, "We should have num_units unit locations"

    if not static_only:
        if displacement_data is None:
            (
                unit_displacements,
                displacement_vectors,
                displacement_unit_factor,
                displacement_sampling_frequency,
                displacements_steps,
            ) = generate_displacement_vector(
                duration, unit_locations[:, :2], seed=seed, **generate_displacement_vector_kwargs
            )
        else:
            (
                unit_displacements,
                displacement_vectors,
                displacement_unit_factor,
                displacement_sampling_frequency,
                displacements_steps,
            ) = displacement_data

    # unit_params need to be fixed before the displacement steps
    generate_templates_kwargs = fix_generate_templates_kwargs(generate_templates_kwargs, num_units, seed)

    # generate templates
    templates_array = generate_templates(
        channel_locations, unit_locations, sampling_frequency=sampling_frequency, seed=seed, **generate_templates_kwargs
    )

    if not static_only:
        num_displacement = displacements_steps.shape[0]
        templates_array_moved = np.zeros(shape=(num_displacement,) + templates_array.shape, dtype=templates_array.dtype)
        for i in range(num_displacement):
            unit_locations_moved = unit_locations.copy()
            unit_locations_moved[:, :2] += displacements_steps[i, :][np.newaxis, :]
            templates_array_moved[i, :, :, :] = generate_templates(
                channel_locations,
                unit_locations_moved,
                sampling_frequency=sampling_frequency,
                seed=seed,
                **generate_templates_kwargs,
            )

    ms_before = generate_templates_kwargs["ms_before"]
    nbefore = ms_to_samples(ms_before, sampling_frequency)
    templates = Templates(
        templates_array=templates_array,
        sampling_frequency=sampling_frequency,
        nbefore=nbefore,
        probe=probe,
        is_in_uV=True,
    )

    if not static_only:
        drifting_templates = DriftingTemplates.from_static_templates(templates)

    sorting.set_property("gt_unit_locations", unit_locations)

    distances = np.linalg.norm(unit_locations[:, np.newaxis, :2] - channel_locations[np.newaxis, :, :], axis=2)
    max_channel_index = np.argmin(distances, axis=1)
    sorting.set_property("max_channel_index", max_channel_index)

    ## Important precompute displacement do not work on border and so do not work for tetrode
    # here we bypass the interpolation and regenerate templates at several positions.
    ## drifting_templates.precompute_displacements(displacements_steps)
    # shape (num_displacement, num_templates, num_samples, num_channels)
    if not static_only:
        drifting_templates.templates_array_moved = templates_array_moved
        drifting_templates.displacements = displacements_steps

    if noise is None:
        noise = generate_noise(
            probe=probe,
            sampling_frequency=sampling_frequency,
            durations=[duration],
            seed=seed,
            **generate_noise_kwargs,
        )
    else:
        assert noise.sampling_frequency == sampling_frequency, "Noise sampling frequency mismatch"
        assert noise.probe.get_contact_count() == probe.get_contact_count(), "Noise num channels mismatch"
        assert noise.get_total_duration() == duration, "Noise duration should be the same as the recording duration"

    amplitude_factor = synthesize_amplitude_factor(
        num_spikes=sorting.count_total_num_spikes(),
        amplitude_factor=amplitude_factor,
        amplitude_std=amplitude_std,
        seed=seed,
    )

    print(templates)
    static_recording = InjectTemplatesRecording(
        sorting=sorting,
        parent_recording=noise,
        templates=templates.templates_array,
        nbefore=templates.nbefore,
        num_samples=[int(duration * sampling_frequency)],
        amplitude_factor=amplitude_factor,
    )

    static_recording.name = "StaticGroundTruthRecording"
    sorting.name = "GroundTruthSorting"
    setup_inject_templates_recording(static_recording, probe)

    if not static_only:
        drifting_recording = InjectDriftingTemplatesRecording(
            sorting=sorting,
            parent_recording=noise,
            drifting_templates=drifting_templates,
            displacement_vectors=[displacement_vectors],
            displacement_sampling_frequency=displacement_sampling_frequency,
            displacement_unit_factor=displacement_unit_factor,
            num_samples=[int(duration * sampling_frequency)],
            amplitude_factor=amplitude_factor,
        )
        drifting_recording.name = "DriftingGroundTruthRecording"
    else:
        drifting_recording = None

    if extra_outputs:
        extra_infos = dict(
            unit_locations=unit_locations, templates=templates, generate_templates_kwargs=generate_templates_kwargs
        )
        if not static_only:
            extra_infos["displacement_vectors"] = displacement_vectors
            extra_infos["displacement_sampling_frequency"] = displacement_sampling_frequency
            extra_infos["displacement_unit_factor"] = displacement_unit_factor
        return static_recording, drifting_recording, sorting, extra_infos
    else:
        return static_recording, drifting_recording, sorting


def generate_probe(generate_probe_kwargs: dict | None, probe_name: str | None = None) -> Probe:
    """
    Generate a probe for use in certain ground-truth recordings.

    Parameters
    ----------

    generate_probe_kwargs : dict
        The kwargs to pass to `generate_multi_columns_probe()`
    probe_name : str | None
        The probe type if generate_probe_kwargs is None.
    """
    if generate_probe_kwargs is not None:
        probe = generate_multi_columns_probe(**generate_probe_kwargs)
    else:
        probe = _make_probe_by_name(probe_name)
    # the wiring do not matter because the traces are generated after using the channel locations
    num_channels = probe.get_contact_count()
    probe.set_device_channel_indices(np.arange(num_channels))

    return probe


def fix_generate_templates_kwargs(generate_templates_kwargs: dict, num_units: int, seed: int) -> dict:
    """
    Fix the generate_template_kwargs such that the same units are created
    across calls to `generate_template`. We must explicitly pre-set
    the parameters for each unit, done in `_ensure_unit_params()`.

    Parameters
    ----------

    generate_templates_kwargs : dict
        These kwargs will have the "unit_params" entry edited such that the
        parameters are explicitly set for each unit to create (rather than
        generated randomly on the fly).
    num_units : int
        Number of units to fix the kwargs for
    seed : int
        Random seed.
    """
    generate_templates_kwargs = generate_templates_kwargs.copy()
    unit_params = _ensure_unit_params(generate_templates_kwargs.get("unit_params", {}), num_units, seed)
    generate_templates_kwargs["unit_params"] = unit_params

    return generate_templates_kwargs
