Benchmark spike sorting with hybrid recordings
==============================================

This example shows how to use the SpikeInterface hybrid recordings
framework to benchmark spike sorting results.

Hybrid recordings are built from existing recordings by injecting units
with known spiking activity. The template (aka average waveforms) of the
injected units can be from previous spike sorted data. In this example,
we will be using an open database of templates that we have constructed
from the International Brain Laboratory - Brain Wide Map (available on
`DANDI <https://dandiarchive.org/dandiset/000409?search=IBL&page=2&sortOption=0&sortDir=-1&showDrafts=true&showEmpty=false&pos=9>`__).

Importantly, recordings from long-shank probes, such as Neuropixels,
usually experience drifts. Such drifts have to be taken into account in
order to smoothly inject spikes into the recording.

.. code::

    import spikeinterface as si
    import spikeinterface.extractors as se
    import spikeinterface.preprocessing as spre
    from spikeinterface.benchmark import SorterStudy
    import spikeinterface.generation as sgen
    import spikeinterface.widgets as sw


    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

.. code::

    %matplotlib inline

.. code::

    si.set_global_job_kwargs(n_jobs=16)

For this notebook, we will use a drifting recording similar to the one
acquired by Nick Steinmetz and available
`here <https://doi.org/10.6084/m9.figshare.14024495.v1>`__, where an
triangular motion was imposed to the recording by moving the probe up
and down with a micro-manipulator.

.. code::

    workdir = Path("/ssd980/working/hybrid/steinmetz_imposed_motion")
    workdir.mkdir(exist_ok=True)

.. code::

    recording_np1_imposed = se.read_spikeglx("/hdd1/data/spikeglx/nick-steinmetz/dataset1/p1_g0_t0/", stream_id="imec0.ap")
    recording_preproc = spre.highpass_filter(recording_np1_imposed)
    recording_preproc = spre.common_reference(recording_preproc)

To visualize the drift, we can estimate the motion and plot it:

.. code::

    # to correct for drift, we need a float dtype
    recording_preproc = spre.astype(recording_preproc, "float")
    _, motion_info = spre.correct_motion(
        recording_preproc, preset="nonrigid_fast_and_accurate", n_jobs=4, progress_bar=True, output_motion_info=True
    )



.. parsed-literal::

    noise_level (workers: 16 processes fork):   0%|          | 0/20 [00:00<?, ?it/s]



.. parsed-literal::

    detect and localize (workers: 4 processes fork):   0%|          | 0/1958 [00:00<?, ?it/s]



.. parsed-literal::

    pairwise displacement:   0%|          | 0/9 [00:00<?, ?it/s]


.. code::

    ax = sw.plot_drift_raster_map(
        peaks=motion_info["peaks"],
        peak_locations=motion_info["peak_locations"],
        recording=recording_preproc,
        cmap="Greys_r",
        scatter_decimate=10,
        depth_lim=(-10, 3000)
    )



.. image:: benchmark_with_hybrid_recordings_files/benchmark_with_hybrid_recordings_9_0.png


Retrieve templates from database
--------------------------------

.. code::

    templates_info = sgen.fetch_templates_database_info()

    print(f"Number of templates in database: {len(templates_info)}")
    print(f"Template database columns: {templates_info.columns}")


.. parsed-literal::

    Number of templates in database: 7877
    Template database columns: Index(['probe', 'probe_manufacturer', 'brain_area', 'depth_along_probe',
           'amplitude_uv', 'noise_level_uv', 'signal_to_noise_ratio',
           'template_index', 'best_channel_index', 'spikes_per_unit', 'dataset',
           'dataset_path'],
          dtype='str')


.. code::

    available_brain_areas = np.unique(templates_info.brain_area)
    print(f"Available brain areas: {available_brain_areas}")


.. parsed-literal::

    Available brain areas: ['ACAd5' 'ACAd6a' 'ACAv2/3' 'ACAv5' 'ACAv6a' 'ACB' 'AId5' 'AId6a' 'AIp1'
     'AIp2/3' 'AIp5' 'AIp6a' 'AIp6b' 'AIv2/3' 'AIv5' 'AIv6a' 'AOBgl' 'AON'
     'APN' 'AUDp6a' 'AUDv6a' 'BMAp' 'BST' 'CA1' 'CA2' 'CA3' 'CENT2' 'CENT3'
     'CLA' 'CM' 'COApl' 'COApm' 'CP' 'CTXsp' 'DG-mo' 'DG-po' 'DG-sg' 'DMH'
     'ECT5' 'ENTl2' 'ENTl3' 'ENTl5' 'ENTl6a' 'ENTm5' 'ENTm6' 'EPd' 'EW'
     'FRP2/3' 'FRP6a' 'HY' 'ICd' 'ICe' 'ILA1' 'ILA2/3' 'ILA5' 'IRN' 'IVn' 'LD'
     'LGd-co' 'LGd-ip' 'LGd-sh' 'LGv' 'LP' 'LSc' 'LSr' 'MA3' 'MB' 'MD' 'MEA'
     'MGm' 'MOp5' 'MOp6a' 'MOp6b' 'MOs2/3' 'MOs5' 'MOs6a' 'MOs6b' 'MRN' 'MV'
     'MY' 'ND' 'NLL' 'NPC' 'OLF' 'OP' 'ORBl1' 'ORBl2/3' 'ORBl5' 'ORBl6a'
     'ORBl6b' 'ORBvl2/3' 'ORBvl5' 'ORBvl6a' 'P' 'PA' 'PAG' 'PARN' 'PB'
     'PERI2/3' 'PERI5' 'PH' 'PIR' 'PL5' 'PL6a' 'PO' 'PPT' 'PRNc' 'PRNr' 'PSV'
     'PVT' 'Pa4' 'PoT' 'ProS' 'RL' 'RN' 'RSPagl5' 'RSPagl6a' 'RSPd2/3' 'RSPd5'
     'RSPd6a' 'RSPv1' 'RSPv2/3' 'RSPv5' 'RT' 'SCdg' 'SCdw' 'SCig' 'SCiw'
     'SCsg' 'SF' 'SGN' 'SI' 'SNr' 'SPFp' 'SSp-m4' 'SSp-m5' 'SSp-m6a' 'SSp-m6b'
     'SSp-n5' 'SSp-n6a' 'SSp-ul4' 'SSs5' 'SSs6a' 'SSs6b' 'STR' 'SUB' 'SUT'
     'TEa5' 'TEa6a' 'TH' 'TRS' 'VAL' 'VII' 'VISC5' 'VISa2/3' 'VISa4' 'VISa5'
     'VISa6a' 'VISa6b' 'VISam2/3' 'VISam4' 'VISam5' 'VISl2/3' 'VISl5' 'VISl6a'
     'VISli2/3' 'VISli4' 'VISli5' 'VISli6a' 'VISp4' 'VISp5' 'VISp6a'
     'VISpm2/3' 'VISpm4' 'VISpm5' 'VISpm6a' 'VISpor5' 'VISpor6a' 'VISpor6b'
     'VISrl6b' 'VM' 'VPL' 'VPM' 'VPMpc' 'alv' 'arb' 'bsc' 'ccb' 'ccs' 'cing'
     'dhc' 'ec' 'ee' 'em' 'fa' 'fiber tracts' 'fp' 'int' 'll' 'opt' 'or'
     'root' 'rust' 'scp' 'scwm']


Let’s perform a query: templates from visual brain regions and at the
“top” of the probe

.. code::

    target_area = ["VISa5", "VISa6a", "VISp5", "VISp6a", "VISrl6b"]
    minimum_depth = 1500
    templates_selected_info = templates_info.query(f"brain_area in {target_area} and depth_along_probe > {minimum_depth}")
    len(templates_selected_info)




.. parsed-literal::

    68



We can now retrieve the selected templates as a ``Templates`` object:

.. code::

    templates_selected = sgen.query_templates_from_database(templates_selected_info, verbose=True)
    print(templates_selected)


.. parsed-literal::

    Fetching templates from 4 datasets
    Templates: 68 units - 240 samples - 384 channels
    sampling_frequency=30.00 kHz - ms_before=3.00 ms - ms_after=5.00 ms
    Probe - IMEC - Neuropixels 1.0 - 18194814141 - 384ch - 1shanks


While we selected templates from a target aread and at certain depths,
we can see that the template amplitudes are quite large. This will make
spike sorting easy… we can further manipulate the ``Templates`` by
rescaling, relocating, or further selections with the
``sgen.scale_template_to_range``, ``sgen.relocate_templates``, and
``sgen.select_templates`` functions.

In our case, let’s rescale the amplitudes between 50 and 150
:math:`\mu`\ V and relocate them towards the bottom half of the probe,
where the activity looks interesting!

.. code::

    min_amplitude = 50
    max_amplitude = 150
    templates_scaled = sgen.scale_template_to_range(
        templates=templates_selected,
        min_amplitude=min_amplitude,
        max_amplitude=max_amplitude
    )

    min_displacement = 1000
    max_displacement = 3000
    templates_relocated = sgen.relocate_templates(
        templates=templates_scaled,
        min_displacement=min_displacement,
        max_displacement=max_displacement
    )

Let’s plot the selected templates:

.. code::

    sparsity_plot = si.compute_sparsity(templates_relocated, peak_sign="both", amplitude_mode="extremum")
    fig = plt.figure(figsize=(10, 10))
    w = sw.plot_unit_templates(templates_relocated, sparsity=sparsity_plot, ncols=4, figure=fig)
    w.figure.subplots_adjust(wspace=0.5, hspace=0.7)



.. image:: benchmark_with_hybrid_recordings_files/benchmark_with_hybrid_recordings_20_0.png


Constructing hybrid recordings
------------------------------

We can construct now hybrid recordings with the selected templates.

We will do this in two ways to show how important it is to account for
drifts when injecting hybrid spikes.

-  For the first recording we will not pass the estimated motion
   (``recording_hybrid_ignore_drift``).
-  For the second recording, we will pass and account for the estimated
   motion (``recording_hybrid_with_drift``).

Since we already relocated the templates, we use
``relocate_units=False`` to inject them at their current location.

.. code::

    recording_hybrid_ignore_drift, sorting_hybrid = sgen.generate_hybrid_recording(
        recording=recording_preproc, templates=templates_relocated, relocate_units=False, seed=2308
    )
    recording_hybrid_ignore_drift




.. raw:: html

    <div style='border:1px solid #ddd; padding:10px;'><strong>InjectDriftingTemplatesRecording: 384 channels - 30.0kHz - 1 segments - 58,715,724 samples - 1,957.19s (32.62 minutes) - float64 dtype - 167.99 GiB</strong></div><details style='margin-left: 10px;'>  <summary><strong>Channel IDs</strong></summary><ul>['imec0.ap#AP0' 'imec0.ap#AP1' 'imec0.ap#AP2' 'imec0.ap#AP3'
     'imec0.ap#AP4' 'imec0.ap#AP5' 'imec0.ap#AP6' 'imec0.ap#AP7'
     'imec0.ap#AP8' 'imec0.ap#AP9' 'imec0.ap#AP10' 'imec0.ap#AP11'
     'imec0.ap#AP12' 'imec0.ap#AP13' 'imec0.ap#AP14' 'imec0.ap#AP15'
     'imec0.ap#AP16' 'imec0.ap#AP17' 'imec0.ap#AP18' 'imec0.ap#AP19'
     'imec0.ap#AP20' 'imec0.ap#AP21' 'imec0.ap#AP22' 'imec0.ap#AP23'
     'imec0.ap#AP24' 'imec0.ap#AP25' 'imec0.ap#AP26' 'imec0.ap#AP27'
     'imec0.ap#AP28' 'imec0.ap#AP29' 'imec0.ap#AP30' 'imec0.ap#AP31'
     'imec0.ap#AP32' 'imec0.ap#AP33' 'imec0.ap#AP34' 'imec0.ap#AP35'
     'imec0.ap#AP36' 'imec0.ap#AP37' 'imec0.ap#AP38' 'imec0.ap#AP39'
     'imec0.ap#AP40' 'imec0.ap#AP41' 'imec0.ap#AP42' 'imec0.ap#AP43'
     'imec0.ap#AP44' 'imec0.ap#AP45' 'imec0.ap#AP46' 'imec0.ap#AP47'
     'imec0.ap#AP48' 'imec0.ap#AP49' 'imec0.ap#AP50' 'imec0.ap#AP51'
     'imec0.ap#AP52' 'imec0.ap#AP53' 'imec0.ap#AP54' 'imec0.ap#AP55'
     'imec0.ap#AP56' 'imec0.ap#AP57' 'imec0.ap#AP58' 'imec0.ap#AP59'
     'imec0.ap#AP60' 'imec0.ap#AP61' 'imec0.ap#AP62' 'imec0.ap#AP63'
     'imec0.ap#AP64' 'imec0.ap#AP65' 'imec0.ap#AP66' 'imec0.ap#AP67'
     'imec0.ap#AP68' 'imec0.ap#AP69' 'imec0.ap#AP70' 'imec0.ap#AP71'
     'imec0.ap#AP72' 'imec0.ap#AP73' 'imec0.ap#AP74' 'imec0.ap#AP75'
     'imec0.ap#AP76' 'imec0.ap#AP77' 'imec0.ap#AP78' 'imec0.ap#AP79'
     'imec0.ap#AP80' 'imec0.ap#AP81' 'imec0.ap#AP82' 'imec0.ap#AP83'
     'imec0.ap#AP84' 'imec0.ap#AP85' 'imec0.ap#AP86' 'imec0.ap#AP87'
     'imec0.ap#AP88' 'imec0.ap#AP89' 'imec0.ap#AP90' 'imec0.ap#AP91'
     'imec0.ap#AP92' 'imec0.ap#AP93' 'imec0.ap#AP94' 'imec0.ap#AP95'
     'imec0.ap#AP96' 'imec0.ap#AP97' 'imec0.ap#AP98' 'imec0.ap#AP99'
     'imec0.ap#AP100' 'imec0.ap#AP101' 'imec0.ap#AP102' 'imec0.ap#AP103'
     'imec0.ap#AP104' 'imec0.ap#AP105' 'imec0.ap#AP106' 'imec0.ap#AP107'
     'imec0.ap#AP108' 'imec0.ap#AP109' 'imec0.ap#AP110' 'imec0.ap#AP111'
     'imec0.ap#AP112' 'imec0.ap#AP113' 'imec0.ap#AP114' 'imec0.ap#AP115'
     'imec0.ap#AP116' 'imec0.ap#AP117' 'imec0.ap#AP118' 'imec0.ap#AP119'
     'imec0.ap#AP120' 'imec0.ap#AP121' 'imec0.ap#AP122' 'imec0.ap#AP123'
     'imec0.ap#AP124' 'imec0.ap#AP125' 'imec0.ap#AP126' 'imec0.ap#AP127'
     'imec0.ap#AP128' 'imec0.ap#AP129' 'imec0.ap#AP130' 'imec0.ap#AP131'
     'imec0.ap#AP132' 'imec0.ap#AP133' 'imec0.ap#AP134' 'imec0.ap#AP135'
     'imec0.ap#AP136' 'imec0.ap#AP137' 'imec0.ap#AP138' 'imec0.ap#AP139'
     'imec0.ap#AP140' 'imec0.ap#AP141' 'imec0.ap#AP142' 'imec0.ap#AP143'
     'imec0.ap#AP144' 'imec0.ap#AP145' 'imec0.ap#AP146' 'imec0.ap#AP147'
     'imec0.ap#AP148' 'imec0.ap#AP149' 'imec0.ap#AP150' 'imec0.ap#AP151'
     'imec0.ap#AP152' 'imec0.ap#AP153' 'imec0.ap#AP154' 'imec0.ap#AP155'
     'imec0.ap#AP156' 'imec0.ap#AP157' 'imec0.ap#AP158' 'imec0.ap#AP159'
     'imec0.ap#AP160' 'imec0.ap#AP161' 'imec0.ap#AP162' 'imec0.ap#AP163'
     'imec0.ap#AP164' 'imec0.ap#AP165' 'imec0.ap#AP166' 'imec0.ap#AP167'
     'imec0.ap#AP168' 'imec0.ap#AP169' 'imec0.ap#AP170' 'imec0.ap#AP171'
     'imec0.ap#AP172' 'imec0.ap#AP173' 'imec0.ap#AP174' 'imec0.ap#AP175'
     'imec0.ap#AP176' 'imec0.ap#AP177' 'imec0.ap#AP178' 'imec0.ap#AP179'
     'imec0.ap#AP180' 'imec0.ap#AP181' 'imec0.ap#AP182' 'imec0.ap#AP183'
     'imec0.ap#AP184' 'imec0.ap#AP185' 'imec0.ap#AP186' 'imec0.ap#AP187'
     'imec0.ap#AP188' 'imec0.ap#AP189' 'imec0.ap#AP190' 'imec0.ap#AP191'
     'imec0.ap#AP192' 'imec0.ap#AP193' 'imec0.ap#AP194' 'imec0.ap#AP195'
     'imec0.ap#AP196' 'imec0.ap#AP197' 'imec0.ap#AP198' 'imec0.ap#AP199'
     'imec0.ap#AP200' 'imec0.ap#AP201' 'imec0.ap#AP202' 'imec0.ap#AP203'
     'imec0.ap#AP204' 'imec0.ap#AP205' 'imec0.ap#AP206' 'imec0.ap#AP207'
     'imec0.ap#AP208' 'imec0.ap#AP209' 'imec0.ap#AP210' 'imec0.ap#AP211'
     'imec0.ap#AP212' 'imec0.ap#AP213' 'imec0.ap#AP214' 'imec0.ap#AP215'
     'imec0.ap#AP216' 'imec0.ap#AP217' 'imec0.ap#AP218' 'imec0.ap#AP219'
     'imec0.ap#AP220' 'imec0.ap#AP221' 'imec0.ap#AP222' 'imec0.ap#AP223'
     'imec0.ap#AP224' 'imec0.ap#AP225' 'imec0.ap#AP226' 'imec0.ap#AP227'
     'imec0.ap#AP228' 'imec0.ap#AP229' 'imec0.ap#AP230' 'imec0.ap#AP231'
     'imec0.ap#AP232' 'imec0.ap#AP233' 'imec0.ap#AP234' 'imec0.ap#AP235'
     'imec0.ap#AP236' 'imec0.ap#AP237' 'imec0.ap#AP238' 'imec0.ap#AP239'
     'imec0.ap#AP240' 'imec0.ap#AP241' 'imec0.ap#AP242' 'imec0.ap#AP243'
     'imec0.ap#AP244' 'imec0.ap#AP245' 'imec0.ap#AP246' 'imec0.ap#AP247'
     'imec0.ap#AP248' 'imec0.ap#AP249' 'imec0.ap#AP250' 'imec0.ap#AP251'
     'imec0.ap#AP252' 'imec0.ap#AP253' 'imec0.ap#AP254' 'imec0.ap#AP255'
     'imec0.ap#AP256' 'imec0.ap#AP257' 'imec0.ap#AP258' 'imec0.ap#AP259'
     'imec0.ap#AP260' 'imec0.ap#AP261' 'imec0.ap#AP262' 'imec0.ap#AP263'
     'imec0.ap#AP264' 'imec0.ap#AP265' 'imec0.ap#AP266' 'imec0.ap#AP267'
     'imec0.ap#AP268' 'imec0.ap#AP269' 'imec0.ap#AP270' 'imec0.ap#AP271'
     'imec0.ap#AP272' 'imec0.ap#AP273' 'imec0.ap#AP274' 'imec0.ap#AP275'
     'imec0.ap#AP276' 'imec0.ap#AP277' 'imec0.ap#AP278' 'imec0.ap#AP279'
     'imec0.ap#AP280' 'imec0.ap#AP281' 'imec0.ap#AP282' 'imec0.ap#AP283'
     'imec0.ap#AP284' 'imec0.ap#AP285' 'imec0.ap#AP286' 'imec0.ap#AP287'
     'imec0.ap#AP288' 'imec0.ap#AP289' 'imec0.ap#AP290' 'imec0.ap#AP291'
     'imec0.ap#AP292' 'imec0.ap#AP293' 'imec0.ap#AP294' 'imec0.ap#AP295'
     'imec0.ap#AP296' 'imec0.ap#AP297' 'imec0.ap#AP298' 'imec0.ap#AP299'
     'imec0.ap#AP300' 'imec0.ap#AP301' 'imec0.ap#AP302' 'imec0.ap#AP303'
     'imec0.ap#AP304' 'imec0.ap#AP305' 'imec0.ap#AP306' 'imec0.ap#AP307'
     'imec0.ap#AP308' 'imec0.ap#AP309' 'imec0.ap#AP310' 'imec0.ap#AP311'
     'imec0.ap#AP312' 'imec0.ap#AP313' 'imec0.ap#AP314' 'imec0.ap#AP315'
     'imec0.ap#AP316' 'imec0.ap#AP317' 'imec0.ap#AP318' 'imec0.ap#AP319'
     'imec0.ap#AP320' 'imec0.ap#AP321' 'imec0.ap#AP322' 'imec0.ap#AP323'
     'imec0.ap#AP324' 'imec0.ap#AP325' 'imec0.ap#AP326' 'imec0.ap#AP327'
     'imec0.ap#AP328' 'imec0.ap#AP329' 'imec0.ap#AP330' 'imec0.ap#AP331'
     'imec0.ap#AP332' 'imec0.ap#AP333' 'imec0.ap#AP334' 'imec0.ap#AP335'
     'imec0.ap#AP336' 'imec0.ap#AP337' 'imec0.ap#AP338' 'imec0.ap#AP339'
     'imec0.ap#AP340' 'imec0.ap#AP341' 'imec0.ap#AP342' 'imec0.ap#AP343'
     'imec0.ap#AP344' 'imec0.ap#AP345' 'imec0.ap#AP346' 'imec0.ap#AP347'
     'imec0.ap#AP348' 'imec0.ap#AP349' 'imec0.ap#AP350' 'imec0.ap#AP351'
     'imec0.ap#AP352' 'imec0.ap#AP353' 'imec0.ap#AP354' 'imec0.ap#AP355'
     'imec0.ap#AP356' 'imec0.ap#AP357' 'imec0.ap#AP358' 'imec0.ap#AP359'
     'imec0.ap#AP360' 'imec0.ap#AP361' 'imec0.ap#AP362' 'imec0.ap#AP363'
     'imec0.ap#AP364' 'imec0.ap#AP365' 'imec0.ap#AP366' 'imec0.ap#AP367'
     'imec0.ap#AP368' 'imec0.ap#AP369' 'imec0.ap#AP370' 'imec0.ap#AP371'
     'imec0.ap#AP372' 'imec0.ap#AP373' 'imec0.ap#AP374' 'imec0.ap#AP375'
     'imec0.ap#AP376' 'imec0.ap#AP377' 'imec0.ap#AP378' 'imec0.ap#AP379'
     'imec0.ap#AP380' 'imec0.ap#AP381' 'imec0.ap#AP382' 'imec0.ap#AP383'] </details><details style='margin-left: 10px;'>  <summary><strong>Annotations</strong></summary><ul><li> <strong> is_filtered </strong>: True</li><li> <strong> saturation_threshold_uV </strong>: 1200.0</li></details><details style='margin-left: 10px;'><summary><strong>Properties</strong></summary><ul><details><summary><strong>gain_to_uV</strong></summary>[2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375]</details><details><summary><strong>offset_to_uV</strong></summary>[0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0]</details><details><summary><strong>physical_unit</strong></summary>['uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV']</details><details><summary><strong>gain_to_physical_unit</strong></summary>[2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375]</details><details><summary><strong>offset_to_physical_unit</strong></summary>[0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]</details><details><summary><strong>channel_name</strong></summary>['AP0' 'AP1' 'AP2' 'AP3' 'AP4' 'AP5' 'AP6' 'AP7' 'AP8' 'AP9' 'AP10' 'AP11'
     'AP12' 'AP13' 'AP14' 'AP15' 'AP16' 'AP17' 'AP18' 'AP19' 'AP20' 'AP21'
     'AP22' 'AP23' 'AP24' 'AP25' 'AP26' 'AP27' 'AP28' 'AP29' 'AP30' 'AP31'
     'AP32' 'AP33' 'AP34' 'AP35' 'AP36' 'AP37' 'AP38' 'AP39' 'AP40' 'AP41'
     'AP42' 'AP43' 'AP44' 'AP45' 'AP46' 'AP47' 'AP48' 'AP49' 'AP50' 'AP51'
     'AP52' 'AP53' 'AP54' 'AP55' 'AP56' 'AP57' 'AP58' 'AP59' 'AP60' 'AP61'
     'AP62' 'AP63' 'AP64' 'AP65' 'AP66' 'AP67' 'AP68' 'AP69' 'AP70' 'AP71'
     'AP72' 'AP73' 'AP74' 'AP75' 'AP76' 'AP77' 'AP78' 'AP79' 'AP80' 'AP81'
     'AP82' 'AP83' 'AP84' 'AP85' 'AP86' 'AP87' 'AP88' 'AP89' 'AP90' 'AP91'
     'AP92' 'AP93' 'AP94' 'AP95' 'AP96' 'AP97' 'AP98' 'AP99' 'AP100' 'AP101'
     'AP102' 'AP103' 'AP104' 'AP105' 'AP106' 'AP107' 'AP108' 'AP109' 'AP110'
     'AP111' 'AP112' 'AP113' 'AP114' 'AP115' 'AP116' 'AP117' 'AP118' 'AP119'
     'AP120' 'AP121' 'AP122' 'AP123' 'AP124' 'AP125' 'AP126' 'AP127' 'AP128'
     'AP129' 'AP130' 'AP131' 'AP132' 'AP133' 'AP134' 'AP135' 'AP136' 'AP137'
     'AP138' 'AP139' 'AP140' 'AP141' 'AP142' 'AP143' 'AP144' 'AP145' 'AP146'
     'AP147' 'AP148' 'AP149' 'AP150' 'AP151' 'AP152' 'AP153' 'AP154' 'AP155'
     'AP156' 'AP157' 'AP158' 'AP159' 'AP160' 'AP161' 'AP162' 'AP163' 'AP164'
     'AP165' 'AP166' 'AP167' 'AP168' 'AP169' 'AP170' 'AP171' 'AP172' 'AP173'
     'AP174' 'AP175' 'AP176' 'AP177' 'AP178' 'AP179' 'AP180' 'AP181' 'AP182'
     'AP183' 'AP184' 'AP185' 'AP186' 'AP187' 'AP188' 'AP189' 'AP190' 'AP191'
     'AP192' 'AP193' 'AP194' 'AP195' 'AP196' 'AP197' 'AP198' 'AP199' 'AP200'
     'AP201' 'AP202' 'AP203' 'AP204' 'AP205' 'AP206' 'AP207' 'AP208' 'AP209'
     'AP210' 'AP211' 'AP212' 'AP213' 'AP214' 'AP215' 'AP216' 'AP217' 'AP218'
     'AP219' 'AP220' 'AP221' 'AP222' 'AP223' 'AP224' 'AP225' 'AP226' 'AP227'
     'AP228' 'AP229' 'AP230' 'AP231' 'AP232' 'AP233' 'AP234' 'AP235' 'AP236'
     'AP237' 'AP238' 'AP239' 'AP240' 'AP241' 'AP242' 'AP243' 'AP244' 'AP245'
     'AP246' 'AP247' 'AP248' 'AP249' 'AP250' 'AP251' 'AP252' 'AP253' 'AP254'
     'AP255' 'AP256' 'AP257' 'AP258' 'AP259' 'AP260' 'AP261' 'AP262' 'AP263'
     'AP264' 'AP265' 'AP266' 'AP267' 'AP268' 'AP269' 'AP270' 'AP271' 'AP272'
     'AP273' 'AP274' 'AP275' 'AP276' 'AP277' 'AP278' 'AP279' 'AP280' 'AP281'
     'AP282' 'AP283' 'AP284' 'AP285' 'AP286' 'AP287' 'AP288' 'AP289' 'AP290'
     'AP291' 'AP292' 'AP293' 'AP294' 'AP295' 'AP296' 'AP297' 'AP298' 'AP299'
     'AP300' 'AP301' 'AP302' 'AP303' 'AP304' 'AP305' 'AP306' 'AP307' 'AP308'
     'AP309' 'AP310' 'AP311' 'AP312' 'AP313' 'AP314' 'AP315' 'AP316' 'AP317'
     'AP318' 'AP319' 'AP320' 'AP321' 'AP322' 'AP323' 'AP324' 'AP325' 'AP326'
     'AP327' 'AP328' 'AP329' 'AP330' 'AP331' 'AP332' 'AP333' 'AP334' 'AP335'
     'AP336' 'AP337' 'AP338' 'AP339' 'AP340' 'AP341' 'AP342' 'AP343' 'AP344'
     'AP345' 'AP346' 'AP347' 'AP348' 'AP349' 'AP350' 'AP351' 'AP352' 'AP353'
     'AP354' 'AP355' 'AP356' 'AP357' 'AP358' 'AP359' 'AP360' 'AP361' 'AP362'
     'AP363' 'AP364' 'AP365' 'AP366' 'AP367' 'AP368' 'AP369' 'AP370' 'AP371'
     'AP372' 'AP373' 'AP374' 'AP375' 'AP376' 'AP377' 'AP378' 'AP379' 'AP380'
     'AP381' 'AP382' 'AP383']</details><details><summary><strong>group</strong></summary>[0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0]</details><details><summary><strong>inter_sample_shift</strong></summary>[0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385]</details></ul></details>



.. code::

    # by passing the `sorting_hybrid` object, we make sure that injected spikes are the same
    # this will take a bit more time because it's interpolating the templates to account for drifts
    recording_hybrid_with_drift, sorting_hybrid = sgen.generate_hybrid_recording(
        recording=recording_preproc,
        templates=templates_relocated,
        motion=motion_info["motion"],
        sorting=sorting_hybrid,
        relocate_units=False,
        seed=2308,
    )
    recording_hybrid_with_drift




.. raw:: html

    <div style='border:1px solid #ddd; padding:10px;'><strong>InjectDriftingTemplatesRecording: 384 channels - 30.0kHz - 1 segments - 58,715,724 samples - 1,957.19s (32.62 minutes) - float64 dtype - 167.99 GiB</strong></div><details style='margin-left: 10px;'>  <summary><strong>Channel IDs</strong></summary><ul>['imec0.ap#AP0' 'imec0.ap#AP1' 'imec0.ap#AP2' 'imec0.ap#AP3'
     'imec0.ap#AP4' 'imec0.ap#AP5' 'imec0.ap#AP6' 'imec0.ap#AP7'
     'imec0.ap#AP8' 'imec0.ap#AP9' 'imec0.ap#AP10' 'imec0.ap#AP11'
     'imec0.ap#AP12' 'imec0.ap#AP13' 'imec0.ap#AP14' 'imec0.ap#AP15'
     'imec0.ap#AP16' 'imec0.ap#AP17' 'imec0.ap#AP18' 'imec0.ap#AP19'
     'imec0.ap#AP20' 'imec0.ap#AP21' 'imec0.ap#AP22' 'imec0.ap#AP23'
     'imec0.ap#AP24' 'imec0.ap#AP25' 'imec0.ap#AP26' 'imec0.ap#AP27'
     'imec0.ap#AP28' 'imec0.ap#AP29' 'imec0.ap#AP30' 'imec0.ap#AP31'
     'imec0.ap#AP32' 'imec0.ap#AP33' 'imec0.ap#AP34' 'imec0.ap#AP35'
     'imec0.ap#AP36' 'imec0.ap#AP37' 'imec0.ap#AP38' 'imec0.ap#AP39'
     'imec0.ap#AP40' 'imec0.ap#AP41' 'imec0.ap#AP42' 'imec0.ap#AP43'
     'imec0.ap#AP44' 'imec0.ap#AP45' 'imec0.ap#AP46' 'imec0.ap#AP47'
     'imec0.ap#AP48' 'imec0.ap#AP49' 'imec0.ap#AP50' 'imec0.ap#AP51'
     'imec0.ap#AP52' 'imec0.ap#AP53' 'imec0.ap#AP54' 'imec0.ap#AP55'
     'imec0.ap#AP56' 'imec0.ap#AP57' 'imec0.ap#AP58' 'imec0.ap#AP59'
     'imec0.ap#AP60' 'imec0.ap#AP61' 'imec0.ap#AP62' 'imec0.ap#AP63'
     'imec0.ap#AP64' 'imec0.ap#AP65' 'imec0.ap#AP66' 'imec0.ap#AP67'
     'imec0.ap#AP68' 'imec0.ap#AP69' 'imec0.ap#AP70' 'imec0.ap#AP71'
     'imec0.ap#AP72' 'imec0.ap#AP73' 'imec0.ap#AP74' 'imec0.ap#AP75'
     'imec0.ap#AP76' 'imec0.ap#AP77' 'imec0.ap#AP78' 'imec0.ap#AP79'
     'imec0.ap#AP80' 'imec0.ap#AP81' 'imec0.ap#AP82' 'imec0.ap#AP83'
     'imec0.ap#AP84' 'imec0.ap#AP85' 'imec0.ap#AP86' 'imec0.ap#AP87'
     'imec0.ap#AP88' 'imec0.ap#AP89' 'imec0.ap#AP90' 'imec0.ap#AP91'
     'imec0.ap#AP92' 'imec0.ap#AP93' 'imec0.ap#AP94' 'imec0.ap#AP95'
     'imec0.ap#AP96' 'imec0.ap#AP97' 'imec0.ap#AP98' 'imec0.ap#AP99'
     'imec0.ap#AP100' 'imec0.ap#AP101' 'imec0.ap#AP102' 'imec0.ap#AP103'
     'imec0.ap#AP104' 'imec0.ap#AP105' 'imec0.ap#AP106' 'imec0.ap#AP107'
     'imec0.ap#AP108' 'imec0.ap#AP109' 'imec0.ap#AP110' 'imec0.ap#AP111'
     'imec0.ap#AP112' 'imec0.ap#AP113' 'imec0.ap#AP114' 'imec0.ap#AP115'
     'imec0.ap#AP116' 'imec0.ap#AP117' 'imec0.ap#AP118' 'imec0.ap#AP119'
     'imec0.ap#AP120' 'imec0.ap#AP121' 'imec0.ap#AP122' 'imec0.ap#AP123'
     'imec0.ap#AP124' 'imec0.ap#AP125' 'imec0.ap#AP126' 'imec0.ap#AP127'
     'imec0.ap#AP128' 'imec0.ap#AP129' 'imec0.ap#AP130' 'imec0.ap#AP131'
     'imec0.ap#AP132' 'imec0.ap#AP133' 'imec0.ap#AP134' 'imec0.ap#AP135'
     'imec0.ap#AP136' 'imec0.ap#AP137' 'imec0.ap#AP138' 'imec0.ap#AP139'
     'imec0.ap#AP140' 'imec0.ap#AP141' 'imec0.ap#AP142' 'imec0.ap#AP143'
     'imec0.ap#AP144' 'imec0.ap#AP145' 'imec0.ap#AP146' 'imec0.ap#AP147'
     'imec0.ap#AP148' 'imec0.ap#AP149' 'imec0.ap#AP150' 'imec0.ap#AP151'
     'imec0.ap#AP152' 'imec0.ap#AP153' 'imec0.ap#AP154' 'imec0.ap#AP155'
     'imec0.ap#AP156' 'imec0.ap#AP157' 'imec0.ap#AP158' 'imec0.ap#AP159'
     'imec0.ap#AP160' 'imec0.ap#AP161' 'imec0.ap#AP162' 'imec0.ap#AP163'
     'imec0.ap#AP164' 'imec0.ap#AP165' 'imec0.ap#AP166' 'imec0.ap#AP167'
     'imec0.ap#AP168' 'imec0.ap#AP169' 'imec0.ap#AP170' 'imec0.ap#AP171'
     'imec0.ap#AP172' 'imec0.ap#AP173' 'imec0.ap#AP174' 'imec0.ap#AP175'
     'imec0.ap#AP176' 'imec0.ap#AP177' 'imec0.ap#AP178' 'imec0.ap#AP179'
     'imec0.ap#AP180' 'imec0.ap#AP181' 'imec0.ap#AP182' 'imec0.ap#AP183'
     'imec0.ap#AP184' 'imec0.ap#AP185' 'imec0.ap#AP186' 'imec0.ap#AP187'
     'imec0.ap#AP188' 'imec0.ap#AP189' 'imec0.ap#AP190' 'imec0.ap#AP191'
     'imec0.ap#AP192' 'imec0.ap#AP193' 'imec0.ap#AP194' 'imec0.ap#AP195'
     'imec0.ap#AP196' 'imec0.ap#AP197' 'imec0.ap#AP198' 'imec0.ap#AP199'
     'imec0.ap#AP200' 'imec0.ap#AP201' 'imec0.ap#AP202' 'imec0.ap#AP203'
     'imec0.ap#AP204' 'imec0.ap#AP205' 'imec0.ap#AP206' 'imec0.ap#AP207'
     'imec0.ap#AP208' 'imec0.ap#AP209' 'imec0.ap#AP210' 'imec0.ap#AP211'
     'imec0.ap#AP212' 'imec0.ap#AP213' 'imec0.ap#AP214' 'imec0.ap#AP215'
     'imec0.ap#AP216' 'imec0.ap#AP217' 'imec0.ap#AP218' 'imec0.ap#AP219'
     'imec0.ap#AP220' 'imec0.ap#AP221' 'imec0.ap#AP222' 'imec0.ap#AP223'
     'imec0.ap#AP224' 'imec0.ap#AP225' 'imec0.ap#AP226' 'imec0.ap#AP227'
     'imec0.ap#AP228' 'imec0.ap#AP229' 'imec0.ap#AP230' 'imec0.ap#AP231'
     'imec0.ap#AP232' 'imec0.ap#AP233' 'imec0.ap#AP234' 'imec0.ap#AP235'
     'imec0.ap#AP236' 'imec0.ap#AP237' 'imec0.ap#AP238' 'imec0.ap#AP239'
     'imec0.ap#AP240' 'imec0.ap#AP241' 'imec0.ap#AP242' 'imec0.ap#AP243'
     'imec0.ap#AP244' 'imec0.ap#AP245' 'imec0.ap#AP246' 'imec0.ap#AP247'
     'imec0.ap#AP248' 'imec0.ap#AP249' 'imec0.ap#AP250' 'imec0.ap#AP251'
     'imec0.ap#AP252' 'imec0.ap#AP253' 'imec0.ap#AP254' 'imec0.ap#AP255'
     'imec0.ap#AP256' 'imec0.ap#AP257' 'imec0.ap#AP258' 'imec0.ap#AP259'
     'imec0.ap#AP260' 'imec0.ap#AP261' 'imec0.ap#AP262' 'imec0.ap#AP263'
     'imec0.ap#AP264' 'imec0.ap#AP265' 'imec0.ap#AP266' 'imec0.ap#AP267'
     'imec0.ap#AP268' 'imec0.ap#AP269' 'imec0.ap#AP270' 'imec0.ap#AP271'
     'imec0.ap#AP272' 'imec0.ap#AP273' 'imec0.ap#AP274' 'imec0.ap#AP275'
     'imec0.ap#AP276' 'imec0.ap#AP277' 'imec0.ap#AP278' 'imec0.ap#AP279'
     'imec0.ap#AP280' 'imec0.ap#AP281' 'imec0.ap#AP282' 'imec0.ap#AP283'
     'imec0.ap#AP284' 'imec0.ap#AP285' 'imec0.ap#AP286' 'imec0.ap#AP287'
     'imec0.ap#AP288' 'imec0.ap#AP289' 'imec0.ap#AP290' 'imec0.ap#AP291'
     'imec0.ap#AP292' 'imec0.ap#AP293' 'imec0.ap#AP294' 'imec0.ap#AP295'
     'imec0.ap#AP296' 'imec0.ap#AP297' 'imec0.ap#AP298' 'imec0.ap#AP299'
     'imec0.ap#AP300' 'imec0.ap#AP301' 'imec0.ap#AP302' 'imec0.ap#AP303'
     'imec0.ap#AP304' 'imec0.ap#AP305' 'imec0.ap#AP306' 'imec0.ap#AP307'
     'imec0.ap#AP308' 'imec0.ap#AP309' 'imec0.ap#AP310' 'imec0.ap#AP311'
     'imec0.ap#AP312' 'imec0.ap#AP313' 'imec0.ap#AP314' 'imec0.ap#AP315'
     'imec0.ap#AP316' 'imec0.ap#AP317' 'imec0.ap#AP318' 'imec0.ap#AP319'
     'imec0.ap#AP320' 'imec0.ap#AP321' 'imec0.ap#AP322' 'imec0.ap#AP323'
     'imec0.ap#AP324' 'imec0.ap#AP325' 'imec0.ap#AP326' 'imec0.ap#AP327'
     'imec0.ap#AP328' 'imec0.ap#AP329' 'imec0.ap#AP330' 'imec0.ap#AP331'
     'imec0.ap#AP332' 'imec0.ap#AP333' 'imec0.ap#AP334' 'imec0.ap#AP335'
     'imec0.ap#AP336' 'imec0.ap#AP337' 'imec0.ap#AP338' 'imec0.ap#AP339'
     'imec0.ap#AP340' 'imec0.ap#AP341' 'imec0.ap#AP342' 'imec0.ap#AP343'
     'imec0.ap#AP344' 'imec0.ap#AP345' 'imec0.ap#AP346' 'imec0.ap#AP347'
     'imec0.ap#AP348' 'imec0.ap#AP349' 'imec0.ap#AP350' 'imec0.ap#AP351'
     'imec0.ap#AP352' 'imec0.ap#AP353' 'imec0.ap#AP354' 'imec0.ap#AP355'
     'imec0.ap#AP356' 'imec0.ap#AP357' 'imec0.ap#AP358' 'imec0.ap#AP359'
     'imec0.ap#AP360' 'imec0.ap#AP361' 'imec0.ap#AP362' 'imec0.ap#AP363'
     'imec0.ap#AP364' 'imec0.ap#AP365' 'imec0.ap#AP366' 'imec0.ap#AP367'
     'imec0.ap#AP368' 'imec0.ap#AP369' 'imec0.ap#AP370' 'imec0.ap#AP371'
     'imec0.ap#AP372' 'imec0.ap#AP373' 'imec0.ap#AP374' 'imec0.ap#AP375'
     'imec0.ap#AP376' 'imec0.ap#AP377' 'imec0.ap#AP378' 'imec0.ap#AP379'
     'imec0.ap#AP380' 'imec0.ap#AP381' 'imec0.ap#AP382' 'imec0.ap#AP383'] </details><details style='margin-left: 10px;'>  <summary><strong>Annotations</strong></summary><ul><li> <strong> is_filtered </strong>: True</li><li> <strong> saturation_threshold_uV </strong>: 1200.0</li></details><details style='margin-left: 10px;'><summary><strong>Properties</strong></summary><ul><details><summary><strong>gain_to_uV</strong></summary>[2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375]</details><details><summary><strong>offset_to_uV</strong></summary>[0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0]</details><details><summary><strong>physical_unit</strong></summary>['uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV' 'uV'
     'uV' 'uV' 'uV' 'uV' 'uV' 'uV']</details><details><summary><strong>gain_to_physical_unit</strong></summary>[2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375 2.34375
     2.34375 2.34375 2.34375 2.34375 2.34375 2.34375]</details><details><summary><strong>offset_to_physical_unit</strong></summary>[0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.
     0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]</details><details><summary><strong>channel_name</strong></summary>['AP0' 'AP1' 'AP2' 'AP3' 'AP4' 'AP5' 'AP6' 'AP7' 'AP8' 'AP9' 'AP10' 'AP11'
     'AP12' 'AP13' 'AP14' 'AP15' 'AP16' 'AP17' 'AP18' 'AP19' 'AP20' 'AP21'
     'AP22' 'AP23' 'AP24' 'AP25' 'AP26' 'AP27' 'AP28' 'AP29' 'AP30' 'AP31'
     'AP32' 'AP33' 'AP34' 'AP35' 'AP36' 'AP37' 'AP38' 'AP39' 'AP40' 'AP41'
     'AP42' 'AP43' 'AP44' 'AP45' 'AP46' 'AP47' 'AP48' 'AP49' 'AP50' 'AP51'
     'AP52' 'AP53' 'AP54' 'AP55' 'AP56' 'AP57' 'AP58' 'AP59' 'AP60' 'AP61'
     'AP62' 'AP63' 'AP64' 'AP65' 'AP66' 'AP67' 'AP68' 'AP69' 'AP70' 'AP71'
     'AP72' 'AP73' 'AP74' 'AP75' 'AP76' 'AP77' 'AP78' 'AP79' 'AP80' 'AP81'
     'AP82' 'AP83' 'AP84' 'AP85' 'AP86' 'AP87' 'AP88' 'AP89' 'AP90' 'AP91'
     'AP92' 'AP93' 'AP94' 'AP95' 'AP96' 'AP97' 'AP98' 'AP99' 'AP100' 'AP101'
     'AP102' 'AP103' 'AP104' 'AP105' 'AP106' 'AP107' 'AP108' 'AP109' 'AP110'
     'AP111' 'AP112' 'AP113' 'AP114' 'AP115' 'AP116' 'AP117' 'AP118' 'AP119'
     'AP120' 'AP121' 'AP122' 'AP123' 'AP124' 'AP125' 'AP126' 'AP127' 'AP128'
     'AP129' 'AP130' 'AP131' 'AP132' 'AP133' 'AP134' 'AP135' 'AP136' 'AP137'
     'AP138' 'AP139' 'AP140' 'AP141' 'AP142' 'AP143' 'AP144' 'AP145' 'AP146'
     'AP147' 'AP148' 'AP149' 'AP150' 'AP151' 'AP152' 'AP153' 'AP154' 'AP155'
     'AP156' 'AP157' 'AP158' 'AP159' 'AP160' 'AP161' 'AP162' 'AP163' 'AP164'
     'AP165' 'AP166' 'AP167' 'AP168' 'AP169' 'AP170' 'AP171' 'AP172' 'AP173'
     'AP174' 'AP175' 'AP176' 'AP177' 'AP178' 'AP179' 'AP180' 'AP181' 'AP182'
     'AP183' 'AP184' 'AP185' 'AP186' 'AP187' 'AP188' 'AP189' 'AP190' 'AP191'
     'AP192' 'AP193' 'AP194' 'AP195' 'AP196' 'AP197' 'AP198' 'AP199' 'AP200'
     'AP201' 'AP202' 'AP203' 'AP204' 'AP205' 'AP206' 'AP207' 'AP208' 'AP209'
     'AP210' 'AP211' 'AP212' 'AP213' 'AP214' 'AP215' 'AP216' 'AP217' 'AP218'
     'AP219' 'AP220' 'AP221' 'AP222' 'AP223' 'AP224' 'AP225' 'AP226' 'AP227'
     'AP228' 'AP229' 'AP230' 'AP231' 'AP232' 'AP233' 'AP234' 'AP235' 'AP236'
     'AP237' 'AP238' 'AP239' 'AP240' 'AP241' 'AP242' 'AP243' 'AP244' 'AP245'
     'AP246' 'AP247' 'AP248' 'AP249' 'AP250' 'AP251' 'AP252' 'AP253' 'AP254'
     'AP255' 'AP256' 'AP257' 'AP258' 'AP259' 'AP260' 'AP261' 'AP262' 'AP263'
     'AP264' 'AP265' 'AP266' 'AP267' 'AP268' 'AP269' 'AP270' 'AP271' 'AP272'
     'AP273' 'AP274' 'AP275' 'AP276' 'AP277' 'AP278' 'AP279' 'AP280' 'AP281'
     'AP282' 'AP283' 'AP284' 'AP285' 'AP286' 'AP287' 'AP288' 'AP289' 'AP290'
     'AP291' 'AP292' 'AP293' 'AP294' 'AP295' 'AP296' 'AP297' 'AP298' 'AP299'
     'AP300' 'AP301' 'AP302' 'AP303' 'AP304' 'AP305' 'AP306' 'AP307' 'AP308'
     'AP309' 'AP310' 'AP311' 'AP312' 'AP313' 'AP314' 'AP315' 'AP316' 'AP317'
     'AP318' 'AP319' 'AP320' 'AP321' 'AP322' 'AP323' 'AP324' 'AP325' 'AP326'
     'AP327' 'AP328' 'AP329' 'AP330' 'AP331' 'AP332' 'AP333' 'AP334' 'AP335'
     'AP336' 'AP337' 'AP338' 'AP339' 'AP340' 'AP341' 'AP342' 'AP343' 'AP344'
     'AP345' 'AP346' 'AP347' 'AP348' 'AP349' 'AP350' 'AP351' 'AP352' 'AP353'
     'AP354' 'AP355' 'AP356' 'AP357' 'AP358' 'AP359' 'AP360' 'AP361' 'AP362'
     'AP363' 'AP364' 'AP365' 'AP366' 'AP367' 'AP368' 'AP369' 'AP370' 'AP371'
     'AP372' 'AP373' 'AP374' 'AP375' 'AP376' 'AP377' 'AP378' 'AP379' 'AP380'
     'AP381' 'AP382' 'AP383']</details><details><summary><strong>group</strong></summary>[0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
     0 0 0 0 0 0 0 0 0 0 0 0 0 0]</details><details><summary><strong>inter_sample_shift</strong></summary>[0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385
     0.         0.         0.07692308 0.07692308 0.15384615 0.15384615
     0.23076923 0.23076923 0.30769231 0.30769231 0.38461538 0.38461538
     0.46153846 0.46153846 0.53846154 0.53846154 0.61538462 0.61538462
     0.69230769 0.69230769 0.76923077 0.76923077 0.84615385 0.84615385]</details></ul></details>



We can use the ``SortingAnalyzer`` to estimate spike locations and plot
them:

.. code::

    # construct analyzers and compute spike locations
    analyzer_hybrid_ignore_drift = si.create_sorting_analyzer(sorting_hybrid, recording_hybrid_ignore_drift)
    analyzer_hybrid_ignore_drift.compute(["random_spikes", "templates"])
    analyzer_hybrid_ignore_drift.compute("spike_locations", method="grid_convolution")

    analyzer_hybrid_with_drift = si.create_sorting_analyzer(sorting_hybrid, recording_hybrid_with_drift)
    analyzer_hybrid_with_drift.compute(["random_spikes", "templates"])
    analyzer_hybrid_with_drift.compute("spike_locations", method="grid_convolution")



.. parsed-literal::

    estimate_templates_with_accumulator (workers: 16 processes fork):   0%|          | 0/1958 [00:00<?, ?it/s]



.. parsed-literal::

    spike_locations (workers: 16 processes fork):   0%|          | 0/1958 [00:00<?, ?it/s]



.. parsed-literal::

    estimate_templates_with_accumulator (workers: 16 processes fork):   0%|          | 0/1958 [00:00<?, ?it/s]



.. parsed-literal::

    spike_locations (workers: 16 processes fork):   0%|          | 0/1958 [00:00<?, ?it/s]




.. parsed-literal::

    <spikeinterface.postprocessing.spike_locations.ComputeSpikeLocations at 0x7f4788533250>



Let’s plot the added hybrid spikes using the drift maps:

.. code::

    fig, axs = plt.subplots(ncols=2, figsize=(10, 7), sharex=True, sharey=True)
    _ = sw.plot_drift_raster_map(
        peaks=motion_info["peaks"],
        peak_locations=motion_info["peak_locations"],
        recording=recording_preproc,
        cmap="Greys_r",
        scatter_decimate=10,
        ax=axs[0],
    )
    _ = sw.plot_drift_raster_map(
        sorting_analyzer=analyzer_hybrid_ignore_drift,
        color_amplitude=False,
        color="r",
        scatter_decimate=10,
        ax=axs[0]
    )
    _ = sw.plot_drift_raster_map(
        peaks=motion_info["peaks"],
        peak_locations=motion_info["peak_locations"],
        recording=recording_preproc,
        cmap="Greys_r",
        scatter_decimate=10,
        ax=axs[1],
    )
    _ = sw.plot_drift_raster_map(
        sorting_analyzer=analyzer_hybrid_with_drift,
        color_amplitude=False,
        color="b",
        scatter_decimate=10,
        ax=axs[1]
    )
    axs[0].set_title("Hybrid spikes\nIgnoring drift")
    axs[1].set_title("Hybrid spikes\nAccounting for drift")
    axs[0].set_xlim(1000, 1500)
    axs[0].set_ylim(500, 2500)




.. parsed-literal::

    (500.0, 2500.0)




.. image:: benchmark_with_hybrid_recordings_files/benchmark_with_hybrid_recordings_27_1.png


We can see that clearly following drift is essential in order to
properly blend the hybrid spikes into the recording!

Ground-truth study
------------------

In this section we will use the hybrid recording to benchmark a few
spike sorters:

-  ``Kilosort4``
-  ``Lupin``
-  ``Spyking-CIRCUS 2``

.. code::

    # to speed up computations, let's first dump the recording to binary
    recording_hybrid_bin = recording_hybrid_with_drift.save(
        folder=workdir / "hybrid_bin",
        dtype="float32",
        overwrite=True
    )

.. code::

    datasets = {
        "hybrid": (recording_hybrid_bin, sorting_hybrid),
    }

    cases = {
        ("kilosort4", "hybrid"): {
            "label": "KS4",
            "dataset": "hybrid",
            "params": {"sorter_name": "kilosort4", "nblocks": 5},
        },
        ("lupin", "hybrid"): {
            "label": "lupin",
            "dataset": "hybrid",
            "params": {"sorter_name": "lupin", "apply_motion_correction": True},
        },
        ("sc2", "hybrid"): {
            "label": "spykingcircus2",
            "dataset": "hybrid",
            "params": {
                "sorter_name": "spykingcircus2",
            },
        },
    }

.. code::

    study_folder = workdir / "gt_study"

    study = SorterStudy.create(study_folder, datasets=datasets, cases=cases)

.. code::

    # run the spike sorting jobs
    study.run(verbose=False, keep=True)

.. code::

    # run the comparisons
    study.compute_results(exhaustive_gt=False)

Plot performances
-----------------

Given that we know the exactly where we injected the hybrid spikes, we
can now compute and plot performance metrics: accuracy, precision, and
recall.

In the following plot, the x axis is the unit index, while the y axis is
the performance metric. The units are sorted by performance.

.. code::

    fig_perf = study.plot_performances_ordered(figsize=(12, 7))



.. image:: benchmark_with_hybrid_recordings_files/benchmark_with_hybrid_recordings_36_0.png


From the performance plots, we can see that ``Kilosort4`` and ``Lupin``
both perform well on this drifting recording, while ``SpyKING CIRCUS 2``
finds fewer hybrid units.

``Kilosort4`` finds the most units with an accuracy greater than 80% (47
out of 68), followed by ``Lupin`` (38) and ``SpyKING CIRCUS 2`` (24).
``Lupin`` has the highest precision (it rarely finds spikes when it
shouldn’t) and matches the most hybrid units overall (60 with an
accuracy above 50%), but with a lower recall (finding all spikes in the
ground truth) on the harder units.

Note that we enabled motion correction for ``Lupin``
(``apply_motion_correction=True``), which is off by default: on a
drifting recording like this one, it is essential to correct for motion!

In this example, we showed how to:

-  Access and fetch templates from the SpikeInterface template database
-  Manipulate templates (scaling/relocating)
-  Construct hybrid recordings accounting for drifts
-  Use the ``SorterStudy`` to benchmark different sorters

The hybrid framework can be extended to target multiple recordings from
different brain regions and species and creating recordings of
increasing complexity to challenge the existing sorters!

In addition, hybrid studies can also be used to fine-tune spike sorting
parameters on specific datasets.

**Are you ready to try it on your data?**
