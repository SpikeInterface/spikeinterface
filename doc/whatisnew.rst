.. _releasenotes:

=============
Release notes
=============


.. toctree::
  :maxdepth: 1

  releases/0.106.1.rst
  releases/0.106.0.rst
  releases/0.105.4.rst
  releases/0.105.3.rst
  releases/0.105.2.rst
  releases/0.105.1.rst
  releases/0.105.0.rst
  releases/0.104.9.rst
  releases/0.104.8.rst
  releases/0.104.7.rst
  releases/0.104.6.rst
  releases/0.104.5.rst
  releases/0.104.4.rst
  releases/0.104.3.rst
  releases/0.104.2.rst
  releases/0.104.1.rst
  releases/0.104.0.rst
  releases/0.103.2.rst
  releases/0.103.1.rst
  releases/0.103.0.rst
  releases/0.102.3.rst
  releases/0.102.2.rst
  releases/0.102.1.rst
  releases/0.102.0.rst
  releases/0.101.2.rst
  releases/0.101.1.rst
  releases/0.101.0.rst
  releases/0.100.8.rst
  releases/0.100.7.rst
  releases/0.100.6.rst
  releases/0.100.5.rst
  releases/0.100.4.rst
  releases/0.100.3.rst
  releases/0.100.2.rst
  releases/0.100.1.rst
  releases/0.100.0.rst
  releases/0.99.1.rst
  releases/0.99.0.rst
  releases/0.98.2.rst
  releases/0.98.1.rst
  releases/0.98.0.rst
  releases/0.97.1.rst
  releases/0.97.0.rst
  releases/0.96.1.rst
  releases/0.96.0.rst
  releases/0.95.1.rst
  releases/0.95.0.rst
  releases/0.94.0.rst
  releases/0.93.0.rst
  releases/0.92.0.rst
  releases/0.91.0.rst
  releases/0.90.1.rst
  releases/0.90.0.rst
  releases/0.13.0.rst
  releases/0.12.0.rst
  releases/0.11.0.rst
  releases/0.10.0.rst
  releases/0.9.9.rst
  releases/0.9.1.rst


Version 0.106.1/2
=================

Minor releases with bug fixes

Version 0.106.0
===============

* Added support for Zarr v3, with zarr shards computed one chunk at a time and waveforms extracted directly to Zarr datasets (#4260, #4907, #4708)
* Added session displacement generation to the generators and motion correction modules (#3231)
* Added the ``VanillaSort`` external sorter and the ``NeuroExplorerSortingExtractor`` (#4832, #4825)
* Added support for Python 3.14 (#4173)
* Removed the ``BaseSnippets`` class (#4839)
* Reduced peak memory usage in several preprocessors (``gaussian_filter``, filters) and in extensions through ``SpikeRetriever`` and ``UnitSelectionSorting`` optimizations (#4903, #4840, #4809, #4783)
* Significant speedups in template similarity (#4785), amplitude scalings (#4870), phase shift and ``gaussian_filter`` FFTs (#4802, #4853), and Wobble peak search (#4782)

Versions 0.105.1/6
==================

* Minor releases with bug fixes and performance improvements

Version 0.105.0
===============

* Added ``dartsort`` [Boussard2023]_ as an external sorter, run with ``run_sorter("dartsort")`` (#2125)
* Generalized the chunking machinery: the recording-specific chunking code is now a reusable ``TimeSeries`` base class, plus ``TimeSeriesChunkExecutor``, so that any object chunkable along the time axis reuses the same parallelization and time handling (#4472, #4533)
* ``main_channel_indices`` and the ``main_channel_id`` sorting property replace ``peak_sign`` across postprocessing and metrics. The main channel is now set once on the analyzer, and sorters such as Kilosort and ``dartsort`` set it directly (#4624, #4672, #4733, #4725)
* ``SortingAnalyzer`` gained a ``lazy`` mode, which keeps the spike vector and extension data as memmaps / Zarr arrays and defers loading until first access, and an independent ``read_only`` mode (#4623, #4709, #4713) (see: :doc:`/modules/core`)
* Node pipelines can gather results straight to disk with ``GatherToZarr``, so pipeline node extension data no longer has to fit in memory (#4703)
* Reworked probe handling around ``ProbeGroup``: ``set_probe`` and ``set_probegroup`` now act in place, while the new ``select_channels_with_probe`` and ``select_channels_with_probegroup`` return a new recording (#4465)
* Added the ``detect_and_remove_artifacts`` preprocessor, with ``"envelope"`` and ``"saturation"`` detection, a separate ``recording_to_detect``, and ``"zeros"`` / ``"noise"`` / ``"apodization"`` silencing modes (#4539)
* Added antialiased decimation (``decimate(..., antialias=True)``) and support for non-integer resampling rates (#4621)
* Added ``SortingAnalyzer.split_by()`` to split an aggregated analyzer into per-group analyzers (#4660), and ``read_kilosort4_motion`` to build a ``Motion`` object from a Kilosort4 output folder (#4518)
* Significant speedups in multi-segment synchrony metrics (#4770), duplicated spike removal (#4614), amplitude scalings (#4764, #4759, #4786), PCA over all spikes (#4488), NWB sorting loading (#4662), spike vector handling (#4618, #4695, #4581), and import time (#4641, #4644, #4650, #4651)

Versions 0.104.1/9
==================

* Minor releases with bug fixes

Version 0.104.0
===============

* Added support for ``Bombcell`` [Fabre]_, for unit curation, including new and updated template metrics (#4306)
* Added ``LUPIN`` [Garcia2024]_ as an internal sorter (#4192)
* Added support for ``SLAy`` [Koukuntla]_, for automated unit merges (#4190)
* Added ``valid_unit_periods`` postprocessing extension, based on NeuroPyxles [npyx]_ (#4299, #4302)
* Added ``AutoCorrelograms`` postprocessing extension (#4307)
* Added support for double-sided probes (#4272)
* Added ``SequentialCuration``, allowing for chains of curations to be applied to analyzers (#4298)
* Added support for FigPack, to eventually superseed SortingView (#4364)
* Added ``detect_saturation_periods`` and ``detect_artifact_periods_by_envelope`` preprocessing steps (#3715, #4297)
* Major refactor and debugging of the ``Metrics`` postprocessing module (#4183, #4362, #4355, #4353, #4342, #4292) (see: :doc:`/modules/metrics`)
* Significant speedups in ``Metrics`` (#4308, #4363) and ``SortingComponents`` (#4402, #4341) modules, and in correlograms (#4305) and template similarity (#4343) computations.

* API and breaking changes:

    * Specific metrics functions now imported from different sub module (see: :doc:`/modules/metrics/`)
    * ``snr`` quality metric calculation now uses median rather than mean (see: :doc:`/modules/metrics/quality_metrics`)
    * Metric name "peak_to_valley" has been renamed to "peak_to_trough_duration" for clarity. This name change will be applied automatically on load of older analzyers. (see: :doc:`/modules/metrics/template_metrics`)
    * The function to do UnitRefine curation has been renamed from ``auto_label_units`` to ``unitrefine_label_units`` (see :py:func:`~spikeinterface.curation.unitrefine_label_units`)
    * Remove support for Python 3.9

Versions 0.103.1/2
==================

* Minor releases with bug fixes


Version 0.103.0
===============

* Simplified pipelines for group processing (#4005, #4037) (see :ref:`process_by_group`)
* Added curation pydantic model and splitting in curation module (#3760, #3817)
* Added ``PreprocessingPipeline`` class to handle, represent, and reproduce preprocessing steps (#3438, #4000, #3685)
* Added ``3D-ACG`` postprocessing extension (#3860) and ``noise_cutoff`` quality metric (#4072)
* Added ``RTSort`` as an external sorter (#3597)
* Upgraded ``SpykingCircus2`` and ``Tridesclous2`` to ``v2025.07`` (#3923)
* API and breaking changes:

    * ``return_scaled`` --> ``return_in_uV`` in ``BaseRecording.get_traces()`` (#3794, #4090, #4093)
    * ``is_scaled`` --> ``is_in_uV`` in ``Templates`` class (#4036)
    * Unsigned integers not automatically cast to signed integers anymore in preprocessing (#3982) (see :ref:`unsigned_to_signed`)


Versions 0.102.1/3
==================

* Minor releases with bug fixes

Version 0.102.0
===============

* Added auto-label functions in curation module (#2918)
* Refactored and improved auto-merge functions in curation module (#3435, #3601)
* Added `spikeinterface.load()` function to load any SpikeInterface object (#3613, #3651)
* Improved handling of time in base recording (#3509, #3623)
* Multi-segment handling of motion interpolation (#3659)
* Support for Numpy 2.0 and Zarr<3.0 (#3481,#3598)

Versions 0.101.1/2
==================

* Minor releases with bug fixes

Version 0.101.1
===============

* Enabled support for consolidated Zarr-backend for `SortingAnalyzer`, including cloud support (#3314, #3318, #3349, #3351)
* Improved support for Kilosort4 **ONLY VERSIONS >= 4.0.16** (#3339, #3276)
* Skip recomputation of quality and template metrics if already computed (#3292)
* Improved `estimate_sparsity` with new `amplitude` method and deprecated `from_ptp` option (#3369)
* Dropped support for Python<3.9 (#3267)


Version 0.101.0
===============

* Implementation of `SortingAnalyzer` (#2398)
* Improved auto-merging functions and enable `SortingAnalyzer` to merge units and extensions (#3043, #3154, #3203)
* Added framework for hybrid recording generation (#2436, #2769, #2857)
* Refactored motion correction with the `Motion` class and the DREDGE AP and LFP methods (#2915, #3062)
* Extendeded benchmarking of `sortingcomponents` (#2501, #2518, #2586, #2811, #2959)
* Added a powerful drift generator module (#2683)

Version 0.101.0rc1
==================

* Release candidate for version 0.101.0 (15th July 2024)

Version 0.101.0rc0
==================

* Release candidate for version 0.101.0 (8th June 2024)

Version 0.100.8
===============

* Minor release with bug fixes

Version 0.100.7
===============

* Minor release with bug fixes


Version 0.100.6
===============

* Minor release with bug fixes


Version 0.100.5
===============

* Minor release with bug fixes


Version 0.100.4
===============

* Minor release with extended compression capability for Zarr


Version 0.100.3
===============

* Minor release with bug fixes for Zarr compressor and NWB in container


Version 0.100.2
===============

* Minor release with fix for running Kilosort4 with GPU support in container


Version 0.100.1
===============

* Minor release with some bug fixes and Kilosort4 support


Version 0.100.0
===============

* Several improvements and bug fixes for Windows users
* Important refactoring of NWB extractors:
  * implemented direct backend implementation (to avoid using `pynwb`)
  * sped up streaming using `remfile`
  * added support for `zarr` backend
* Removed `joblib` dependency in favor of `ParallelProcessExecutor`
* Improved flexibility when running sorters in containers by adding several options for installing `spikeinterface`
* Add `Templates` class to core, which handles unit templates and sparsity (#1982)
* Added Zarr-backend to `Sorting` objects (`sorting.save(folder="...", format="zarr")`) (#2403)
* Added `SharedmemRecording` for shared memory recordings (#2365)
* Added machinery for moving/interpolating templates for generating hybrid recordings with drift (#2291)
* Added new fast method for unit/spike/peak localization: `grid_convolution` (#2172)


Version 0.99.1
==============

* Minor release with some bug fixes


Version 0.99.0
==============

* Refactored :code:`core.generate` module to create high-quality lazy ground-truth data
* Added DeepInterpolation training, transfer, and inference to preprocessing
* Added new quality_metrics (synchrony, firing_range, amplitude_cv)
* Added new template metrics (num positive/negative peaks + multi-channel metrics: velocities, spread, exp. decay)
* Important improvements to internal sorters (especially Spyking Circus 2)
* Ported all widgets to "new" API and dismantled legacy widgets
* Extensive clean-up of docstrings, code style, and documentation


Version 0.98.2
==============

* Minor release with some bug fixes


Version 0.98.1
==============

* Minor release with some bug fixes


Version 0.98.0
==============

* Implemented motion correction framework in SpikeInterface
* Added "grid convolution" as localization method
* Added amplitude_scaling implementation in postprocessing
* Improved container support for docker and singularity
* Improved implementation and performance of quality metrics module
* Extensive additions to :code:`sortingcomponents`` module (pipeline nodes, waveform denoising, sparsity)
* :code:`_ind` to :code:`_index` in complex dtype representation for peak and spikes

Version 0.97.1
==============

* Minor release with some bug fixes and minor new features


Version 0.97.0
==============

* Implemented "sparse" waveforms in core and propagated to all modules:

  * Add waveform extractor :code:`save()` function and Zarr backend
  * Dense waveforms can be saved as sparse with the :code:`save()` function
  * Sparse waveforms can be extracted directly with :code:`sparse=True`
* Added IBL preprocessing tools for Neuropixels:

  * Bad channel detection
  * Channel interpolation
  * High-pass spatial filter
* | Add subfolder for sorter output ("output_folder/sorter_output") and :code:`sorting_info` field to Sorting,
  | so that "sorter_output" can be deleted without deleting metadata and :code:`sorting_info`
* Refactor Quality Metrics module:

  * Improve parameter handling
  * Unified naming and conventions
  * Add missing metrics: drift, amp medians, sliding_rp_violations
* Extended Motion estimation and motion correction, which is now ready to use
* Removed deprecated functions/modules:

  * :code:`toolkit` module
  * :code:`symmetrize` argument from compute_correlograms
  * :code:`localize_units` from postprocessing

* Major rewrite of the docs, with extensive module-specific documentation


Version 0.96.1
==============

* Bump up probeinterface version to 0.2.14 to fix bug in reading SpikeGLX contact locations

Version 0.96.0
==============

* Change setup.py to pyproject.toml
* Enable loading waveform extractor without recording and with pre-existing sorting
* Implement NpzFolder for saving Sorting object
* Implement in-memory waveform extensions
* Improve NEO event handling
* Modify pyks for IBL version
* Implement sparse PCA
* Extend comparison to multi-segment sortings
* Various improvements to widgets modules

Version 0.95.1
==============

* Widgets: Fix creation of 2D axes when figure is passed
* Widgets: Add check for matplotlib backend when using ipywidgets

Version 0.95.0
==============

* Add `BaseSnippets` object to handle waveform cutouts
* Sacrificed `toolkit` in favor of: `preprocessing`, `postprocessing`, `qualitymetrics`, and `curation` modules
* Major refactoring widget module to allow for multiple backends
  * `matplotlib`
  * `ipywidgets`
  * `sortingview`
* First implementations of (experimental) `sortingcomponents`-based sorters:
  * `spykingcircus2`
  * `tridesclous2`

Version 0.94.0
==============

* Refactor WaveformExtractor with waveform_tools
* Implement Zarr backend for save()
* Read IBL compressed files
* Phase shift (destripe) preprocessor
* Test are run partially : faster GH actions
* Many improvement in sorting compnents: template matching, select_peaks, motion_estimation, motion_correction

Version 0.93.0
==============

* add WaveformExtractorExtension (PC, qualitymetrics, spike amplitudes)
  to automatically store and retrieve processed data waveforms folder
* add singularity integration in run_sorter
* add a link to the originating recording to the sorting object
* new framework for collision benchmark
* refactor comparison module and add TemplateComparison
* add template_matching module (experimental)
* add motion_correction module (experimental)


Version 0.92.0
==============

* many improvements in toolkit module
* added spike unit localization
* handle time vector in base recording

Version 0.91.0
==============

* Major improvements and bug-fixes.
* Improvements for spikeinterface-gui.

Version 0.90.1
==============

* Minor release  - bug fixes

Version 0.90.0
==============

* Major release:

  * many API modifications : no backward compatibility
  * contains all subpackages
  * get_traces() has transposed shape (time x channels)
  * handles multi segment
  * new WaveformExtractor object to handle waveforms computation
  * new Event object to handle epochs and events


LEGACY API
----------

Version 0.13.0
==============

  * Final release of version 0.1X - bug fixes

Version 0.12.0
==============

  * Major update: API change for get_traces to enable return_scaled

Version 0.11.0
==============

  * Bug fixes and improvements on efficiency

Version 0.10.0
==============

  * Minor updates and bug fixes for biorXiv preprint

Version 0.9.9
==============

  * Major updates and bug fixes to all packages - pre-release

Version 0.9.1
==============

  * First SpikeInterface pre-release
