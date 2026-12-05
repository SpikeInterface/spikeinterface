Sliding refractory period violations (:code:`sliding_rp_violations`)
====================================================================

Calculation
-----------

Compute maximum allowed refractory period violations for all possible refractory periods in recording.
Bins of 0.25ms are used in the [IBL]_ implementation.
For each bin, this maximum value is compared with that observed in the recording.

In the [IBL]_ implementation, a threshold is imposed and a binary value returned (based on whether the unit 'passes' the metric).
The SpikeInterface implementation, instead, returns the minimum contamination with at least 90% confidence (set with :code:`confidence`).
This contamination value is between 0 and 1.

A sorter does not return two spikes of one unit closer than some period, the censored period (for example because it removes duplicates).
The correlogram is empty there whatever the contamination, so counting that stretch as part of each refractory period makes the contamination read low.
:code:`exclude_ref_period_below_ms` does not correct this, since it only removes short refractory periods from the test.
With :code:`censored_period_ms`, violations are counted and expected only from the censored period on, as in :code:`rp_violation`.
The censored period that matters is the one the sorter actually imposes, which can be longer than its parameter.

Expectation and use
-------------------

Similar to the :ref:`ISI violations <ISI>` metric, this metric quantifies the number of refractory period violations seen in the recording of the unit.
This is an estimate of the false positive rate.
A high number of violations indicates contamination, so a low value is expected for high quality units.


Example code
------------

With SpikeInterface:

.. code-block:: python

    import spikeinterface.metrics.quality as sqm

    # Combine sorting and recording into a sorting_analyzer

    contamination = sqm.compute_sliding_rp_violations(sorting_analyzer=sorting_analyzer, bin_size_ms=0.25)

References
----------

.. autofunction:: spikeinterface.metrics.quality.misc_metrics.compute_sliding_rp_violations


Links to original implementations
---------------------------------

* From `IBL <https://github.com/int-brain-lab/ibllib/blob/2e1f91c622ba8dbd04fc53946c185c99451ce5d6/brainbox/metrics/single_units.py>`_

* From `Steinmetz Lab <https://github.com/SteinmetzLab/slidingRefractory/blob/1.0.0/python/slidingRP/metrics.py>`_

Literature
----------

Metric introduced by [IBL]_.
