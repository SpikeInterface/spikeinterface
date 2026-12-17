Mahalanobis metrics (:code:`isolation_distance`, :code:`l_ratio`)
=================================================================

Mahalanobis metrics are quality metrics based on the Mahalanobis distance between spikes and cluster centres in the PCA space.

They include:
- Isolation distance (:code:`isolation_distance`)
- L-ratio (:code:`l_ratio`)

Calculation
-----------

Isolation distance
~~~~~~~~~~~~~~~~~~

- :math:`C` : cluster of interest.
- :math:`N_s` : number of spikes within cluster :math:`C`.
- :math:`N_n` : number of spikes outside of cluster :math:`C`.
- :math:`\mu_C`, :math:`\Sigma_C` : mean vector and covariance matrix for spikes within :math:`C` (where each spike within :math:`C` is represented by a vector of principal components (PCs)).
- :math:`D_{i,C}^2` : for every spike :math:`i` (represented by vector :math:`x_i`) outside of cluster :math:`C`, the Mahalanobis distance (as below) between :math:`\mu_c` and :math:`x_i` is calculated. These distances are ordered from smallest to largest. The :math:`N_s`'th entry in this list is the isolation distance.

.. math::
    D_{i,C}^2 = (x_i - \mu_C)^T \Sigma_C^{-1} (x_i - \mu_C)

Geometrically, the isolation distance for cluster :math:`C` is the squared radius of the smallest ellipsoid, centred on :math:`\mu_C` and shaped by :math:`\Sigma_C`, which contains :math:`N_s` spikes from outside of cluster :math:`C`.
Isolation distance is undefined (NaN) when :math:`N_s > N_n` ([Schmitzer-Torbert]_ et al.).

L-ratio
~~~~~~~

This example assumes use of a tetrode.

L-ratio uses 4 principal components (PCs) for each tetrode channel (the first being energy, the square root of the sum of squares of each sample in the waveform, followed by the first 3 PCs of the energy normalised waveform).
This yields spikes which are each represented as a point in 16 dimensional space.

Define, for each cluster :math:`C`, :math:`D_{i,C}^2`, the squared Mahalanobis distance from the centre of cluster :math:`C` for every spike :math:`i` in the dataset (similarly to the calculation for isolation distance above).
Assume that spikes in the cluster distribute normally in each dimension, so that :math:`D^2` for spikes in a cluster will distribute as :math:`\chi^2` with 16 degrees of freedom.
This yields :math:`\textrm{CDF}_{\chi^2_{\mathrm{df}}}`, the cumulative distribution function of the :math:`\chi^2` distribution.
Define for each cluster :math:`C`, the value :math:`L(C)`, representing the amount of contamination of the cluster :math:`C``:

.. math::
    L(C) = \sum_{i \notin \mathrm{C}} 1 - \mathrm{CDF}_{\chi^2_{\mathrm{df}}}(D^2_{i, C})


:math:`L` is then the sum of probabilities that each spike which is not a member of cluster :math:`C` should be.
Therefore the inverse of this cumulative distribution yields the probability of cluster membership for each spike :math:`i`.
:math:`L` is then normalised by the number of spikes :math:`N_s` in :math:`C` to allow larger clusters to tolerate more contamination.
This yields L-ratio, which can be expressed as:

.. math::
    L_{\mathrm{ratio}}(C) = \frac{L(C)}{N_s}

Approximation
~~~~~~~~~~~~~

Both metrics are defined on all spikes, and their exact values can therefore be very expensive to compute.
Instead, we estimate the values by computing the metrics on a random sample of spikes (500 per unit
by default, set by :code:`max_spikes_per_unit` in the :code:`random_spikes` extension). Larger samples will yield
more accurate approximations, but will require more disk space and peak memory usage:

+-----------------+------------------------------+------------------------------+------------------------------+
| Spikes sampled  | Error, tetrodes              | Error, Neuropixels           | Memory, Neuropixels 1.0,     |
| per unit        |                              |                              | 300 units                    |
|                 +--------------------+---------+--------------------+---------+--------------+---------------+
|                 | Isolation distance | L-ratio | Isolation distance | L-ratio | Disk         | Peak memory   |
+=================+====================+=========+====================+=========+==============+===============+
| 500 (default)   | 2.9 %              | 5.6 %   | 3.3 %              | 16.5 %  | 0.87 GB      | 72 MB         |
+-----------------+--------------------+---------+--------------------+---------+--------------+---------------+
| 1,000           | 2.2 %              | 4.4 %   | 2.1 %              | 10.6 %  | 1.7 GB       | 72 MB         |
+-----------------+--------------------+---------+--------------------+---------+--------------+---------------+
| 2,000           | 1.4 %              | 2.7 %   | 1.4 %              | 7.3 %   | 3.5 GB       | 72 MB         |
+-----------------+--------------------+---------+--------------------+---------+--------------+---------------+
| 5,000           | 1.2 %              | 1.7 %   | 0.7 %              | 3.9 %   | 8.7 GB       | 170 MB        |
+-----------------+--------------------+---------+--------------------+---------+--------------+---------------+
| 10,000          | 0.7 %              | 1.2 %   | 0.5 %              | 2.3 %   | 17 GB        | 330 MB        |
+-----------------+--------------------+---------+--------------------+---------+--------------+---------------+
| 20,000          | 0.5 %              | 1.0 %   | 0.2 %              | 0.9 %   | 35 GB        | 670 MB        |
+-----------------+--------------------+---------+--------------------+---------+--------------+---------------+

Errors are the median over units of one run's error against the value on all spikes, for 102 units of a 48 h
tetrode recording (20 features) and 268 units of a 6 h Neuropixels recording (45 features). Memory is for a
Neuropixels 1.0 probe with 300 units and a 40 min recording, at the default settings. Disk is the size of the
waveforms and PC projections (caution: opening the analyzer loads these into memory unless :code:`lazy=True`). 
Peak memory is in addition to what the analyzer already holds.

To estimate the values on all spikes, each sampled spike of another unit counts for that unit's total spikes over
its sampled spikes, and :math:`N_s` is the unit's total. Every :math:`D^2` is also multiplied by
:math:`\frac{m - p - 2}{m - 1} \cdot \frac{N_s - 1}{N_s - p - 2}`, where :math:`m` is the unit's sampled spikes and
:math:`p` the number of features: the inverse of a covariance estimated from :math:`m` spikes is on average
:math:`(m - 1) / (m - p - 2)` times too large, and the value on all spikes carries the same factor at :math:`N_s`.
Nothing changes for a unit sampled in full. Both metrics are NaN when only some of a unit's spikes are sampled and
they number :math:`p + 2` or fewer.



Expectation and use
-------------------

Isolation distance can be interpreted as a measure of distance from the cluster to the nearest other cluster.
A well isolated unit should have a large isolation distance.

L-ratio quantifies unit separation, so a high value indicates a highly contaminated unit (type I error)
([Schmitzer-Torbert]_ et al.). [Jackson]_ et al. suggests that this measure is also correlated with type II errors
(although more strongly with type I errors).

A well separated unit should have a low L-ratio ([Schmitzer-Torbert]_ et al.).


Example code
------------

.. code-block:: python

    from spikeinterface.metrics.quality.pca_metrics import mahalanobis_metrics

    # Here all_pcs holds only a sample of each unit's spikes, as an analyzer's PCs do by default, so we provide every
    # unit's total spike count. Without it, the function would treat the sample as if it held every spike, which skews
    # both metrics (see "Approximation" above).
    n_spikes_all_units = sorting_analyzer.sorting.count_num_spikes_per_unit()
    isolation_distance, l_ratio = mahalanobis_metrics(
        all_pcs=all_pcs, all_labels=all_labels, this_unit_id=0, n_spikes_all_units=n_spikes_all_units
    )


References
----------

.. autofunction:: spikeinterface.metrics.quality.pca_metrics.mahalanobis_metrics
    :noindex:

Literature
----------

Isolation distance introduced by [Harris]_.
L-ratio introduced by [Schmitzer-Torbert]_ et al..
Early discussion and comparison with isolation distance by [Jackson]_ et al..
