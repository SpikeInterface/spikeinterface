"""
Compute and visualize raw data quality metrics
==============================================

Checking that the recorded data is high quality and not contaminated by
noise is important for ensuring reliable spike sorting results.

The :func:`~spikeinterface.qualitycontrol.raw_data_quality_metrics` function allows you to compute
quality metrics over raw, preprocessed and LFP recordings
and plots the noise across time, and spectral density.

These metrics are based on those used in the  International Brain Laboratory (XX)
v2 white paper. In this guide, we will go through how to compute these
quality metrics on your recordings, and how to interpret the outputs.

Prepare the recordings
----------------------

The recording whose quality we are most interested in is the preprocessed recording,
as that will be the input to the sorting. We want to ensure that preprocessing
as has successfully removed noise in the raw recording, and so comparing
raw and preprocessed in useful.

First, we will import the required modules and generate a noisy
recording to work with, and preprocess it.
"""

import matplotlib.pyplot as plt
import numpy as np
import spikeinterface.full as si

num_channels = 384

raw_ap, _ = si.generate_ground_truth_recording(
    num_channels=num_channels,
    durations=[30.0],
    # Simulate 40 µV of shared noise and 6 µV of independent noise per channel.
    noise_kwargs=dict(cov_matrix=40**2 + 6**2 * np.eye(num_channels), strategy="on_the_fly"),
    seed=0,
)

filtered_ap = si.highpass_filter(raw_ap, freq_min=300)
preprocessed_ap = si.common_reference(filtered_ap, operator="median")

######
# and we can plot the raw and preprocessed traces:

fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")

for ax, recording, title in zip(axes, [raw_ap, preprocessed_ap], ["Raw AP", "Preprocessed AP"]):
    si.plot_traces(
        recording,
        ax=ax,
        mode="map",
        time_range=(0, 0.1),
        clim=(-80, 80),
        return_in_uV=True,
        order_channel_by_depth=True,
    )
    ax.set_title(title)

plt.show()

##############################################################################
# Compute and plot the metrics
# ----------------------------
#
# To compute the metrics on your recordings, use the
# :func:`~spikeinterface.qualitycontrol.raw_data_quality_metrics` function.
#
# At a minimum, we need to pass the raw recording and preprocessed recording.
# The function also takes an LFP recording in case you are doing LFP analysis.
#
# The function will compute a number of quality metrics which we will explore below:
#
# RMS median
#
# RMS 10-90
#
# PSD
#
# Rolling RMS
#
# We can see below how these are structure
#


results, recordings_dict = si.raw_data_quality_metrics(
    raw_ap, preprocessed_ap,
)
segment_index = 0

si.plot_raw_data_quality_metrics(results, raw_ap, preprocessed_ap)
plt.show()

print(results.keys())
print(results["chunked_results"]["raw_ap"].keys())
print(results["rolling_rms"]["raw_ap"].keys())

##############
#
#

##############################################################################
# Understanding and using the metrics
# ----------------------------
#
#
#
#
#
#


##############################################################################
# Saving to
# ----------------------------
