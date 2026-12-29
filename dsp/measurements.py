# measurements.py

import numpy as np


def peak_amplitude(signal):
    return np.max(np.abs(signal))


def rms(signal):
    return np.sqrt(np.mean(signal**2))


def dc_offset(signal):
    return np.mean(signal)
