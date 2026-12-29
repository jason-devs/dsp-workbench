# signals.py

import numpy as np


def sine_wave(frequency, sample_rate, duration, amplitude=1.0, phase=0.0):
    num_samples = int(sample_rate * duration)

    time = np.arange(num_samples) / sample_rate

    signal = amplitude * np.sin(2 * np.pi * frequency * time + phase)

    return time, signal


def square_wave(frequency, sample_rate, duration, amplitude=1.0):
    num_samples = int(sample_rate * duration)
    time = np.arange(num_samples) / sample_rate

    signal = amplitude * np.sign(np.sin(2 * np.pi * frequency * time))

    return time, signal


def impulse(sample_rate, duration, amplitude=1.0):
    num_samples = int(sample_rate * duration)
    time = np.arange(num_samples) / sample_rate

    signal = np.zeros(num_samples)
    signal[0] = amplitude

    return time, signal


def step(sample_rate, duration, amplitude=1.0):
    num_samples = int(sample_rate * duration)
    time = np.arange(num_samples) / sample_rate

    signal = np.full(num_samples, amplitude)

    return time, signal


def white_noise(sample_rate, duration, amplitude=1.0):
    num_samples = int(sample_rate * duration)
    time = np.arange(num_samples) / sample_rate

    signal = np.random.uniform(-amplitude, amplitude, num_samples)

    return time, signal
