# measurements.py

import numpy as np
from numpy.typing import NDArray

Signal = NDArray[np.float64]


def _validate_signal(signal: Signal) -> Signal:
    """Convert a signal to a 1D float array and validate it."""
    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 1:
        raise ValueError("Signal must be one-dimensional.")

    if len(signal) == 0:
        raise ValueError("Signal must contain at least one sample.")

    return signal


def _validate_matching_signals(
    input_signal: Signal, output_signal: Signal
) -> tuple[Signal, Signal]:
    input_signal = _validate_signal(input_signal)
    output_signal = _validate_signal(output_signal)

    if len(input_signal) != len(output_signal):
        raise ValueError("Input and output signals must have equal lengths.")

    return input_signal, output_signal


# Amplitude measurements


def peak_amplitude(signal: Signal) -> float:
    signal = _validate_signal(signal)
    return float(np.max(np.abs(signal)))


def rms(signal: Signal) -> float:
    signal = _validate_signal(signal)
    return float(np.sqrt(np.mean(signal**2)))


def dc_offset(signal: Signal) -> float:
    signal = _validate_signal(signal)
    return float(np.mean(signal))


def peak_to_peak(signal: Signal) -> float:
    signal = _validate_signal(signal)
    return float(np.max(signal) - np.min(signal))


def mean_absolute_amplitude(signal: Signal) -> float:
    signal = _validate_signal(signal)
    return float(np.mean(np.abs(signal)))


def crest_factor(signal: Signal) -> float:
    signal = _validate_signal(signal)

    signal_rms = rms(signal)

    if signal_rms == 0.0:
        return 0.0

    return peak_amplitude(signal) / signal_rms


def power(signal: Signal) -> float:
    signal = _validate_signal(signal)
    return float(np.mean(signal**2))


# Gain and attenuation


def gain_db(input_signal: Signal, output_signal: Signal) -> float:
    """Calculate output-to-input RMS gain in decibels."""
    input_signal, output_signal = _validate_matching_signals(
        input_signal, output_signal
    )

    input_rms = rms(input_signal)
    output_rms = rms(output_signal)

    if input_rms == 0.0:
        raise ValueError("Cannot calculate gain from a silent input.")

    if output_rms == 0.0:
        return float("-inf")

    return float(20.0 * np.log10(output_rms / input_rms))


def attenuation_db(input_signal: Signal, output_signal: Signal) -> float:
    """Calculate positive attenuation in decibels."""
    return -gain_db(input_signal, output_signal)


# Frequency-domain measurements


def frequency_response(
    input_signal: Signal, output_signal: Signal, sample_rate: float
) -> tuple[Signal, Signal]:
    """
    Estimate system magnitude response from input/output signals.

    Returns:
        frequencies: Frequency bins in Hz.
        response_db: Output-to-input magnitude ratio in dB.
    """
    input_signal, output_signal = _validate_matching_signals(
        input_signal, output_signal
    )

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    input_spectrum = np.fft.rfft(input_signal)
    output_spectrum = np.fft.rfft(output_signal)

    frequencies = np.fft.rfftfreq(len(input_signal), d=1.0 / sample_rate)

    input_magnitude = np.abs(input_spectrum)
    threshold = np.max(input_magnitude) * 1e-10

    valid_bins = input_magnitude > threshold

    response = np.zeros_like(input_magnitude)
    response[valid_bins] = (
        np.abs(output_spectrum[valid_bins]) / input_magnitude[valid_bins]
    )

    response_db = np.full_like(response, np.nan)
    nonzero_response = valid_bins & (response > 0.0)

    response_db[nonzero_response] = 20.0 * np.log10(response[nonzero_response])

    response_db[valid_bins & (response == 0.0)] = -np.inf

    return frequencies, response_db


def group_delay(
    input_signal: Signal, output_signal: Signal, sample_rate: float
) -> tuple[Signal, Signal]:
    """
    Estimate group delay from the phase response.

    Returns:
        frequencies: Frequency bins in Hz.
        delay_seconds: Group delay at each frequency, in seconds.
    """
    input_signal, output_signal = _validate_matching_signals(
        input_signal, output_signal
    )

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    input_spectrum = np.fft.rfft(input_signal)
    output_spectrum = np.fft.rfft(output_signal)

    frequencies = np.fft.rfftfreq(len(input_signal), d=1.0 / sample_rate)

    input_magnitude = np.abs(input_spectrum)
    threshold = np.max(input_magnitude) * 1e-10
    valid_bins = input_magnitude > threshold

    transfer_function = np.zeros_like(input_spectrum)
    transfer_function[valid_bins] = (
        output_spectrum[valid_bins] / input_spectrum[valid_bins]
    )

    phase = np.unwrap(np.angle(transfer_function[valid_bins]))
    angular_frequency = 2.0 * np.pi * frequencies

    delay_seconds = np.full(len(frequencies), np.nan)

    if np.count_nonzero(valid_bins) < 2:
        return frequencies, delay_seconds

    delay_seconds[valid_bins] = -np.gradient(phase, angular_frequency[valid_bins])

    return frequencies, delay_seconds


def latency(input_signal: Signal, output_signal: Signal, sample_rate: float) -> float:
    """
    Estimate overall time delay using cross-correlation.

    Positive result means the output is delayed relative to the input.
    Returns seconds.
    """
    input_signal, output_signal = _validate_matching_signals(
        input_signal, output_signal
    )

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    input_signal = input_signal - np.mean(input_signal)
    output_signal = output_signal - np.mean(output_signal)

    correlation = np.correlate(output_signal, input_signal, mode="full")

    lag_samples = np.argmax(correlation) - (len(input_signal) - 1)

    return float(lag_samples / sample_rate)


# Distortion and spectral measurements


def total_harmonic_distortion(
    signal: Signal, sample_rate: float, fundamental_frequency: float, harmonics: int = 5
) -> float:
    """
    Estimate THD as a ratio, not a percentage.

    For example, 0.01 means 1% THD.
    Assumes a predominantly sinusoidal test signal.
    """
    signal = _validate_signal(signal)

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    if not 0 < fundamental_frequency < sample_rate / 2:
        raise ValueError("Fundamental must be below the Nyquist frequency.")

    if harmonics < 1:
        raise ValueError("At least one harmonic must be requested.")

    window = np.hanning(len(signal))
    spectrum = np.abs(np.fft.rfft(signal * window))

    frequencies = np.fft.rfftfreq(len(signal), d=1.0 / sample_rate)

    fundamental_bin = np.argmin(np.abs(frequencies - fundamental_frequency))

    fundamental_amplitude = spectrum[fundamental_bin]

    if fundamental_amplitude == 0.0:
        return 0.0

    harmonic_energy = 0.0

    for harmonic in range(2, harmonics + 1):
        harmonic_frequency = fundamental_frequency * harmonic

        if harmonic_frequency >= sample_rate / 2:
            break

        harmonic_bin = np.argmin(np.abs(frequencies - harmonic_frequency))

        harmonic_energy += spectrum[harmonic_bin] ** 2

    return float(np.sqrt(harmonic_energy) / fundamental_amplitude)


def thd_db(
    signal: Signal, sample_rate: float, fundamental_frequency: float, harmonics: int = 5
) -> float:
    """Return total harmonic distortion in decibels."""
    thd = total_harmonic_distortion(
        signal, sample_rate, fundamental_frequency, harmonics
    )

    if thd == 0.0:
        return float("-inf")

    return float(20.0 * np.log10(thd))


def spectral_centroid(signal: Signal, sample_rate: float) -> float:
    """Calculate the magnitude-weighted average frequency in Hz."""
    signal = _validate_signal(signal)

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    spectrum = np.abs(np.fft.rfft(signal))
    frequencies = np.fft.rfftfreq(len(signal), d=1.0 / sample_rate)

    magnitude_sum = np.sum(spectrum)

    if magnitude_sum == 0.0:
        return 0.0

    return float(np.sum(frequencies * spectrum) / magnitude_sum)


def zero_crossing_rate(signal: Signal) -> float:
    """
    Calculate the fraction of adjacent sample pairs that cross zero.

    Result is crossings per sample interval, between 0 and 1.
    """
    signal = _validate_signal(signal)

    if len(signal) < 2:
        return 0.0

    crossings = np.count_nonzero(np.diff(np.signbit(signal)))

    return float(crossings / (len(signal) - 1))
