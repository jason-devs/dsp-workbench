# plotting.py

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter
from numpy.typing import NDArray

Signal = NDArray[np.float64]


def plot_signal(
    time: Signal, signal: Signal, title: str = "Signal", xlabel: str = "Time (s)"
) -> None:
    """Plot a signal against time."""
    plt.figure(figsize=(10, 4))
    plt.plot(time, signal)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_comparison(
    time: Signal,
    input_signal: Signal,
    output_signal: Signal,
    title: str = "Input vs Output",
) -> None:
    """Plot input and output signals together."""
    plt.figure(figsize=(10, 4))
    plt.plot(time, input_signal, label="Input", alpha=0.7)
    plt.plot(time, output_signal, label="Output")
    plt.title(title)
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_spectrum(
    signal: Signal, sample_rate: float, title: str = "Magnitude Spectrum"
) -> None:
    """Plot the single-sided magnitude spectrum of a signal."""
    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    spectrum = np.abs(np.fft.rfft(signal))
    frequencies = np.fft.rfftfreq(len(signal), d=1.0 / sample_rate)

    plt.figure(figsize=(10, 4))
    plt.plot(frequencies, spectrum)
    plt.title(title)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_frequency_response(
    frequencies: Signal, response_db: Signal, title: str = "Frequency Response"
) -> None:
    """Plot system magnitude response in decibels."""
    valid = frequencies > 0

    plt.figure(figsize=(10, 4))
    plt.semilogx(frequencies[valid], response_db[valid])

    plt.gca().xaxis.set_major_formatter(ScalarFormatter())

    plt.title(title)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Gain (dB)")
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.show()


def plot_group_delay(
    frequencies: Signal, delay_seconds: Signal, title: str = "Group Delay"
) -> None:
    """Plot group delay against frequency."""
    valid = frequencies > 0

    plt.figure(figsize=(10, 4))
    plt.semilogx(frequencies[valid], delay_seconds[valid] * 1000.0)

    plt.gca().xaxis.set_major_formatter(ScalarFormatter())

    plt.title(title)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Delay (ms)")
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.show()


def plot_measurements(
    measurements: dict[str, float], title: str = "Signal Measurements"
) -> None:
    """Display scalar measurements as a bar chart."""
    names = list(measurements.keys())
    values = list(measurements.values())

    plt.figure(figsize=(10, 4))
    plt.bar(names, values)
    plt.title(title)
    plt.ylabel("Value")
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y")
    plt.tight_layout()
    plt.show()
