# analysis.py

import numpy as np
from numpy.typing import NDArray

from dsp.measurements import (
    attenuation_db,
    crest_factor,
    dc_offset,
    frequency_response,
    gain_db,
    group_delay,
    latency,
    mean_absolute_amplitude,
    peak_amplitude,
    peak_to_peak,
    power,
    rms,
    spectral_centroid,
    thd_db,
    total_harmonic_distortion,
    zero_crossing_rate,
)
from dsp.plotting import (
    plot_comparison,
    plot_frequency_response,
    plot_group_delay,
    plot_spectrum,
)

Signal = NDArray[np.float64]


def analyse(
    input_signal: Signal,
    output_signal: Signal,
    sample_rate: float,
    time: Signal | None = None,
    fundamental_frequency: float | None = None,
) -> None:
    """
    Print signal measurements and plot DSP input/output analysis.

    fundamental_frequency is optional. Supply it when testing
    a sinusoidal signal to enable THD measurements.
    """

    input_signal = np.asarray(input_signal, dtype=np.float64)
    output_signal = np.asarray(output_signal, dtype=np.float64)

    if input_signal.ndim != 1 or output_signal.ndim != 1:
        raise ValueError("Signals must be one-dimensional.")

    if len(input_signal) != len(output_signal):
        raise ValueError("Input and output must have equal lengths.")

    if len(input_signal) == 0:
        raise ValueError("Signals must not be empty.")

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    if time is None:
        time = np.arange(len(input_signal)) / sample_rate

    # --------------------------------------------------
    # Measurements
    # --------------------------------------------------

    input_measurements = {
        "Peak amplitude": peak_amplitude(input_signal),
        "RMS": rms(input_signal),
        "DC offset": dc_offset(input_signal),
        "Peak-to-peak": peak_to_peak(input_signal),
        "Mean absolute amplitude": mean_absolute_amplitude(input_signal),
        "Crest factor": crest_factor(input_signal),
        "Power": power(input_signal),
        "Spectral centroid": spectral_centroid(input_signal, sample_rate),
        "Zero-crossing rate": zero_crossing_rate(input_signal),
    }

    output_measurements = {
        "Peak amplitude": peak_amplitude(output_signal),
        "RMS": rms(output_signal),
        "DC offset": dc_offset(output_signal),
        "Peak-to-peak": peak_to_peak(output_signal),
        "Mean absolute amplitude": mean_absolute_amplitude(output_signal),
        "Crest factor": crest_factor(output_signal),
        "Power": power(output_signal),
        "Spectral centroid": spectral_centroid(output_signal, sample_rate),
        "Zero-crossing rate": zero_crossing_rate(output_signal),
    }

    print("\nINPUT MEASUREMENTS")
    print("-" * 40)

    for name, value in input_measurements.items():
        print(f"{name:<28} {value:>10.6f}")

    print("\nOUTPUT MEASUREMENTS")
    print("-" * 40)

    for name, value in output_measurements.items():
        print(f"{name:<28} {value:>10.6f}")

    print("\nPROCESSING MEASUREMENTS")
    print("-" * 40)

    print(f"{'Gain':<28} {gain_db(input_signal, output_signal):>10.3f} dB")
    print(
        f"{'Attenuation':<28} {attenuation_db(input_signal, output_signal):>10.3f} dB"
    )
    print(
        f"{'Latency':<28} {latency(input_signal, output_signal, sample_rate) * 1000:>10.3f} ms"
    )

    if fundamental_frequency is not None:
        thd = total_harmonic_distortion(
            output_signal, sample_rate, fundamental_frequency
        )

        print(f"{'THD':<28} {thd * 100:>10.4f} %")
        print(
            f"{'THD':<28} {thd_db(output_signal, sample_rate, fundamental_frequency):>10.3f} dB"
        )

    # --------------------------------------------------
    # Plots
    # --------------------------------------------------

    plot_comparison(time, input_signal, output_signal, "Input vs Output")

    plot_spectrum(input_signal, sample_rate, "Input Spectrum")

    plot_spectrum(output_signal, sample_rate, "Output Spectrum")

    frequencies, response_db = frequency_response(
        input_signal, output_signal, sample_rate
    )

    plot_frequency_response(frequencies, response_db)

    frequencies, delay_seconds = group_delay(input_signal, output_signal, sample_rate)

    plot_group_delay(frequencies, delay_seconds)
