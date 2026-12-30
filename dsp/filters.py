# filters.py

import numpy as np


def convert_db_to_normalised_amplitude(db: float = -3.0):
    return np.float_power(10, (db / 20))


def calculate_coefficients(
    sample_rate: float,
    cutoff_freq: float,
    stages: int = 1,
    desired_reduction_db: float = -3.0,
) -> tuple[float, float]:
    desired_reduction_a = convert_db_to_normalised_amplitude(desired_reduction_db)
    distributed_reduction = desired_reduction_a ** (1 / stages)
    radians_per_sample = ((np.pi * 2) * cutoff_freq) / sample_rate

    cosine_value = np.cos(radians_per_sample)

    intermediary_value = (
        2
        * distributed_reduction**2
        * (1 - cosine_value)
        / (1 - distributed_reduction**2)
    )

    input_coefficient = (
        2
        * intermediary_value
        / (np.sqrt(intermediary_value**2 + 4 * intermediary_value) + intermediary_value)
    )

    previous_output_coefficient = 1 - input_coefficient

    previous_output_coefficient = 1 - input_coefficient

    return input_coefficient, previous_output_coefficient


def first_order_lowpass(
    sample_rate: float, cutoff_freq: float, samples: np.ndarray
) -> np.ndarray:
    input_coefficient, previous_output_coefficient = calculate_coefficients(
        sample_rate, cutoff_freq
    )

    output: np.ndarray = np.zeros(len(samples))

    previous_output: float = 0.0

    for i in range(len(samples)):
        output[i] = (samples[i] * input_coefficient) + (
            previous_output * previous_output_coefficient
        )

        previous_output = output[i]

    return output


def second_order_lowpass(
    sample_rate: float, cutoff_freq: float, samples: np.ndarray
) -> np.ndarray:
    input_coefficient, previous_output_coefficient = calculate_coefficients(
        sample_rate, cutoff_freq, 2
    )

    stage_1_output: np.ndarray = np.zeros(len(samples))
    stage_2_output: np.ndarray = np.zeros(len(samples))

    previous_output_1: float = 0.0
    previous_output_2: float = 0.0

    for i in range(len(samples)):
        stage_1_output[i] = (samples[i] * input_coefficient) + (
            previous_output_1 * previous_output_coefficient
        )

        previous_output_1 = stage_1_output[i]

    for i in range(len(stage_1_output)):
        stage_2_output[i] = (stage_1_output[i] * input_coefficient) + (
            previous_output_2 * previous_output_coefficient
        )

        previous_output_2 = stage_2_output[i]

    return stage_2_output


def third_order_lowpass(
    sample_rate: float, cutoff_freq: float, samples: np.ndarray
) -> np.ndarray:
    input_coefficient, previous_output_coefficient = calculate_coefficients(
        sample_rate, cutoff_freq, 3
    )

    stage_1_output: np.ndarray = np.zeros(len(samples))
    stage_2_output: np.ndarray = np.zeros(len(samples))
    stage_3_output: np.ndarray = np.zeros(len(samples))

    previous_output_1: float = 0.0
    previous_output_2: float = 0.0
    previous_output_3: float = 0.0

    for i in range(len(samples)):
        stage_1_output[i] = (samples[i] * input_coefficient) + (
            previous_output_1 * previous_output_coefficient
        )

        previous_output_1 = stage_1_output[i]

    for i in range(len(stage_1_output)):
        stage_2_output[i] = (stage_1_output[i] * input_coefficient) + (
            previous_output_2 * previous_output_coefficient
        )

        previous_output_2 = stage_2_output[i]

    for i in range(len(stage_2_output)):
        stage_3_output[i] = (stage_2_output[i] * input_coefficient) + (
            previous_output_3 * previous_output_coefficient
        )

        previous_output_3 = stage_3_output[i]

    return stage_3_output


def fourth_order_lowpass(
    sample_rate: float, cutoff_freq: float, samples: np.ndarray
) -> np.ndarray:
    input_coefficient, previous_output_coefficient = calculate_coefficients(
        sample_rate, cutoff_freq, 4
    )

    stage_1_output: np.ndarray = np.zeros(len(samples))
    stage_2_output: np.ndarray = np.zeros(len(samples))
    stage_3_output: np.ndarray = np.zeros(len(samples))
    stage_4_output: np.ndarray = np.zeros(len(samples))

    previous_output_1: float = 0.0
    previous_output_2: float = 0.0
    previous_output_3: float = 0.0
    previous_output_4: float = 0.0

    for i in range(len(samples)):
        stage_1_output[i] = (samples[i] * input_coefficient) + (
            previous_output_1 * previous_output_coefficient
        )

        previous_output_1 = stage_1_output[i]

    for i in range(len(stage_1_output)):
        stage_2_output[i] = (stage_1_output[i] * input_coefficient) + (
            previous_output_2 * previous_output_coefficient
        )

        previous_output_2 = stage_2_output[i]

    for i in range(len(stage_2_output)):
        stage_3_output[i] = (stage_2_output[i] * input_coefficient) + (
            previous_output_3 * previous_output_coefficient
        )

        previous_output_3 = stage_3_output[i]

    for i in range(len(stage_3_output)):
        stage_4_output[i] = (stage_3_output[i] * input_coefficient) + (
            previous_output_4 * previous_output_coefficient
        )

        previous_output_4 = stage_4_output[i]

    return stage_4_output
