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

    return input_coefficient, previous_output_coefficient


def calculate_biquad_coefficients(
    cutoff_freq: float, sample_rate: float
) -> tuple[float, float, float, float, float]:
    cycles_per_sample = cutoff_freq / sample_rate

    # samples_per_cycle = sample_rate / cutoff_freq

    omega_c = (2 * np.pi) * cycles_per_sample

    k = np.tan(omega_c / 2)

    n = 1 / (1 + (np.sqrt(2) * k) + k**2)

    b02 = (k**2) * n

    b1 = 2 * b02

    a1 = (2 * (k**2 - 1)) * n

    a2 = (1 - (np.sqrt(2) * k) + k**2) * n

    return b02, b1, b02, a1, a2


def calculate_resonant_biquad_coefficients(
    r: float, cutoff_freq: float, sample_rate: float
) -> tuple[float, float, float, float, float]:
    cycles_per_sample = cutoff_freq / sample_rate
    omega = (np.pi * 2) * cycles_per_sample
    a1 = -((2 * r) * np.cos(omega))
    a2 = r**2

    feedforward_sum = 1 + a1 + a2

    b02 = feedforward_sum / 4
    b1 = feedforward_sum / 2

    return b02, b1, b02, a1, a2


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


def resonant_lowpass(
    sample_rate: float,
    cutoff_freq: float,
    samples: np.ndarray,
) -> np.ndarray:

    a_0 = 0.0
    a_1 = 0.0
    a_2 = 0.0

    b_1 = 0.0
    b_2 = 0.0

    output = np.zeros(len(samples))

    previous_input_1 = 0.0
    previous_input_2 = 0.0

    previous_output_1 = 0.0
    previous_output_2 = 0.0

    for i in range(len(samples)):
        output[i] = (
            a_0 * samples[i]
            + a_1 * previous_input_1
            + a_2 * previous_input_2
            + b_1 * previous_output_1
            + b_2 * previous_output_2
        )

        previous_input_2 = previous_input_1
        previous_input_1 = samples[i]

        previous_output_2 = previous_output_1
        previous_output_1 = output[i]

    return output


def calculate_resonance_coefficients(
    r: float, cutoff_freq: float, sample_rate: float
) -> tuple[float, float]:
    samples_per_cycle = sample_rate / cutoff_freq

    radians = 2 * np.pi / samples_per_cycle

    first_coefficient = r * (2 * np.cos(radians))

    second_coefficient = -(r**2)

    return first_coefficient, second_coefficient


def feedback_experiment(
    r: float, cutoff_freq: float, sample_rate: float, samples: np.ndarray
) -> np.ndarray:
    first_coefficient, second_coefficient = calculate_resonance_coefficients(
        r, cutoff_freq, sample_rate
    )

    output = np.zeros(len(samples))

    previous_output_1 = 0.0
    previous_output_2 = 0.0

    for i in range(len(samples)):
        output[i] = (
            samples[i]
            + first_coefficient * previous_output_1
            + second_coefficient * previous_output_2
        )

        previous_output_2 = previous_output_1
        previous_output_1 = output[i]

    return output


def second_order_biquad(
    cutoff_freq: float, sample_rate: float, samples: np.ndarray
) -> np.ndarray:
    output = np.zeros(len(samples))

    b0, b1, b2, a1, a2 = calculate_biquad_coefficients(cutoff_freq, sample_rate)

    # current input
    # previous input [n - 1]
    pi1 = 0.0
    # previous input [n - 2]
    pi2 = 0.0
    # previous output [n - 1]
    po1 = 0.0
    # previous output [n - 2]
    po2 = 0.0

    for i in range(len(samples)):
        ci = samples[i]

        output[i] = (b0 * ci) + (b1 * pi1) + (b2 * pi2) - (a1 * po1) - (a2 * po2)

        pi1 = samples[i]
        po1 = output[i]

        if i > 0:
            pi2 = samples[i - 1]
            po2 = output[i - 1]

    return output


def resonant_second_order_biquad(
    r: float, cutoff_freq: float, sample_rate: float, samples: np.ndarray
) -> np.ndarray:
    output = np.zeros(len(samples))

    b0, b1, b2, a1, a2 = calculate_resonant_biquad_coefficients(
        r, cutoff_freq, sample_rate
    )

    # current input
    # previous input [n - 1]
    pi1 = 0.0
    # previous input [n - 2]
    pi2 = 0.0
    # previous output [n - 1]
    po1 = 0.0
    # previous output [n - 2]
    po2 = 0.0

    for i in range(len(samples)):
        ci = samples[i]

        output[i] = (b0 * ci) + (b1 * pi1) + (b2 * pi2) - (a1 * po1) - (a2 * po2)

        pi1 = samples[i]
        po1 = output[i]

        if i > 0:
            pi2 = samples[i - 1]
            po2 = output[i - 1]

    return output
