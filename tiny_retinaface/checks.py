import numpy as np


def is_inputs_grayscale(inputs: np.ndarray) -> bool:
    return inputs.ndim == 2


def is_inputs_color(inputs: np.ndarray) -> bool:
    return inputs.ndim == 3 and inputs.shape[-1] == 3


def is_inputs_grayscale_batch(inputs: np.ndarray) -> bool:
    return inputs.ndim == 3 and inputs.shape[-1] not in (1, 2, 3, 4)


def is_inputs_color_batch(inputs: np.ndarray) -> bool:
    return inputs.ndim == 4 and inputs.shape[-1] == 3


def check_inputs(inputs: np.ndarray) -> None:
    if not isinstance(inputs, np.ndarray):
        raise TypeError(f"Inputs must be an ndarray, not {type(inputs).__name__}")

    if (
        not is_inputs_grayscale(inputs)
        and not is_inputs_color(inputs)
        and not is_inputs_grayscale_batch(inputs)
        and not is_inputs_color_batch(inputs)
    ):
        raise ValueError(f"Unsupported inputs shape: {inputs.shape}")

    if inputs.size == 0:
        raise ValueError(f"Inputs are empty: {inputs.shape}")
