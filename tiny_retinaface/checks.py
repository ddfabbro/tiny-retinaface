import numpy as np


def check_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Image must be an ndarray, not {type(image).__name__}")

    if image.ndim != 2 and (image.ndim != 3 or image.shape[-1] != 3):
        raise ValueError(f"Unsupported image shape: {image.shape}")

    if image.size == 0:
        raise ValueError(f"Image is empty: {image.shape}")
