import numpy as np

MEAN = np.array([104, 117, 127], dtype=np.int16)


def preprocess(image: np.ndarray) -> np.ndarray:
    # Grayscale -> color
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)

    # RGB -> BGR
    image = image[..., [2, 1, 0]]

    # Subtract mean
    image = image.astype(np.int16)
    np.subtract(image, MEAN, out=image)

    # Cast to fp32
    image = image.astype(np.float32)

    # HWC -> NCHW
    return np.transpose(image, (2, 0, 1))[np.newaxis]
