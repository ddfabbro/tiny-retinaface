"""Lightweight face detection and facial landmarks."""

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from .checks import check_inputs, is_inputs_color_batch, is_inputs_grayscale_batch
from .postprocess import postprocess
from .preprocess import preprocess
from .types import Face, Point
from .utils import draw_faces, read_image, read_image_url

__version__ = "0.1.0"

WEIGHTS_PATH = Path(__file__).with_name("weights.onnx")
ONNX_SESSION = None


def detect_faces(
    inputs: np.ndarray,
    *,
    score_threshold: float = 0.9,
    top_scores: int = 10000,
    nms_threshold: float = 0.4,
) -> list[Any]:
    """
    Detect faces in an image or batch of images.

    Pixel values must be between 0 and 255, in any data type. Images scaled to
    between 0 and 1 look black to the model, so no faces are found in them.

    Args:
        inputs: Image or batch of images, in one of these shapes:

            - Grayscale image: `(H, W)`
            - RGB image: `(H, W, 3)`
            - Batch of grayscale images: `(N, H, W)`
            - Batch of RGB images: `(N, H, W, 3)`
        score_threshold: Ignore detections scoring below this. Lower it to find more
            faces, at the cost of more false detections.
        top_scores: Maximum number of detections to consider, best scores first.
        nms_threshold: Overlap above which two boxes count as the same face.

    Returns:
        A list of `Face` objects for a single image, or one such list per image for a
            batch. Type checkers can't tell which, so annotate the result to have it
            checked: `faces: list[Face] = detect_faces(image)`.

    Raises:
        TypeError: If `inputs` is not an array.
        ValueError: If `inputs` is empty or has an unsupported shape, or if an
            option is negative.

    Examples:
        >>> from tiny_retinaface import read_image, detect_faces
        >>> image = read_image("images/test.jpg")
        >>> faces = detect_faces(image)
    """
    global ONNX_SESSION

    check_inputs(inputs)

    for name, value in (
        ("score_threshold", score_threshold),
        ("top_scores", top_scores),
        ("nms_threshold", nms_threshold),
    ):
        if value < 0:
            raise ValueError(f"{name} must not be negative: {value}")

    processed_inputs = preprocess(inputs)

    if ONNX_SESSION is None:
        ONNX_SESSION = ort.InferenceSession(str(WEIGHTS_PATH))

    outputs = ONNX_SESSION.run(None, {"input": processed_inputs})
    results = postprocess(
        outputs,
        *processed_inputs.shape,
        score_threshold=score_threshold,
        top_scores=top_scores,
        nms_threshold=nms_threshold,
    )

    if not is_inputs_grayscale_batch(inputs) and not is_inputs_color_batch(inputs):
        return results[0]

    return results


__all__ = [
    "Face",
    "Point",
    "detect_faces",
    "draw_faces",
    "read_image",
    "read_image_url",
]
