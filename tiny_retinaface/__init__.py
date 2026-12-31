"""Lightweight face detection and facial landmarks."""

from functools import cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .checks import check_image
from .postprocess import postprocess
from .preprocess import preprocess
from .types import Face, Point
from .utils import draw_faces, read_image, read_image_url

__version__ = "0.1.0"

WEIGHTS_PATH = Path(__file__).with_name("weights.onnx")


@cache
def load_session() -> ort.InferenceSession:
    return ort.InferenceSession(str(WEIGHTS_PATH))


def detect_faces(
    image: np.ndarray,
    *,
    score_threshold: float = 0.9,
    top_scores: int = 10000,
    nms_threshold: float = 0.4,
) -> list[Face]:
    """
    Detect faces in an image.

    Pixel values must be between 0 and 255, in any data type. Images scaled to
    between 0 and 1 look black to the model, so no faces are found in them.

    Args:
        image: RGB image, `(H, W, 3)`, or grayscale image, `(H, W)`.
        score_threshold: Ignore detections scoring below this. Lower it to find more
            faces, at the cost of more false detections.
        top_scores: Maximum number of detections to consider, best scores first.
            0 means no limit.
        nms_threshold: Overlap above which two boxes count as the same face.

    Returns:
        The detected faces.

    Raises:
        TypeError: If `image` is not an array.
        ValueError: If `image` is empty or has an unsupported shape, or if an
            option is negative.

    Examples:
        >>> from tiny_retinaface import read_image, detect_faces
        >>> image = read_image("images/test.jpg")
        >>> faces = detect_faces(image)
    """
    check_image(image)

    for name, value in (
        ("score_threshold", score_threshold),
        ("top_scores", top_scores),
        ("nms_threshold", nms_threshold),
    ):
        if value < 0:
            raise ValueError(f"{name} must not be negative: {value}")

    processed_image = preprocess(image)
    outputs = load_session().run(None, {"input": processed_image})
    height, width = image.shape[:2]

    return postprocess(
        outputs,
        width,
        height,
        score_threshold=score_threshold,
        top_scores=top_scores,
        nms_threshold=nms_threshold,
    )


__all__ = [
    "Face",
    "Point",
    "detect_faces",
    "draw_faces",
    "read_image",
    "read_image_url",
]
