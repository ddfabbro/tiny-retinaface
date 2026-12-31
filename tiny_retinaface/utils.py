import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal
from urllib.request import urlopen

import cv2
import numpy as np

from .types import Face

ColorMode = Literal["COLOR", "GRAYSCALE"]

COLOR_MODES = {
    "GRAYSCALE": cv2.IMREAD_GRAYSCALE,
    "COLOR": cv2.IMREAD_COLOR,
}

SCALING_FACTOR = 0.2
TEXT_FONT = cv2.FONT_HERSHEY_DUPLEX
TEXT_SCALING = 0.12
TEXT_COLOR = (255, 255, 255)
BOX_COLOR = (0, 0, 255)
LANDMARKS_COLORS = [
    (0, 0, 255),  # Right eye (Red)
    (0, 255, 255),  # Left eye (Yellow)
    (255, 0, 255),  # Nose (Magenta)
    (0, 255, 0),  # Right mouth (Green)
    (255, 0, 0),  # Left mouth (Blue)
]


def decode_image(data: bytes, color_mode: ColorMode) -> np.ndarray | None:
    if color_mode not in COLOR_MODES:
        raise ValueError(f"color_mode must be one of {[*COLOR_MODES]}: {color_mode!r}")

    # OpenCV raises an error for empty files, but returns None for other invalid ones
    if not data:
        return None

    image = cv2.imdecode(np.frombuffer(data, np.uint8), COLOR_MODES[color_mode])

    # BGR -> RGB (cv2.IMREAD_COLOR_RGB requires OpenCV 4.11)
    if color_mode == "COLOR" and image is not None:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return image


# These return None if the file is not an image. `| Any` stands for that, so that
# type checkers don't require a None check on every call.
def read_image(
    path: str | os.PathLike[str], color_mode: ColorMode = "COLOR"
) -> np.ndarray | Any:
    """
    Read an image file.

    Args:
        path: Path of the image.
        color_mode: `"COLOR"` for RGB, or `"GRAYSCALE"`.

    Returns:
        The image, or `None` if the file is not a supported image. The shape is
            `(H, W, 3)` for color and `(H, W)` for grayscale.

    Raises:
        OSError: If the file can't be read.
        ValueError: If `color_mode` is not supported.
    """
    return decode_image(Path(path).read_bytes(), color_mode)


def read_image_url(
    url: str, color_mode: ColorMode = "COLOR", timeout: float = 30
) -> np.ndarray | Any:
    """
    Download an image and read it.

    Args:
        url: URL of the image.
        color_mode: `"COLOR"` for RGB, or `"GRAYSCALE"`.
        timeout: Seconds to wait for the server before giving up.

    Returns:
        The image, or `None` if the file is not a supported image. The shape is
            `(H, W, 3)` for color and `(H, W)` for grayscale.

    Raises:
        OSError: If the download fails or times out.
        ValueError: If `url` is not valid or `color_mode` is not supported.
    """
    with urlopen(url, timeout=timeout) as response:  # noqa: S310
        data = response.read()

    return decode_image(data, color_mode)


def draw_faces(
    image: np.ndarray,
    faces: Iterable[Face],
    filename: str | os.PathLike[str] | None = None,
) -> np.ndarray:
    """
    Draw the box, score and landmarks of each face on a copy of an image.

    Args:
        image: RGB image, `(H, W, 3)`.
        faces: Faces to draw, from `detect_faces`.
        filename: Where to save the result, if anywhere. The extension sets the
            format.

    Returns:
        The RGB image with the faces drawn on it.

    Raises:
        OSError: If the file can't be written.
        cv2.error: If the file extension is not a supported image format.
    """
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    for face in faces:
        face_area = face.width * face.height
        rel_size = max(1, int(face_area**SCALING_FACTOR))

        pt1 = (face.x, face.y)
        pt2 = (face.x + face.width, face.y + face.height)
        cv2.rectangle(image, pt1, pt2, BOX_COLOR, rel_size)

        text = f"{face.score:.5f}"
        org = (face.x, int(face.y + face.height * TEXT_SCALING))
        text_size = rel_size * TEXT_SCALING
        cv2.putText(image, text, org, TEXT_FONT, text_size, TEXT_COLOR)

        for landmarks, color in zip(face.landmarks, LANDMARKS_COLORS, strict=False):
            center = (landmarks.x, landmarks.y)
            cv2.circle(image, center, rel_size, color, -1)

    if filename:
        # Unlike cv2.imwrite, this supports non-ASCII paths on Windows and raises an
        # error if the file can't be written
        _, data = cv2.imencode(Path(filename).suffix, image)
        Path(filename).write_bytes(data.tobytes())

    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
