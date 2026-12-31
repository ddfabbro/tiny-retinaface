from dataclasses import dataclass

import numpy as np


@dataclass
class Point:
    """
    A facial landmark, in pixels.

    Attributes:
        x: Distance from the left edge of the image.
        y: Distance from the top edge of the image.
    """

    x: int
    y: int


@dataclass
class Face:
    """
    A detected face, with its box and landmarks in pixels.

    The box is not clipped to the image, so a face that is partly out of frame can
    have negative coordinates or extend past the right and bottom edges.

    Attributes:
        score: Confidence, from 0 to 1.
        x: Left edge of the box.
        y: Top edge of the box.
        width: Width of the box.
        height: Height of the box.
        landmarks: Right eye, left eye, nose, right mouth corner and left mouth
            corner, in this order. Right and left are the person's own.
    """

    score: float
    x: int
    y: int
    width: int
    height: int
    landmarks: list[Point]


def create_face(box: np.ndarray, score: float, pts: np.ndarray) -> Face:
    landmarks = [Point(int(x), int(y)) for x, y in pts.reshape(-1, 2)]
    x, y, width, height = [int(i) for i in box]
    return Face(float(score), x, y, width, height, landmarks)
