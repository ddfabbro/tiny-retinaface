from dataclasses import dataclass

import numpy as np


@dataclass
class Point:
    x: int
    y: int


@dataclass
class Face:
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
