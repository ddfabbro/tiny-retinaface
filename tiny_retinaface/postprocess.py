import math
from collections.abc import Sequence
from functools import lru_cache

import cv2
import numpy as np

from .types import Face, create_face

ANCHOR_STRIDES = [8, 16, 32]
ANCHOR_SIZES = [(16, 32), (64, 128), (256, 512)]
V_C = 0.1
V_S = 0.2


@lru_cache(maxsize=1)
def generate_anchors(width: int, height: int) -> np.ndarray:
    anchors = []
    for stride, sizes in zip(ANCHOR_STRIDES, ANCHOR_SIZES, strict=True):
        nx = math.ceil(width / stride)
        ny = math.ceil(height / stride)
        ns = len(sizes)
        xx, yy = np.meshgrid(range(nx), range(ny))
        xy = np.column_stack((xx.ravel(), yy.ravel()))
        xy = (xy + 0.5) * stride / [width, height]
        xy = np.repeat(xy, ns, axis=0)
        wh = np.array(sizes)[:, np.newaxis] / [width, height]
        wh = np.tile(wh, (nx * ny, 1))
        anchors.append(np.hstack((xy, wh)))
    return np.concatenate(anchors)


def rebuild_boxes(boxes: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    boxes[..., :2] = anchors[..., :2] + anchors[..., 2:] * boxes[..., :2] * V_C
    boxes[..., 2:] = anchors[..., 2:] * np.exp(boxes[..., 2:] * V_S)
    boxes[..., :2] -= boxes[..., 2:] / 2
    return boxes


def rebuild_pts(pts: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    pts[..., :2] = anchors[..., :2] + anchors[..., 2:] * pts[..., :2] * V_C
    pts[..., 2:4] = anchors[..., :2] + anchors[..., 2:] * pts[..., 2:4] * V_C
    pts[..., 4:6] = anchors[..., :2] + anchors[..., 2:] * pts[..., 4:6] * V_C
    pts[..., 6:8] = anchors[..., :2] + anchors[..., 2:] * pts[..., 6:8] * V_C
    pts[..., 8:10] = anchors[..., :2] + anchors[..., 2:] * pts[..., 8:10] * V_C
    return pts


def postprocess(
    outputs: Sequence[np.ndarray],
    width: int,
    height: int,
    *,
    score_threshold: float,
    top_scores: int,
    nms_threshold: float,
) -> list[Face]:
    boxes, scores, pts = (output[0] for output in outputs)
    scores = scores[:, 1]
    anchors = generate_anchors(width, height)

    # Few anchors pass the threshold, so select them before decoding
    keep = scores > score_threshold
    boxes, scores, pts, anchors = boxes[keep], scores[keep], pts[keep], anchors[keep]

    boxes = rebuild_boxes(boxes, anchors)
    pts = rebuild_pts(pts, anchors)
    boxes *= [width, height] * 2
    pts *= [width, height] * 5

    indices = cv2.dnn.NMSBoxes(
        boxes.tolist(),
        scores,
        score_threshold,
        nms_threshold,
        top_k=top_scores,
    )
    faces = zip(boxes[indices], scores[indices], pts[indices], strict=True)

    return [create_face(*face) for face in faces]
