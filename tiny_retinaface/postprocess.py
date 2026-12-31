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


@lru_cache(maxsize=len(ANCHOR_STRIDES))
def generate_anchors(
    stride: int, sizes: tuple[int, ...], width: int, height: int, batch_size: int
) -> np.ndarray:
    nx = math.ceil(width / stride)
    ny = math.ceil(height / stride)
    ns = len(sizes)
    xx, yy = np.meshgrid(range(nx), range(ny))
    xy = np.column_stack((xx.ravel(), yy.ravel()))
    xy = (xy + 0.5) * stride / [width, height]
    wh = np.array(sizes)[:, np.newaxis] / [width, height]
    anchors = np.hstack((np.repeat(xy, ns, axis=0), np.tile(wh, (nx * ny, 1))))
    return np.repeat(anchors[np.newaxis, ...], batch_size, axis=0)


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


def filter_results(
    boxes: np.ndarray,
    scores: np.ndarray,
    pts: np.ndarray,
    score_threshold: float,
    top_scores: int,
    nms_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores = scores[:, 1]

    mask = scores > score_threshold
    boxes, scores, pts = boxes[mask], scores[mask], pts[mask]

    order = scores.argsort()[::-1][:top_scores]
    boxes, scores, pts = boxes[order], scores[order], pts[order]

    # OpenCV accepts arrays here, but its type hints only allow sequences
    indices = cv2.dnn.NMSBoxes(
        boxes,  # type: ignore[arg-type]
        scores,  # type: ignore[arg-type]
        score_threshold,
        nms_threshold,
    )
    boxes, scores, pts = boxes[indices], scores[indices], pts[indices]

    return boxes, scores, pts


def postprocess(
    outputs: Sequence[np.ndarray],
    batch_size: int,
    _: int,
    height: int,
    width: int,
    *,
    score_threshold: float,
    top_scores: int,
    nms_threshold: float,
) -> list[list[Face]]:
    boxes, scores, pts = outputs

    start = 0
    for stride, sizes in zip(ANCHOR_STRIDES, ANCHOR_SIZES, strict=True):
        anchors = generate_anchors(stride, sizes, width, height, batch_size)
        end = start + anchors.shape[1]
        boxes[:, start:end, :] = rebuild_boxes(boxes[:, start:end, :], anchors)
        pts[:, start:end, :] = rebuild_pts(pts[:, start:end, :], anchors)
        start = end

    boxes *= [width, height] * 2
    pts *= [width, height] * 5

    results = []
    for batch in zip(boxes, scores, pts, strict=True):
        batch = filter_results(*batch, score_threshold, top_scores, nms_threshold)
        results.append([create_face(b, s, p) for b, s, p in zip(*batch, strict=True)])

    return results
