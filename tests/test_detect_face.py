import os
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pytest

import tiny_retinaface
from tiny_retinaface import (
    Face,
    Point,
    detect_faces,
    draw_faces,
    read_image,
    read_image_url,
)


@pytest.fixture
def test_image_path():
    root = Path(__file__).parent.parent
    return root / "images" / "test.jpg"


@pytest.fixture
def test_image_url(test_image_path):
    # A file:// URL, so the tests don't need a network connection
    return test_image_path.as_uri()


def test_detect_face_color(test_image_path):
    image = read_image(test_image_path)
    faces = detect_faces(image)

    assert len(faces) == 22


def test_detect_face_grayscale(test_image_path):
    image = read_image(test_image_path, color_mode="GRAYSCALE")
    faces = detect_faces(image)

    assert len(faces) == 17


@pytest.mark.parametrize("batch_size", [1, 2, 4, 8])
def test_detect_face_color_batch(test_image_path, batch_size):
    image = read_image(test_image_path)
    input_batch = np.stack([image] * batch_size, axis=0)

    output_batch = detect_faces(input_batch)

    assert len(output_batch) == batch_size

    for faces in output_batch:
        assert len(faces) == 22


@pytest.mark.parametrize("batch_size", [1, 2, 4, 8])
def test_detect_face_grayscale_batch(test_image_path, batch_size):
    image = read_image(test_image_path, color_mode="GRAYSCALE")
    input_batch = np.stack([image] * batch_size, axis=0)

    output_batch = detect_faces(input_batch)

    assert len(output_batch) == batch_size

    for faces in output_batch:
        assert len(faces) == 17


def test_detect_face_image_url(test_image_url):
    image = read_image_url(test_image_url)
    faces = detect_faces(image)

    assert len(faces) == 22


def test_detect_face_options(test_image_path):
    image = read_image(test_image_path)

    assert len(detect_faces(image, score_threshold=0.1)) == 42
    assert len(detect_faces(image, top_scores=1)) == 1
    assert len(detect_faces(image, nms_threshold=1.0)) > 22


def test_result_types(test_image_path):
    face = detect_faces(read_image(test_image_path))[0]

    assert isinstance(face, Face)
    assert all(isinstance(point, Point) for point in face.landmarks)


def test_version():
    assert tiny_retinaface.__version__ == version("tiny-retinaface")


def test_unknown_option(test_image_path):
    image = read_image(test_image_path)

    with pytest.raises(TypeError, match="score_treshold"):
        detect_faces(image, score_treshold=0.1)  # type: ignore[call-arg]


def test_draw_faces(test_image_path):
    image = read_image(test_image_path)
    faces = detect_faces(image)

    draw_faces(image, faces, "tmp.jpg")

    os.remove("tmp.jpg")


@pytest.mark.parametrize(
    "image, exception",
    [
        ("test.jpg", TypeError),  # Image path
        (np.zeros(230400), ValueError),  # Flat image
        (np.zeros((320, 240, 1)), ValueError),  # Invalid number of channels
        (np.zeros((320, 240, 2)), ValueError),  # Grayscale alpha batch
        (np.zeros((320, 240, 4)), ValueError),  # RGBA batch
        (np.zeros((1, 320, 240, 1)), ValueError),  # Invalid number of channels
        (np.zeros((1, 320, 240, 2)), ValueError),  # Grayscale alpha batch
        (np.zeros((1, 320, 240, 4)), ValueError),  # RGBA batch
        (np.zeros((1, 320, 240, 5)), ValueError),  # Invalid number of channels
        (np.zeros((1, 1, 320, 240, 3)), ValueError),  # Unsupported array
    ],
)
def test_invalid_inputs(image, exception):
    with pytest.raises(exception):
        detect_faces(image)
