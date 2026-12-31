import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import version
from pathlib import Path

import cv2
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
from tiny_retinaface.postprocess import postprocess

# Some of the faces in images/test.jpg, checked by eye
KNOWN_FACES = [
    Face(
        score=0.9997,
        x=142,
        y=322,
        width=60,
        height=72,
        landmarks=[
            Point(160, 348),
            Point(187, 345),
            Point(177, 362),
            Point(165, 376),
            Point(188, 374),
        ],
    ),
    # Tilted
    Face(
        score=0.9718,
        x=923,
        y=216,
        width=58,
        height=79,
        landmarks=[
            Point(945, 237),
            Point(964, 243),
            Point(951, 254),
            Point(941, 270),
            Point(955, 275),
        ],
    ),
    # At the top edge of the image
    Face(
        score=0.9392,
        x=418,
        y=-1,
        width=42,
        height=46,
        landmarks=[
            Point(434, 6),
            Point(453, 5),
            Point(448, 13),
            Point(438, 27),
            Point(454, 26),
        ],
    ),
]


def assert_same_face(face, expected):
    """Compare faces, allowing for small differences between platforms."""

    def coordinates(face):
        points = [(point.x, point.y) for point in face.landmarks]
        return np.array([(face.x, face.y), (face.width, face.height), *points])

    assert face.score == pytest.approx(expected.score, abs=0.01)
    np.testing.assert_allclose(coordinates(face), coordinates(expected), atol=2)


def closest_face(faces, expected):
    return min(faces, key=lambda f: abs(f.x - expected.x) + abs(f.y - expected.y))


@pytest.fixture
def test_image_path():
    root = Path(__file__).parent.parent
    return root / "images" / "test.jpg"


@pytest.fixture
def server_url(test_image_path):
    """URL of a local server, so the tests don't need a network connection."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            data = test_image_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data[:100] if self.path == "/truncated.jpg" else data)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        yield f"http://127.0.0.1:{server.server_port}"
        server.shutdown()
        thread.join()


def test_detect_face_color(test_image_path):
    image = read_image(test_image_path)
    faces = detect_faces(image)

    assert len(faces) == 22


@pytest.mark.parametrize("expected", KNOWN_FACES)
def test_detect_face_values(test_image_path, expected):
    faces = detect_faces(read_image(test_image_path))

    assert_same_face(closest_face(faces, expected), expected)


def test_box_out_of_frame():
    # Model outputs for a 32x32 image, with one detection: the second anchor, which
    # is 32 pixels wide and centered on (4, 4)
    boxes, scores, landmarks = (np.zeros((1, 42, n), np.float32) for n in (4, 2, 10))
    scores[0, 1, 1] = 0.95

    [[face]] = postprocess(
        [boxes, scores, landmarks],
        *(1, 3, 32, 32),
        score_threshold=0.9,
        top_scores=10,
        nms_threshold=0.4,
    )

    # Boxes are not clipped, so that users can tell a face is partly out of frame
    assert (face.x, face.y, face.width, face.height) == (-12, -12, 32, 32)
    assert face.landmarks == [Point(4, 4)] * 5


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


@pytest.mark.parametrize("color_mode", ["COLOR", "GRAYSCALE"])
def test_detect_face_batch_order(test_image_path, color_mode):
    image = read_image(test_image_path, color_mode=color_mode)
    images = [image, image[:, ::-1], np.zeros_like(image)]

    output_batch = detect_faces(np.stack(images))

    assert len(output_batch) == len(images)
    assert output_batch[2] == []

    # Each image gets the same faces as when it is processed alone
    for faces, single_image in zip(output_batch, images, strict=True):
        expected_faces = detect_faces(single_image)
        assert len(faces) == len(expected_faces)

        for expected in expected_faces:
            assert_same_face(closest_face(faces, expected), expected)


def test_read_image_channel_order(tmp_path):
    path = tmp_path / "red.png"
    cv2.imwrite(str(path), np.full((4, 4, 3), (0, 0, 255), dtype=np.uint8))  # BGR

    assert (read_image(path) == (255, 0, 0)).all()


def test_read_image_url(server_url, test_image_path):
    image = read_image_url(f"{server_url}/test.jpg")

    np.testing.assert_array_equal(image, read_image(test_image_path))


def test_read_image_url_truncated(server_url):
    with pytest.raises(OSError, match="IncompleteRead"):
        read_image_url(f"{server_url}/truncated.jpg")


def test_read_image_url_invalid(test_image_path):
    with pytest.raises(ValueError, match="Invalid URL"):
        read_image_url("http://127.0.0.1:1/my photo.jpg")

    # Only downloads, so that a URL can't be used to read local files
    with pytest.raises(ValueError, match="http://"):
        read_image_url(test_image_path.as_uri())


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


@pytest.mark.parametrize("option", ["score_threshold", "top_scores", "nms_threshold"])
def test_negative_options(option):
    with pytest.raises(ValueError, match=option):
        detect_faces(np.zeros((32, 32, 3)), **{option: -1})


def test_unknown_color_mode(test_image_path):
    with pytest.raises(ValueError, match="color_mode"):
        read_image(test_image_path, color_mode="color")  # type: ignore[arg-type]


@pytest.mark.parametrize("content", [b"", b"not an image"])
def test_read_invalid_image(tmp_path, content):
    path = tmp_path / "invalid.jpg"
    path.write_bytes(content)

    assert read_image(path) is None


def test_read_image_url_timeout():
    # Accepts connections, but never answers
    with socket.create_server(("127.0.0.1", 0)) as server:
        url = f"http://127.0.0.1:{server.getsockname()[1]}/test.jpg"

        with pytest.raises(TimeoutError):
            read_image_url(url, timeout=0.1)


def test_draw_faces():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    landmarks = [
        Point(50, 70),
        Point(90, 70),
        Point(70, 90),
        Point(50, 115),
        Point(90, 115),
    ]
    face = Face(score=0.9, x=20, y=30, width=100, height=120, landmarks=landmarks)

    result = draw_faces(image, [face])

    def color_at(x, y):
        return tuple(result[y, x].tolist())

    # Box, on the left, right and bottom edges. The score covers the top one.
    assert color_at(20, 100) == (255, 0, 0)
    assert color_at(120, 100) == (255, 0, 0)
    assert color_at(70, 150) == (255, 0, 0)

    # Landmarks, in RGB
    assert [color_at(point.x, point.y) for point in landmarks] == [
        (255, 0, 0),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 0),
        (0, 0, 255),
    ]

    # Score, in white at the top of the box
    assert (result[25:50, 20:120] == 255).all(axis=-1).any()

    # Nothing is drawn elsewhere, or on the input image
    assert color_at(105, 130) == (0, 0, 0)
    assert color_at(10, 100) == (0, 0, 0)
    assert not image.any()


def test_draw_faces_file(test_image_path, tmp_path):
    image = read_image(test_image_path)
    output = tmp_path / "faces.png"

    result = draw_faces(image, detect_faces(image), str(output))

    np.testing.assert_array_equal(read_image(output), result)


def test_draw_faces_too_large(tmp_path):
    output = tmp_path / "faces.jpg"

    # JPEG images can't be larger than 65535 pixels. Depending on its version, OpenCV
    # raises an error itself.
    with pytest.raises((OSError, cv2.error)):
        draw_faces(np.zeros((70000, 1, 3), np.uint8), [], output)

    assert not output.exists()


@pytest.mark.parametrize(
    ("image", "exception"),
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
        (np.zeros((0, 0, 3)), ValueError),  # Empty image
        (np.zeros((0, 320, 240, 3)), ValueError),  # Empty batch
    ],
)
def test_invalid_inputs(image, exception):
    with pytest.raises(exception):
        detect_faces(image)
