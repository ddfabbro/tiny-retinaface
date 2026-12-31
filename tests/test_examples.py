import runpy
import sys
from pathlib import Path

import numpy as np

from tiny_retinaface import detect_faces, read_image

ROOT = Path(__file__).parent.parent
IMAGE = ROOT / "images" / "test.jpg"


def run_example(monkeypatch, name, *args):
    monkeypatch.setattr(sys, "argv", [name, *map(str, args)])
    runpy.run_path(str(ROOT / "examples" / name))


def test_crop_faces(monkeypatch, tmp_path):
    run_example(monkeypatch, "crop_faces.py", IMAGE, tmp_path / "faces")

    assert len(list((tmp_path / "faces").iterdir())) == 22


def test_blur_faces(monkeypatch, tmp_path):
    output = tmp_path / "blurred.jpg"
    run_example(monkeypatch, "blur_faces.py", IMAGE, output)

    assert read_image(output).shape == read_image(IMAGE).shape
    assert not np.array_equal(read_image(output), read_image(IMAGE))
    assert len(detect_faces(read_image(output))) == 0
