import json
from dataclasses import asdict
from pathlib import Path

import pytest

from tiny_retinaface import __version__, detect_faces, read_image
from tiny_retinaface.cli import main

IMAGE = str(Path(__file__).parent.parent / "images" / "test.jpg")


def test_multiple_images(capsys):
    assert main([IMAGE, IMAGE]) == 0

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2

    faces = [asdict(face) for face in detect_faces(read_image(IMAGE))]

    for line in lines:
        result = json.loads(line)
        assert result["image"] == IMAGE
        assert len(result["faces"]) == 22
        assert result["faces"] == faces


def test_thresholds(capsys):
    main([IMAGE, "--score-threshold", "0.1"])
    assert len(json.loads(capsys.readouterr().out)["faces"]) == 42

    main([IMAGE, "--nms-threshold", "1"])
    assert len(json.loads(capsys.readouterr().out)["faces"]) > 22


def test_draw(tmp_path):
    # OpenCV can't write to non-ASCII paths on Windows by itself
    output = tmp_path / "顔.jpg"

    assert main([IMAGE, "--draw", str(output)]) == 0
    assert read_image(output).shape == read_image(IMAGE).shape


def test_draw_multiple_images():
    with pytest.raises(SystemExit):
        main([IMAGE, IMAGE, "--draw", "output.jpg"])


def test_errors(tmp_path, capsys):
    text, empty = tmp_path / "text.jpg", tmp_path / "empty.jpg"
    text.write_text("not an image")
    empty.touch()

    # The remaining images are still processed
    assert main([str(text), str(empty), str(tmp_path / "missing.jpg"), IMAGE]) == 1

    captured = capsys.readouterr()
    assert len(captured.out.splitlines()) == 1
    for name in ("text.jpg", "empty.jpg", "missing.jpg"):
        assert f"{name}: " in captured.err


@pytest.mark.parametrize("output", ["missing/output.jpg", "output.txt"])
def test_draw_errors(tmp_path, output):
    assert main([IMAGE, "--draw", str(tmp_path / output)]) == 1


def test_version(capsys):
    with pytest.raises(SystemExit) as error:
        main(["--version"])

    assert error.value.code == 0
    assert capsys.readouterr().out == f"tiny-retinaface {__version__}\n"


def test_url(capsys):
    # Nothing listens on port 1, so this fails without needing a network
    url = "http://127.0.0.1:1/test.jpg"

    assert main([url]) == 1
    assert f"{url}: " in capsys.readouterr().err
