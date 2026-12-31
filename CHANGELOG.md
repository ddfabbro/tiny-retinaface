# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Type hints, which type checkers now pick up from the installed package.
- `Face` and `Point` can be imported from `retinaface`.
- `retinaface.__version__`.
- `tiny-retinaface` command, which detects faces in image files and URLs and
  prints them as JSON.
- Examples for cropping faces, blurring faces and using a webcam.

### Changed

- `detect_faces` raises a `TypeError` for unknown options, such as a misspelled
  `score_threshold`, instead of ignoring them.
- The package includes `THIRD_PARTY_NOTICES.md`, which documents the origin of the
  bundled weights and the non-commercial terms of their training data.
- The weights ship as `retinaface/weights.onnx` instead of a Python module, so
  `retinaface.weights` no longer exists.

### Removed

- Support for Python 3.9 and 3.10.

### Fixed

- `from retinaface import *` no longer raises a `TypeError`.
- Importing the package no longer fails with OpenCV 4.10 and older.
- `draw_faces` raises an error when it can't save the image, instead of ignoring
  it, and supports non-ASCII paths on Windows.

## [0.1.0] - 2025-09-13

Initial release.

### Added

- `detect_faces` for grayscale and RGB images, single or batched, returning
  bounding boxes, confidence scores and five facial landmarks.
- `read_image` and `read_image_url` to load images as arrays.
- `draw_faces` to draw detections on an image.
- Pretrained ONNX weights bundled with the package.

[Unreleased]: https://github.com/ddfabbro/tiny-retinaface/compare/0.1.0...HEAD
[0.1.0]: https://github.com/ddfabbro/tiny-retinaface/releases/tag/0.1.0
