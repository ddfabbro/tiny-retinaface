# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Type hints, which type checkers now pick up from the installed package.
- `Face` and `Point` can be imported from the package.
- `tiny_retinaface.__version__`.
- `tiny-retinaface` command, which detects faces in image files and URLs and
  prints them as JSON. `--version` prints the installed version.
- Examples for cropping faces, blurring faces and using a webcam.
- `read_image_url` has a `timeout` option, 30 seconds by default. It could wait
  forever before.

### Changed

- **Breaking:** the package is now imported as `tiny_retinaface` instead of
  `retinaface`, so it can be installed alongside `retina-face` (used by
  DeepFace). Replace `from retinaface import ...` with
  `from tiny_retinaface import ...`. The PyPI name is still `tiny-retinaface`.
  When upgrading an environment that also has `retina-face`, reinstall
  `retina-face` afterwards to restore the files 0.1.0 overwrote.
- **Breaking:** `detect_faces` takes one image instead of also taking batches, and
  its parameter is called `image` instead of `inputs`. Replace
  `detect_faces(images)` with `[detect_faces(image) for image in images]`, which is
  as fast or faster. The result now has a precise type, `list[Face]`, and
  channels-first images raise an error instead of being read as a batch.
- `detect_faces` raises a `TypeError` for unknown options, such as a misspelled
  `score_threshold`, instead of ignoring them.
- `detect_faces` raises a `ValueError` for empty images and negative options, and
  `read_image` and `read_image_url` for an unknown `color_mode`.
- `read_image_url` only accepts `http://` and `https://` URLs. It also read local
  files from `file://` URLs before. Use `read_image` for those.
- The dependencies have minimum versions: NumPy 1.24, OpenCV 4.7 and ONNX Runtime
  1.15.
- `detect_faces` is faster, because it only decodes the likely faces.
- `top_scores=0` means no limit. It returned no faces before.
- `read_image` and `read_image_url` return `None` for empty files, as they do for
  other files that are not images, instead of raising an OpenCV error.
- The package includes `THIRD_PARTY_NOTICES.md`, which documents the origin of the
  bundled weights and the non-commercial terms of their training data.
- The weights ship as `tiny_retinaface/weights.onnx` instead of a Python module, so
  `retinaface.weights` no longer exists.

### Removed

- Support for Python 3.9 and 3.10.

### Fixed

- Wildcard imports (`import *`) no longer raise a `TypeError`.
- Importing the package no longer fails with OpenCV 4.10 and older.
- `draw_faces` raises an error when it can't save the image, instead of ignoring
  it, and supports non-ASCII paths on Windows.
- `read_image_url` raises an `OSError` when a download is cut short and a
  `ValueError` for malformed URLs, instead of errors from `http.client`.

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
