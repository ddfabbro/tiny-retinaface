# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **Breaking:** the package is now imported as `tiny_retinaface` instead of
  `retinaface`, so it can be installed alongside `retina-face` (used by
  DeepFace). Replace `from retinaface import ...` with
  `from tiny_retinaface import ...`. The PyPI name is still `tiny-retinaface`.
  When upgrading an environment that also has `retina-face`, reinstall
  `retina-face` afterwards to restore the files 0.1.0 overwrote.

### Removed

- Support for Python 3.9 and 3.10.

### Fixed

- Wildcard imports (`import *`) no longer raise a `TypeError`.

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
