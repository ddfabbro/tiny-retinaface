<img src="https://github.com/ddfabbro/tiny-retinaface/blob/master/docs/logo.svg?raw=true" alt="Tiny RetinaFace logo" width="80">

# Tiny RetinaFace

[![ci](https://github.com/ddfabbro/tiny-retinaface/actions/workflows/ci.yaml/badge.svg?branch=master)](https://github.com/ddfabbro/tiny-retinaface/actions/workflows/ci.yaml)
[![coverage](https://img.shields.io/badge/coverage-100%25-brightgreen)](https://github.com/ddfabbro/tiny-retinaface/actions/workflows/ci.yaml)
[![pypi](https://img.shields.io/pypi/v/tiny-retinaface)](https://pypi.org/project/tiny-retinaface/)
[![python](https://img.shields.io/badge/python-3.11+-blue)](https://pypi.org/project/tiny-retinaface/)
[![license](https://img.shields.io/badge/license-MIT-blue)](https://github.com/ddfabbro/tiny-retinaface/blob/master/LICENSE)

**Face detection in a 2 MB package. Weights included, works offline.**

Tiny RetinaFace finds faces and five facial landmarks (eyes, nose and mouth corners) in images.

- **Nothing else to download.** The weights are inside the package, so it works in containers, on servers and on devices without internet access.
- **Runs on the CPU.** It only needs NumPy, OpenCV and ONNX Runtime, not PyTorch, TensorFlow or CUDA.
- **One function.** `detect_faces` takes a NumPy array, in color or grayscale, single or batched.

![Faces detected in the World's Largest Selfie](https://github.com/ddfabbro/tiny-retinaface/blob/master/images/results.jpg?raw=true)

## Installation

```
pip install tiny-retinaface
```

## Usage

```python
from tiny_retinaface import read_image, detect_faces, draw_faces

# Read image as RGB ndarray
image = read_image("photo.jpg")

# Detect faces as list of Face objects
faces = detect_faces(image)

# Save a copy with the faces drawn on it
draw_faces(image, faces, filename="faces.jpg")
```

You can also pass your own arrays, in RGB or grayscale, with pixel values from 0 to 255.

Each face has a confidence score, a bounding box and five landmarks, in pixels:

```python
Face(
    score=0.9997380375862122,
    x=142,
    y=322,
    width=60,
    height=72,
    landmarks=[
        Point(x=160, y=348),  # Right eye
        Point(x=187, y=345),  # Left eye
        Point(x=177, y=362),  # Nose
        Point(x=165, y=376),  # Right mouth corner
        Point(x=188, y=374),  # Left mouth corner
    ],
)
```

Right and left are the person's own. Boxes are not clipped to the image, so a face that is partly out of frame can have negative coordinates.

### Options

| Option | Default | Description |
|---|---|---|
| `score_threshold` | `0.9` | Lower it to find more faces, at the cost of more false detections. The image above uses `0.1`. |
| `nms_threshold` | `0.4` | Overlap above which two boxes count as the same face. |
| `top_scores` | `10000` | Maximum number of detections to consider. |

### Batches

Stack images of the same size to process them together. The result is one list of faces per image:

```python
import numpy as np

faces_per_image = detect_faces(np.stack([image1, image2]))
```

See the [documentation](https://ddfabbro.com/tiny-retinaface/) for the full API.

## Command line

Pass image paths or URLs to get one line of JSON per image:

```
tiny-retinaface photo.jpg
```

```
{"image": "photo.jpg", "faces": [{"score": 0.9997380375862122, "x": 142, "y": 322, ...}]}
```

Add `--draw faces.jpg` to save a copy with the faces drawn on it, and see `tiny-retinaface --help` for the other options. With [uv](https://docs.astral.sh/uv/), `uvx tiny-retinaface photo.jpg` runs it without installing it first.

## Examples

- [Crop faces](https://github.com/ddfabbro/tiny-retinaface/blob/master/examples/crop_faces.py) into separate files
- [Blur faces](https://github.com/ddfabbro/tiny-retinaface/blob/master/examples/blur_faces.py) for privacy
- [Webcam](https://github.com/ddfabbro/tiny-retinaface/blob/master/examples/webcam.py) detection

## Acknowledgements

- Original RetinaFace implementation: [deepinsight/insightface](https://github.com/deepinsight/insightface)
- Pytorch RetinaFace implementation: [biubug6/Pytorch_Retinaface](https://github.com/biubug6/Pytorch_Retinaface)
- RetinaFace pretrained onnx weights: [yakhyo/retinaface-pytorch](https://github.com/yakhyo/retinaface-pytorch)

## References

```
@inproceedings{Deng2020CVPR,
title = {RetinaFace: Single-Shot Multi-Level Face Localisation in the Wild},
author = {Deng, Jiankang and Guo, Jia and Ververas, Evangelos and Kotsia, Irene and Zafeiriou, Stefanos},
booktitle = {CVPR},
year = {2020}
}
```

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](https://github.com/ddfabbro/tiny-retinaface/blob/master/CONTRIBUTING.md) to get started.

## License

The code is licensed under the MIT License. See the [LICENSE](https://github.com/ddfabbro/tiny-retinaface/blob/master/LICENSE) file for details.

The bundled weights were trained by [yakhyo/retinaface-pytorch](https://github.com/yakhyo/retinaface-pytorch) on data that is restricted to non-commercial use. Before using them commercially, see [THIRD_PARTY_NOTICES.md](https://github.com/ddfabbro/tiny-retinaface/blob/master/THIRD_PARTY_NOTICES.md).
