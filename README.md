# Tiny RetinaFace

![ci](https://github.com/ddfabbro/tiny-retinaface/actions/workflows/ci.yaml/badge.svg)
![python](https://img.shields.io/badge/python-3.11+-blue)
![license](https://img.shields.io/badge/license-MIT-blue)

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

> **Warning:** Don't install this in the same environment as [`retina-face`](https://pypi.org/project/retina-face/), which DeepFace uses. Both are imported as `retinaface`, so they overwrite each other's files.

For servers and containers without a display, see "Headless OpenCV" below.

## Usage

```python
from retinaface import read_image, detect_faces, draw_faces

# Read image as RGB ndarray
image = read_image("photo.jpg")

# Detect faces as list of Face objects
faces = detect_faces(image)

# Save a copy with the faces drawn on it
draw_faces(image, faces, filename="faces.jpg")
```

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

## Headless OpenCV

`pip install tiny-retinaface` installs `opencv-python`, which needs graphics libraries that servers and containers often lack. If you get `ImportError: libGL.so.1`, use `opencv-python-headless` instead.

The two can't be installed together. Start from a new environment, install the dependencies yourself, then add Tiny RetinaFace without them:

```
pip install numpy onnxruntime opencv-python-headless
pip install --no-deps tiny-retinaface
```

In a uv project, exclude `opencv-python` in `pyproject.toml`, then run `uv add tiny-retinaface opencv-python-headless`:

```toml
[tool.uv]
exclude-dependencies = ["opencv-python"]
```

## When not to use it

- **You need the highest accuracy.** The model is a small RetinaFace, with a MobileNet 0.25 backbone. Larger models find more small, blurred or partly hidden faces.
- **You need to recognize people.** This finds where faces are, not whose they are.
- **You need it for commercial work.** The code is MIT, but the weights were trained on data restricted to non-commercial use, so check those terms first.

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

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
