---
hide:
  - navigation
---

# Tiny RetinaFace

**Face detection in a 2 MB package. Weights included, works offline.**

Tiny RetinaFace finds faces and five facial landmarks (eyes, nose and mouth corners) in images. It runs on the CPU and only needs NumPy, OpenCV and ONNX Runtime.

![Faces detected in the World's Largest Selfie](https://github.com/ddfabbro/tiny-retinaface/raw/master/images/results.jpg)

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

Each [`Face`][tiny_retinaface.Face] has a confidence score, a bounding box and five landmarks, in pixels:

```python
for face in faces:
    print(face.score, face.x, face.y, face.width, face.height)

    right_eye, left_eye, nose, right_mouth, left_mouth = face.landmarks
    print(nose.x, nose.y)
```

### Find more faces

Lower `score_threshold` to find more faces, at the cost of more false detections. The image above uses `0.1`:

```python
faces = detect_faces(image, score_threshold=0.1)
```

### Process a batch

Stack images of the same size to process them together. The result is one list of faces per image:

```python
import numpy as np

faces_per_image = detect_faces(np.stack([image1, image2]))
```

### Use your own arrays

Images are RGB or grayscale arrays with pixel values from 0 to 255. OpenCV loads images as BGR, so convert them first:

```python
import cv2

image = cv2.cvtColor(cv2.imread("photo.jpg"), cv2.COLOR_BGR2RGB)
```

There are more [examples on GitHub](https://github.com/ddfabbro/tiny-retinaface/tree/master/examples): cropping faces, blurring faces and using a webcam.

## Command line

Pass image paths or URLs to get one line of JSON per image:

```
tiny-retinaface photo.jpg
```

Add `--draw faces.jpg` to save a copy with the faces drawn on it, and see `tiny-retinaface --help` for the other options.

## API

::: tiny_retinaface
    options:
      members:
        - detect_faces
        - read_image
        - read_image_url
        - draw_faces
        - Face
        - Point

## License

The code is licensed under the MIT License. The bundled weights were trained on data that is restricted to non-commercial use. Before using them commercially, see [THIRD_PARTY_NOTICES.md](https://github.com/ddfabbro/tiny-retinaface/blob/master/THIRD_PARTY_NOTICES.md).
