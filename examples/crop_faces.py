"""Save each face in an image to its own file.

Usage: python examples/crop_faces.py images/test.jpg faces/
"""

import sys
from pathlib import Path

import cv2

from tiny_retinaface import detect_faces, read_image

image_path, output_path = sys.argv[1:]
output_dir = Path(output_path)
output_dir.mkdir(parents=True, exist_ok=True)

image = read_image(image_path)

for i, face in enumerate(detect_faces(image)):
    # Boxes can start outside the image when a face is partly out of frame
    left, top = max(face.x, 0), max(face.y, 0)
    crop = image[top : face.y + face.height, left : face.x + face.width]

    crop_path = str(output_dir / f"{i}.jpg")

    if not cv2.imwrite(crop_path, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)):
        sys.exit(f"Could not write {crop_path}")
