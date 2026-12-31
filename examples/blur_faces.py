"""Blur every face in an image.

Usage: python examples/blur_faces.py images/test.jpg blurred.jpg
"""

import sys

import cv2

from tiny_retinaface import detect_faces, read_image

image_path, output_path = sys.argv[1:]

image = read_image(image_path)

# A lower threshold than the default, to miss fewer faces
for face in detect_faces(image, score_threshold=0.5):
    # Boxes can start outside the image when a face is partly out of frame
    left, top = max(face.x, 0), max(face.y, 0)
    region = image[top : face.y + face.height, left : face.x + face.width]

    region[:] = cv2.blur(region, (face.width // 2 + 1, face.height // 2 + 1))

if not cv2.imwrite(output_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
    sys.exit(f"Could not write {output_path}")
