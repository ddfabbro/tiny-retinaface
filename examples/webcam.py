"""Detect faces from a webcam. Press q to quit.

Needs opencv-python, because opencv-python-headless can't open windows.

Usage: python examples/webcam.py
"""

import sys

import cv2

from tiny_retinaface import detect_faces, draw_faces

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    sys.exit("Could not open the webcam")

while True:
    success, frame = camera.read()

    if not success:
        break

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = draw_faces(image, detect_faces(image))
    cv2.imshow("Tiny RetinaFace", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    if cv2.waitKey(1) == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
