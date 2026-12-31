import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict

import cv2

from . import Face, __version__, detect_faces, draw_faces, read_image, read_image_url


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="tiny-retinaface",
        description="Detect faces in images. Prints one line of JSON per image.",
    )
    parser.add_argument("images", nargs="+", metavar="IMAGE", help="image path or URL")
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.9,
        metavar="N",
        help="ignore detections scoring below this (default: %(default)s)",
    )
    parser.add_argument(
        "--nms-threshold",
        type=float,
        default=0.4,
        metavar="N",
        help="overlap above which boxes count as one face (default: %(default)s)",
    )
    parser.add_argument(
        "--draw",
        metavar="FILE",
        help="save the image with its faces drawn to FILE (single image only)",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    args = parser.parse_args(argv)

    if args.draw and len(args.images) > 1:
        parser.error("--draw only works with a single image")

    return args


def process_image(source: str, args: argparse.Namespace) -> list[Face]:
    is_url = source.lower().startswith(("http://", "https://"))
    image = read_image_url(source) if is_url else read_image(source)

    if image is None:
        raise ValueError("not a supported image")

    faces = detect_faces(
        image,
        score_threshold=args.score_threshold,
        nms_threshold=args.nms_threshold,
    )

    if args.draw:
        draw_faces(image, faces, args.draw)

    return faces


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    exit_code = 0

    for source in args.images:
        try:
            faces = process_image(source, args)
        except (OSError, ValueError, cv2.error) as error:
            print(f"tiny-retinaface: {source}: {error}", file=sys.stderr)
            exit_code = 1
        else:
            result = {"image": source, "faces": [asdict(face) for face in faces]}
            print(json.dumps(result), flush=True)

    return exit_code
