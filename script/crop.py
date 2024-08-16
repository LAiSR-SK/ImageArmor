#!/usr/bin/env python3
# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Script for cropping a batch of images to the same uniform, square size.
See ```crop.py -h``` for details
"""

import sys

sys.stdout = sys.__stderr__

import os
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Final, List

import torch
from pandas import DataFrame
from PIL import Image

from util.transform import square_crop_images


def get_args() -> Namespace:
    parser: Final[ArgumentParser] = ArgumentParser(
        "crop", description="Command line tool for cropping a batch of images."
    )
    parser.add_argument(
        "images",
        type=Path,
        nargs="+",
        help="Paths of image files to crop. Use file globs to pass multiple images.",
    )
    parser.add_argument(
        "--out",
        "-o",
        type=Path,
        required=True,
        help="Directory output images will be saved to. Created if it does not already exist.",
    )
    parser.add_argument(
        "--size",
        "-s",
        type=int,
        default=None,
        help="Size to crop the images to (size x size). Defaults to the maximum possible crop.",
    )

    return parser.parse_args()


def main() -> None:
    args: Final[Namespace] = get_args()
    sorted_image_paths: Final[List[Path]] = sorted(args.images)

    images: List[Image.Image] = [Image.open(img) for img in sorted_image_paths]
    if args.size is None:
        size: int = min(*[min(img.size) for img in images])
    else:
        size: int = args.size

    cropped: Final[List[Image.Image]] = square_crop_images(images, size)
    names: Final[List[str]] = [img.stem for img in sorted_image_paths]

    if not os.path.exists(args.out):
        os.mkdir(args.out)
    for name, img in zip(names, cropped):
        img.save(args.out / f"{name}.png")

    n_images: Final[int] = len(args.images)
    data: Final[DataFrame] = DataFrame(
        {
            "input image": sorted_image_paths,
            "output image": [args.out / f"{name}.png" for name in names],
            "size": [size] * n_images,
        }
    )

    sys.stdout = sys.__stdout__
    data.to_csv(sys.stdout, sep="\t", index=False)
    sys.stdout.flush()  # type: ignore
    sys.stdout = sys.__stderr__


if __name__ == "__main__":
    torch.set_default_device("cuda" if torch.cuda.is_available() else "cpu")
    main()
else:
    raise ImportError("This file cannot be imported")

sys.stdout = sys.__stdout__
