#!/usr/bin/env python3
# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Script for rounding image pixel values at a certain threshhold or percentile.
See ```round.py -h``` for details.
"""

import sys

sys.stdout = sys.__stderr__

import argparse
import os
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Final, List

import numpy as np
import torch
from numpy.typing import NDArray
from pandas import DataFrame
from PIL import Image

from image_patriot.transform import as_ndarray, as_pillow
from image_patriot.typing import ImageSeriesLike


def get_args() -> Namespace:
    parser: Final[ArgumentParser] = ArgumentParser(
        "round", description="Command line tool for rounding images."
    )

    parser.add_argument(
        "images",
        type=Path,
        nargs="+",
        help="Paths of images files to round. Use file globs to pass multiple inputs.",
    )
    parser.add_argument(
        "--out",
        "-o",
        type=Path,
        required=True,
        help="Directory output images will be saved to. Created if it does not exist.",
    )
    parser.add_argument(
        "--threshold",
        "-t",
        type=float,
        default=0.5,
        help="Threshold value for rounding. Should be in the range [0, 1]. Defaults to 0.5.",
    )
    parser.add_argument(
        "--percentile",
        "-p",
        type=bool,
        default=False,
        action=argparse.BooleanOptionalAction,  # type: ignore
        help="Set to interpret --threshold as a percentile.",
    )

    return parser.parse_args()


def main() -> None:
    args: Final[Namespace] = get_args()

    sorted_image_paths: Final[List[Path]] = sorted(args.images)
    images: List[Image.Image] = [Image.open(img) for img in sorted_image_paths]
    images_ndarray: NDArray = as_ndarray(images)

    n_images: Final[int] = len(images)
    if args.percentile:
        thresholds: NDArray = np.percentile(
            images_ndarray, args.threshold * 100, axis=(1, 2, 3)
        )
    else:
        thresholds: NDArray = np.array([args.threshold] * n_images)

    rounded: ImageSeriesLike = np.stack(
        [img >= pcent for img, pcent in zip(images_ndarray, thresholds)]
    )
    rounded = as_pillow(rounded)

    names: Final[List[str]] = [path.stem for path in sorted_image_paths]

    if not os.path.exists(args.out):
        os.mkdir(args.out)
    for name, img in zip(names, rounded):
        img.save(args.out / f"{name}.png")

    data: Final[DataFrame] = DataFrame(
        {
            "input image": sorted_image_paths,
            "output image": [args.out / f"{name}.png" for name in names],
            "threshold": thresholds,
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
