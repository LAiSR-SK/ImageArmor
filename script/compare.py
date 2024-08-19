#!/usr/bin/env python3
# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Script for comparing two batches of images.
See ```compare.py -h``` for details.
"""

import sys

from regex import W

sys.stdout = sys.__stderr__

from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Final, List

import numpy as np
import torch
from numpy.typing import NDArray
from pandas import DataFrame
from PIL import Image

from image_patriot.transform import as_ndarray
from util.metric import all_similarity_metrics


def get_args() -> Namespace:
    parser: Final[ArgumentParser] = ArgumentParser(
        "compare",
        description="Command line tool for comparing image sets.",
    )
    parser.add_argument(
        "-x",
        type=Path,
        nargs="+",
        help="First list of images to compare. Images are compared pairwise in alphabetical order.",
    )
    parser.add_argument(
        "-y",
        type=Path,
        nargs="+",
        help="Second list of images to compare. Images are compared pairwise in alphabetical order.",
    )

    return parser.parse_args()


def main() -> None:
    args: Final[Namespace] = get_args()

    if len(args.x) != len(args.y):
        print(
            f"Received different numbers of images for x ({len(args.x)} and y {len(args.y)})"
        )
        exit(1)

    sorted_x: Final[List[Path]] = sorted(args.x)
    sorted_y: Final[List[Path]] = sorted(args.y)

    images_x: List[Image.Image] = [Image.open(img) for img in sorted_x]
    images_y: List[Image.Image] = [Image.open(img) for img in sorted_y]

    data: DataFrame = all_similarity_metrics(images_x, images_y)

    delta: Final[NDArray] = np.abs(as_ndarray(images_x) - as_ndarray(images_y))
    eps: Final[NDArray] = np.max(delta, axis=tuple(range(1, delta.ndim)))
    data.insert(0, "epsilon", eps)
    
    data.insert(0, "image x", sorted_x)
    data.insert(0, "image y", sorted_y)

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
