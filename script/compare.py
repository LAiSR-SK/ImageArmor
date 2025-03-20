#!/usr/bin/env python3
# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Script for comparing two batches of images.
See ```compare.py -h``` for details.
"""

import sys

sys.stdout = sys.__stderr__

from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Final, Iterable, List

import torch
from pandas import DataFrame
from PIL import Image

from util.metric import all_similarity_metrics


def batched(iterable: Iterable, n=1):
    length = len(iterable)
    for ndx in range(0, length, n):
        yield iterable[ndx : min(ndx + n, length)]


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
    parser.add_argument(
        "--delim",
        "-d",
        default="\t",
        help="Delimiter for output. Defaults to the tab character (\\t).",
    )
    parser.add_argument(
        "--batch-size",
        "-b",
        default=64,
        help="Batch size for metrics. Defaults to 64.",
    )

    return parser.parse_args()


def main() -> None:
    args: Final[Namespace] = get_args()

    if len(args.x) != len(args.y):
        print(
            f"Received different numbers of images for x ({len(args.x)} and y {len(args.y)})"
        )
        exit(1)

    print()

    delim: Final[str] = args.delim
    print(
        f"image x{delim}image y{delim}dss{delim}gmsd{delim}haarpsi{delim}lpips{delim}psnr{delim}srsim{delim}vifs{delim}vsi",
        file=sys.__stdout__
    )
    sorted_x: Final[List[Path]] = sorted(args.x)
    sorted_y: Final[List[Path]] = sorted(args.y)

    for batch_x, batch_y in zip(batched(sorted_x, args.batch_size), batched(sorted_y, args.batch_size)):
        images_x: List[Image.Image] = [Image.open(img) for img in batch_x]
        images_y: List[Image.Image] = [Image.open(img) for img in batch_y]

        data: DataFrame = all_similarity_metrics(images_x, images_y)
        data.insert(0, "image y", batch_y)
        data.insert(0, "image x", batch_x)

        data.to_csv(sys.__stdout__, sep=args.delim, index=False, header=False)
        print("\n", file=sys.__stdout__)
    sys.stdout.flush()  # type: ignore
    sys.stdout = sys.__stderr__


if __name__ == "__main__":
    torch.set_default_device("cpu") # "cuda" if torch.cuda.is_available() else "cpu")
    main()
else:
    raise ImportError("This file cannot be imported")

sys.stdout = sys.__stdout__
