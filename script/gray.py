#!/usr/bin/env python3
# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Script for grayscaling images.
See ```gray.py -h``` for details.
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


def get_args() -> Namespace:
    parser: Final[ArgumentParser] = ArgumentParser(
        "gray", description="Command line tool for grayscaling images."
    )
    
    parser.add_argument(
        "images",
        type=Path,
        nargs="+",
        help="Paths of image files to grayscale. Use file globs to pass multiple inputs."
    )
    parser.add_argument(
        "--out",
        "-o",
        type=Path,
        required=True,
        help="Directory output images will be saved to. Created if it does not already exist."
    )
    
    return parser.parse_args()


def main() -> None:
    args: Final[Namespace] = get_args()
    
    sorted_image_paths: Final[List[Path]] = sorted(args.images)
    images: Final[List[Image.Image]] = [Image.open(img) for img in sorted_image_paths]
    
    grayscaled: Final[List[Image.Image]] = [img.convert("L") for img in images]
    
    names: Final[List[str]] = [path.stem for path in sorted_image_paths]
    for img, name in zip(grayscaled, names):
        img.save(str(args.out / f"{name}.png"))
        
    data: Final[DataFrame] = DataFrame(
        {
            "input image": sorted_image_paths,
            "output image": [args.out / f"{name}.png" for name in names],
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
