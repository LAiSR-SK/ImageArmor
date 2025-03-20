#!/usr/bin/env python3
# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Script for segmenting images into distinct parts.
See ```segment.py -h``` for details.
"""
import sys

sys.stdout = sys.__stderr__

import os
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Dict, Final, List

import torch
from pandas import DataFrame
from PIL import Image
from torch import Tensor

from image_patriot.mask.segmentation import segmentation_masks
from image_patriot.transform import as_pillow


def get_args() -> Namespace:
    parser: Final[ArgumentParser] = ArgumentParser("segment", description="Command line tool for segmenting images.")
    parser.add_argument("images", type=Path, nargs="+", help="Paths of image files to segment. Use file globs to pass multiple arguments.")
    parser.add_argument("--out", "-o", type=Path, required=True,
                        help="Directory output images will be saved to. Created if it does not already exist.")
    parser.add_argument("--category", "-c", type=int, nargs="+", required=True,
                        help="Categories of objects to keep in the segmentation mask. See the COCO image dataset for category names.")
    parser.add_argument("--threshold", "-t", type=float, default="0.5", help="Minimum confidence required to keep an object in the segmentation mask.")
    return parser.parse_args()


def main() -> None:
    args: Final[Namespace] = get_args()
    
    sorted_image_paths: Final[List[Path]] = sorted(args.images)
    images: Final[List[Image.Image]] = [Image.open(img) for img in sorted_image_paths]
    
    names: Final[List[str]] = [img.stem for img in sorted_image_paths]
    
    if not os.path.exists(args.out):
        os.mkdir(args.out)

    for image, name in zip(images, names):
        segments: Final[Dict[str, Tensor]] = segmentation_masks(image, args.threshold)
        print(segments)
        selected: Final[List[Tensor]] = [img for img, label in zip(segments['masks'], segments['labels']) if label in args.category]
        mask: Final[Tensor] = torch.sum(torch.stack(selected), dim=0).clamp(0, 1)
        
        as_pillow(mask).pop().save(args.out / f"{name}.png")
    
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
