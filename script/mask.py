#!/usr/bin/env python3
# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Script for getting a mask isolating faces.
See ```mask.py -h``` for details.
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

from image_patriot.mask.face import face_bounding_box_mask
from image_patriot.mask.saliency import SaliencyMapGenerator
from image_patriot.transform import as_pillow


def get_args() -> Namespace:
    parser: Final[ArgumentParser] = ArgumentParser(
        "mask", description="Command line tool for getting masks from images"
    )
    parser.add_argument(
        "images",
        type=Path,
        nargs="+",
        help="Paths of image files to isolate masks from. Use file globs to pass multiple images."
    )
    parser.add_argument(
        "--out",
        "-o",
        type=Path,
        required=True,
        help="Directory output images will be saved to. Created if it does not already exist."
    )
    parser.add_argument(
        "--type",
        "-t",
        type=str,
        required=True,
        choices=["face", "blur-integrated", "gradient", "integrated", "xrai"]
    )
    return parser.parse_args()


def generate_face() -> None:
    args: Final[Namespace] = get_args()
    sorted_image_paths: Final[List[Path]] = sorted(args.images)
    names: Final[List[str]] = [img.stem for img in sorted_image_paths]

    images: Final[List[Image.Image]] = [Image.open(img) for img in sorted_image_paths]
    masks: Final[List[Image.Image]] = as_pillow(torch.stack([face_bounding_box_mask(img) for img in images]))

    for mask, name in zip(masks, names):
        mask.save(args.out / f"{name}.png")


def generate_saliency() -> None:
    args: Final[Namespace] = get_args()

    sorted_image_paths: Final[List[Path]] = sorted(args.images)
    names: Final[List[str]] = [img.stem for img in sorted_image_paths]
    images: Final[List[Image.Image]] = [Image.open(img) for img in sorted_image_paths]

    generator: Final[SaliencyMapGenerator] = SaliencyMapGenerator()
    if args.type == "blur-integrated":  # TODO(Ezuharad): maybe these torch.stack() expressions should be bundled into as_X?
        for img, name in zip(images, names):
            pil_img = as_pillow(generator.blur_integrated(img, grayscale=False).unsqueeze(0))
            pil_img[0].save(args.out / f"{name}.png")
            print(f"saved {name}")
        masks: List[Image.Image] = as_pillow(torch.stack([generator.blur_integrated(img, grayscale=False).unsqueeze(0) for img in images]))
    elif args.type == "integrated":
        masks: List[Image.Image] = as_pillow(torch.stack([generator.integrated(img, grayscale=False) for img in images]))
    elif args.type == "gradient":
        masks: List[Image.Image] = as_pillow(torch.stack([generator.gradient(img, grayscale=False) for img in images]))
    else:  # elif args.type == "xrai":
        masks: List[Image.Image] = as_pillow(torch.stack([generator.xrai(img).unsqueeze(0) for img in images]))

    for mask, name in zip(masks, names):
        mask.save(args.out / f"{name}.png")


def main() -> None:
    args: Final[Namespace] = get_args()
    
    if not os.path.exists(args.out):
        os.mkdir(args.out)
    
    if args.type == "face":
        generate_face()
    else:
        generate_saliency()
        
    sorted_image_paths: Final[List[Path]] = sorted(args.images)
    names: Final[List[str]] = [img.stem for img in sorted_image_paths]

    n_images: Final[int] = len(args.images)
    data: Final[DataFrame] = DataFrame({
        "input image": sorted_image_paths,
        "output image": [args.out / f"{name}.png" for name in names],
        "mask type": [args.type] * n_images        
    })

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
