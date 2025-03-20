#!/usr/bin/env python3
# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Script for diffusing images from one directory to another.
See ```diffuse.py -h``` for details.
"""

import sys

sys.stdout = sys.__stderr__

import importlib
import os
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Final, List

import torch
from diffusers import (
    DiffusionPipeline,
)
from pandas import DataFrame
from PIL import Image

from util.path import path_to_module_name
from util.transform import diffuse


def get_args() -> Namespace:
    parser: Final[ArgumentParser] = ArgumentParser(
        "diffuse", description="Command line tool for diffusing images"
    )

    parser.add_argument(
        "images",
        type=Path,
        nargs="+",
        help="Paths of image files to diffuse. Use file globs to pass multiple inputs.",
    )
    parser.add_argument(
        "--out",
        "-o",
        type=Path,
        required=True,
        help="Directory output images will be saved to. Created if it does not exist.",
    )
    parser.add_argument(
        "--model-file",
        "-c",
        type=Path,
        required=True,
        help="Path to a Python file containing a function `img_to_img_diffuser` which returns a DiffusionPipeline object. Used to diffuse images.",
    )
    parser.add_argument(
        "--prompt",
        "-p",
        type=str,
        required=True,
        help="Prompt to use for diffusion. `{}` can be used to substitute the file stem.",
    )
    parser.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=1,
        help="Batch size for diffusion. Defaults to 1.",
    )
    parser.add_argument(
        "--steps",
        "-s",
        type=int,
        default=100,
        help="Number of steps for diffusion. Defaults to 100.",
    )
    parser.add_argument(
        "--strength",
        "-r",
        type=float,
        default=0.5,
        help="Diffusion strength. Defaults to 0.5.",
    )
    parser.add_argument(
        "--guidance",
        "-g",
        type=float,
        default=7.5,
        help="Diffusion guidance. Defaults to 7.5.",
    )
    parser.add_argument(
        "--seed",
        "-e",
        type=int,
        default=None,
        help="Random seed for diffusion. Defaults to None, indicating a random seed.",
    )

    return parser.parse_args()


def main() -> None:
    args: Final[Namespace] = get_args()

    sorted_image_paths: Final[List[Path]] = sorted(args.images)
    images: List[Image.Image] = [Image.open(img) for img in sorted_image_paths]

    names: List[str] = [path.stem for path in sorted_image_paths]
    prompts: Final[List[str]] = [
        args.prompt.replace("{}", name) for name in names
    ]

    default_device: Final[torch.device] = torch.get_default_device()
    torch.set_default_device("cpu")
    diffuser: Final[DiffusionPipeline] = importlib.import_module(
        path_to_module_name(args.model_file)
    ).img_to_img_diffuser(default_device)
    torch.set_default_device(default_device)

    outputs: List[Image.Image] = diffuse(
        images,
        prompts,
        model=diffuser,  # type: ignore
        steps=args.steps,
        strength=args.strength,
        guidance=args.guidance,
        seed=args.seed,
        batch_size=args.batch_size,
    )

    if not os.path.exists(args.out):
        os.mkdir(args.out)
    for name, img in zip(names, outputs):
        img.save(args.out / f"{name}.png")

    n_images: Final[int] = len(args.images)
    data: Final[DataFrame] = DataFrame(
        {
            "input image": sorted_image_paths,
            "output image": [args.out / f"{name}.png" for name in names],
            "prompt": prompts,
            "steps": [args.steps] * n_images,
            "strength": [args.strength] * n_images,
            "guidance": [args.guidance] * n_images,
            "seed": [args.seed] * n_images,
            "batch size": [args.batch_size] * n_images,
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
