#!/usr/bin/env python3
# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Script for perturbing images.
See ```perturb.py -h``` for details.
"""

import sys

sys.stdout = sys.__stderr__

import importlib
import os
from argparse import ArgumentParser, Namespace
from pathlib import Path
from types import ModuleType
from typing import Final, List, Optional

import numpy as np
import torch
from art.attacks.attack import EvasionAttack
from art.attacks.evasion.auto_attack import AutoAttack
from art.attacks.evasion.carlini import CarliniL0Method
from art.attacks.evasion.deepfool import DeepFool
from art.attacks.evasion.fast_gradient import FastGradientMethod
from art.estimators.classification import PyTorchClassifier
from diffusers import DiffusionPipeline
from numpy.typing import NDArray
from pandas import DataFrame
from PIL import Image
from torch.nn import CrossEntropyLoss, Module

from image_patriot.attack import EncodedDist, pgd
from image_patriot.transform import as_ndarray, as_pillow
from util.path import path_to_module_name


def get_args() -> Namespace:
    parser: Final[ArgumentParser] = ArgumentParser(
        "perturb", description="Command line tool for perturbing images."
    )

    parser.add_argument(
        "images",
        type=Path,
        nargs="+",
        help="Paths of image files to perturb. Use file globs to pass multiple inputs.",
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
        help="Path to a Python file containing a function `img_to_img_diffuer` which returns a DiffusionPipeline object. Used to diffuse images.",
    )
    parser.add_argument(
        "--masks",
        "-k",
        type=Path,
        default=None,
        nargs="+",
        help="Paths of image masks to use for perturbation. Use file globs to pass multiple masks.",
    )
    parser.add_argument(
        "--objective",
        "-j",
        type=str,
        choices=[
            "untargeted",
            "photoguard",
            "carlinil0",
            "autoattack",
            "deepfool",
            "fgsm",
        ],
        default="photoguard",
        help="Objective function to use. See our publication, Photoguard, or ADR-ARES for more details. Defaults to `photoguard`.",
    )
    parser.add_argument(
        "--epsilon",
        "-e",
        type=float,
        default=0.01,
        help="Epsilon value to use for perturbation. Defaults to `0.01`.",
    )
    parser.add_argument(
        "--step-size",
        "-z",
        type=float,
        default=0.0015,
        help="Step size to use for PGD. Defaults to `0.0015`.",
    )
    parser.add_argument(
        "--steps",
        "-s",
        type=int,
        default=40,
        help="Number of steps to take during PGD. Defaults to 40.",
    )

    return parser.parse_args()


def main_classifier() -> None:
    args: Final[Namespace] = get_args()
    n_images: Final[int] = len(args.images)

    sorted_image_paths: Final[List[Path]] = sorted(args.images)
    images: List[Image.Image] = [Image.open(img) for img in sorted_image_paths]
    if args.masks is not None:
        sorted_masks_paths: Final[List[Path]] = sorted(args.masks)
        masks: Optional[List[Image.Image]] = [
            Image.open(img) for img in sorted_masks_paths
        ]
    else:
        masks = None

    imported: Final[ModuleType] = importlib.import_module(
        path_to_module_name(args.model_file)
    )
    if not hasattr(imported, "img_classifier"):
        print(f"File {args.model_file} has no function img_classifier")
        exit(1)

    classifier: Final[Module] = imported.img_classifier().to(
        torch.get_default_device()
    )
    if not isinstance(classifier, Module):
        print(
            f"File {args.model_file}.img_classifier returns type {type(classifier)} (expected torch.nn.Module)"
        )
        exit(1)

    img_size: Final[int] = images[0].size[0]
    estimator: Final[PyTorchClassifier] = PyTorchClassifier(
        classifier,
        input_shape=(3, img_size, img_size),
        loss=CrossEntropyLoss(),
        nb_classes=list(classifier.modules())[-1].out_features,
        clip_values=(0, 1),
    )

    if args.objective == "carlinil0":
        attack: EvasionAttack = CarliniL0Method(estimator)
    elif args.objective == "autoattack":
        attack: EvasionAttack = AutoAttack(
            estimator, args.step_size, args.epsilon
        )
    elif args.objective == "deepfool":
        attack: EvasionAttack = DeepFool(
            estimator, args.step_size, args.epsilon
        )
    elif args.objective == "fgsm":
        attack: EvasionAttack = FastGradientMethod(estimator, eps=args.epsilon)

    perturbed: NDArray = attack.generate(as_ndarray(images, dtype=np.float32))

    if masks is not None:
        masks_ndarray: Final[NDArray] = as_ndarray(masks)
        perturbed[masks_ndarray == 0] = as_ndarray(images)

    names: Final[List[str]] = [img.stem for img in sorted_image_paths]

    if not os.path.exists(args.out):
        os.mkdir(args.out)
    for name, img in zip(names, as_pillow(perturbed)):
        img.save(args.out / f"{name}.png")

    data: Final[DataFrame] = DataFrame(
        {
            "input image": sorted_image_paths,
            "output image": [args.out / f"{name}.png" for name in names],
            "objective": [args.objective] * n_images,
            "epsilon": [args.epsilon] * n_images,
            "step size": [args.step_size] * n_images,
            "steps": [args.steps] * n_images,
        }
    )

    sys.stdout = sys.__stdout__
    data.to_csv(sys.stdout, sep="\t", index=False)
    sys.stdout.flush()  # type: ignore
    sys.stdout = sys.__stderr__


def main_diffuser() -> None:
    args: Final[Namespace] = get_args()
    n_images: Final[int] = len(args.images)

    sorted_image_paths: Final[List[Path]] = sorted(args.images)
    images: List[Image.Image] = [Image.open(img) for img in sorted_image_paths]

    if args.masks is not None:
        sorted_masks_paths: Final[List[Path]] = sorted(args.masks)
        masks: Optional[List[Image.Image]] = [
            Image.open(img) for img in sorted_masks_paths
        ]
    else:
        masks = None

    imported: Final[ModuleType] = importlib.import_module(
        path_to_module_name(args.model_file)
    )
    if not hasattr(imported, "img_to_img_diffuser"):
        print(f"File {args.model_file} has no function img_to_img_diffuser")
        exit(1)

    default_device: Final[torch.device] = torch.get_default_device()
    torch.set_default_device("cpu")
    diffuser: Final[DiffusionPipeline] = importlib.import_module(
        path_to_module_name(args.model_file)
    ).img_to_img_diffuser(default_device)
    torch.set_default_device(default_device)

    if not isinstance(diffuser, DiffusionPipeline):
        print(
            f"Function {args.model_file}.img_to_img_diffuser returns type {type(diffuser)} (expected DiffusionPipeline)"
        )

    if args.objective == "photoguard":
        perturbed: List[Image.Image] = as_pillow(
            pgd(
                images,
                EncodedDist(diffuser),
                eps=args.epsilon,
                step_size=args.step_size,
                iters=args.steps,
                mask=masks,
            )
        )
    elif args.objective == "untargeted":
        perturbed: List[Image.Image] = as_pillow(
            pgd(
                images,
                EncodedDist(diffuser, images),
                eps=args.epsilon,
                step_size=args.step_size,
                iters=args.steps,
                mask=masks,
                minimize=False,
            )
        )

    names: Final[List[str]] = [img.stem for img in sorted_image_paths]

    if not os.path.exists(args.out):
        os.mkdir(args.out)
    for name, img in zip(names, perturbed):
        img.save(args.out / f"{name}.png")

    data: Final[DataFrame] = DataFrame(
        {
            "input image": sorted_image_paths,
            "output image": [args.out / f"{name}.png" for name in names],
            "objective": [args.objective] * n_images,
            "epsilon": [args.epsilon] * n_images,
            "step size": [args.step_size] * n_images,
            "steps": [args.steps] * n_images,
        }
    )

    sys.stdout = sys.__stdout__
    data.to_csv(sys.stdout, sep="\t", index=False)
    sys.stdout.flush()  # type: ignore
    sys.stdout = sys.__stderr__


if __name__ == "__main__":
    torch.set_default_device("cuda" if torch.cuda.is_available() else "cpu")

    args: Final[Namespace] = get_args()

    n_images: Final[int] = len(args.images)
    if args.masks is not None and len(args.masks) != n_images:
        print(
            f"Received different number of images ({n_images}) and masks ({len(args.masks)})"
        )
        exit(1)

    if not os.path.exists(args.model_file):
        print(f"File {args.model_file} does not exist.")
        exit(1)
    try:
        importlib.import_module(path_to_module_name(args.model_file))
    except ImportError:
        print(
            f"Module{path_to_module_name(args.model_file)} could not be imported"
        )

    if args.objective in {"photoguard", "untargeted"}:
        main_diffuser()
    else:
        main_classifier()
else:
    raise ImportError("This file cannot be imported")

sys.stdout = sys.__stdout__
