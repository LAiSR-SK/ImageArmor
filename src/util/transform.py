# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Utilities for transforming images."""

from typing import Final, List, Optional, Union

import torch
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image
from torch import Tensor

from image_patriot.transform import as_pillow, as_tensor, square_crop
from image_patriot.typing import ImageSeriesLike


def diffuse(
    images: ImageSeriesLike,
    prompts: Union[List[str], str],
    model: StableDiffusionImg2ImgPipeline,
    steps: int = 100,
    strength: float = 0.5,
    guidance: float = 7.5,
    seed: Optional[int] = None,
) -> List[Image.Image]:
    _images: Final[List[Image.Image]] = as_pillow(images)
    if seed is not None:
        torch.manual_seed(seed)

    if isinstance(prompts, str):
        _prompts: List[str] = [prompts] * len(_images)
    else:
        _prompts: List[str] = prompts

    with torch.autocast("cuda"):
        return as_pillow(
            model(
                _prompts,
                _images,
                strength=strength,
                guidance_scale=guidance,
                num_inference_steps=steps,
            )[0]
        )


def square_crop_images(
    images: ImageSeriesLike, size: int
) -> List[Image.Image]:
    """Crops every image in `images` to `size x size`.

    :param images: a list of images to crop. Can be a torch Tensor, NDArray, or List of Pillow images.
    :param size: the size to crop the images to.

    :returns: a list of cropped images.
    """
    return [as_pillow(square_crop(as_tensor(img), size))[0] for img in images]
