# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Utilities for transforming images."""

from math import ceil
from typing import Final, List, Optional, Union

import torch
from diffusers import (
    StableDiffusionImg2ImgPipeline,
    StableDiffusionXLImg2ImgPipeline,
)
from PIL import Image

from image_patriot.transform import as_pillow, as_tensor, square_crop
from image_patriot.typing import ImageSeriesLike


def diffuse(
    images: ImageSeriesLike,
    prompts: Union[List[str], str],
    model: StableDiffusionXLImg2ImgPipeline,  # DEV: change
    steps: int = 100,
    strength: float = 0.5,
    guidance: float = 7.5,
    seed: Optional[int] = None,
    batch_size: int = 8,
    negative_prompts: Union[List[str], str] = "poor quality",
) -> List[Image.Image]:
    """Diffuses all images in `images` with prompts in `prompts`.

    :param images: A series of images to diffuse. Can be a List of Pillow images, torch Tensor, or NDArray.
    :param prompts: either a single string or a list of strings to be used as prompts. If `prompts` is a single string it will be used for all `images`.
    :param model: the Stable Diffusion model to be used for image generation.
    :param steps: the number of steps for diffusion.
    :param strength: the strength of diffusion.
    :param guidance: the guidance of diffusion.
    :param seed: the seed to use. If `None` a random seed will be used.
    :param batch_size: the number of samples to generate at once.
    """
    _images: Final[List[Image.Image]] = as_pillow(images)
    if seed is not None:
        torch.manual_seed(seed)

    if isinstance(prompts, str):
        _prompts: List[str] = [prompts] * len(_images)
    else:
        _prompts: List[str] = prompts

    if isinstance(negative_prompts, str):
        _negative_prompts: List[str] = [negative_prompts] * len(_images)
    else:
        _negative_prompts: List[str] = negative_prompts

    result: List[Image.Image] = []

    with torch.autocast("cuda"):
        for batch_idx in range(ceil(len(_prompts) / batch_size)):
            first: Final[int] = batch_idx * batch_size
            last: Final[int] = min(first + batch_size, len(_prompts))
            result.extend(
                as_pillow(
                    model(  # type: ignore
                        _prompts[first:last],
                        _images[first:last],
                        strength=strength,  # DEV: REMOVE
                        guidance_scale=guidance,
                        num_inference_steps=steps,
                        negative_prompt=_negative_prompts[first:last],
                    )[0]
                )
            )

    return result


def square_crop_images(
    images: ImageSeriesLike, size: int
) -> List[Image.Image]:
    """Crops every image in `images` to `size x size`.

    :param images: a list of images to crop. Can be a torch Tensor, NDArray, or List of Pillow images.
    :param size: the size to crop the images to.

    :returns: a list of cropped images.
    """
    return [as_pillow(square_crop(as_tensor(img), size))[0] for img in images]
