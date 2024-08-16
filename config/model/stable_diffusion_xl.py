# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
from typing import Final

import torch
from diffusers import (
    AutoencoderKL,
    DiffusionPipeline,
    StableDiffusionXLImg2ImgPipeline,
)

from image_patriot.typing import DeviceLike


def img_to_img_diffuser(device: DeviceLike = "cpu") -> DiffusionPipeline:
    """Returns the StableDiffusionXLImg2Img diffuser with a patched autoencoder

    :param device: the device to put the diffuser on. Defaults to `cpu`.

    :returns: the StableDiffusionXLImg2Img diffuser with a patched autoencoder.
    """
    vae: Final[AutoencoderKL] = AutoencoderKL.from_pretrained(  # type: ignore
        "madebyollin/sdxl-vae-fp16-fix",
        torch_dtype=torch.float16,
    )
    diffuser: Final[DiffusionPipeline] = (
        StableDiffusionXLImg2ImgPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-refiner-1.0",
            variant="fp16",
            torch_dtype=torch.float16,
            vae=vae,
        ).to(device)
    )
    return diffuser
