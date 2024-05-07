# 2024 Steven Chiacchira
from typing import Final

import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image
from torch import Tensor
from torch.nn import Module

from lib.attack import latent_pgd
from lib.directories import DATA_X_PATH
from lib.MaskGenerator import MaskGenerator
from lib.utils import array_to_pillow, crop_tensor, pillow_to_array


def main() -> None:
    X: Final[Tensor] = torch.from_numpy(
        pillow_to_array(Image.open(DATA_X_PATH / "penguin.jpg"))
    )
    X_small: Final[Tensor] = crop_tensor(X, 244)

    generator: MaskGenerator = MaskGenerator(
        models.resnet34(weights=models.ResNet34_Weights.DEFAULT).to(
            "cuda", dtype=torch.float64
        )
    )

    (mask, _) = generator.integrated(X_small, 145, 0.75, False)
    mask = np.expand_dims(mask, 0)

    mask: Final[Tensor] = crop_tensor(torch.from_numpy(mask), 512)

    X_large: Final[Tensor] = crop_tensor(X, 512)

    with torch.autocast("cuda"):
        X_large = X_large.to("cuda", dtype=torch.float16)
        mask = mask.to("cuda", dtype=torch.float16)

        pipe_img2img = StableDiffusionImg2ImgPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            revision="fp16",
            torch_dtype=torch.float16,
            safety_checker=None,
        )
        pipe_img2img = pipe_img2img.to("cuda")

        X_adv: Final[Tensor] = (
            latent_pgd(
                X_large.clone().to("cuda").unsqueeze(0),
                model=pipe_img2img.vae.encode,
                clamp_min=-1,
                clamp_max=1,
                eps=0.06,
                step_size=0.02,  # Set smaller than eps
                iters=50,
                mask=mask,
            )
            .squeeze(0)
            .detach()
            .to("cpu")
        )

        transforms.ToPILImage()(X_adv).show()


if __name__ == "__main__":
    main()
