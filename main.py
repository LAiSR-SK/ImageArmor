# 2024 Steven Chiacchira
from itertools import product
from typing import Final, Iterable

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from diffusers import DiffusionPipeline, StableDiffusionImg2ImgPipeline
from numpy import array
from PIL import Image
from torch import Tensor
from torch.nn import Module

from lib.attack import latent_pgd
from lib.directories import DATA_X_ADV_PATH, DATA_X_PATH
from lib.MaskGenerator import MaskGenerator
from lib.plot import three_point_plane, three_point_plane_shape
from lib.utils import crop_tensor, pillow_to_array


def main() -> None:
    X: Final[Tensor] = torch.from_numpy(
        pillow_to_array(Image.open(DATA_X_PATH / "dog.png"))
    )
    X_small: Final[Tensor] = crop_tensor(X, 244)

    generator: MaskGenerator = MaskGenerator(
        models.resnet34(weights=models.ResNet34_Weights.DEFAULT).to(
            "cuda", dtype=torch.float64
        )
    )

    (mask, _) = generator.grad(X_small, 145, 0.90, True)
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
                step_size=0.3,  # Set smaller than eps
                iters=50,
                mask=mask,
            )
            .squeeze(0)
            .detach()
            .to("cpu")
        )
        SEED: Final[int] = 12
        STRENGTH: Final[float] = 0.5
        GUIDANCE: Final[float] = 7.5
        NUM_STEPS: Final[int] = 200
        PROMPT: Final[str] = "Dog in the rain 4k ultrarealistic HD"
        transforms.ToPILImage()(X_adv).show()
        torch.manual_seed(SEED)
        Y_adv: Image.Image = pipe_img2img(
            prompt=PROMPT,
            image=X_adv.to("cuda").unsqueeze(0),
            strength=STRENGTH,
            guidance_scale=GUIDANCE,
            num_inference_steps=NUM_STEPS,
        ).images[0]
        Y_adv.show()


if __name__ == "__main__":
    x_1 = pillow_to_array(Image.open(DATA_X_PATH / "Penguin_512.jpg"))
    x_2 = pillow_to_array(Image.open(DATA_X_ADV_PATH / "Penguin_0.jpg"))
    x_3 = pillow_to_array(Image.open(DATA_X_ADV_PATH / "Penguin_75_XRAI.jpg"))

    plane: Iterable[array] = three_point_plane(x_1, x_2, x_3, 1, 2)
    losses: array = np.zeros(
        np.prod(three_point_plane_shape(x_1, x_2, x_3, 1, 2))
    )

    with torch.autocast("cuda"):
        pipe_img2img = StableDiffusionImg2ImgPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            revision="fp16",
            torch_dtype=torch.float16,
            safety_checker=None,
        )
        pipe_img2img: DiffusionPipeline = pipe_img2img.to("cuda")

        for i, point in enumerate(plane):
            point: Tensor = torch.from_numpy(point)
            point = point.to("cuda", dtype=torch.float16)
            point = point.unsqueeze(0)

            loss: float = (
                (pipe_img2img.vae.encode(point).latent_dist.mean)
                .norm()
                .detach()
                .cpu()
            )
            losses[i] = loss.numpy()

    losses: array = np.reshape(
        losses, three_point_plane_shape(x_1, x_2, x_3, 1, 2)
    )
    plt.imshow(losses)
    plt.show()
