# 2024 Steven Chiacchira
import math
from pathlib import Path
from typing import Final, Iterable, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from diffusers import DiffusionPipeline, StableDiffusionImg2ImgPipeline
from numpy import array
from numpy.typing import NDArray
from PIL import Image
from tifffile import imread
from torch import Tensor
from torch.nn import Module

from lib.attack import latent_pgd
from lib.directories import (
    DATA_MASK_PATH,
    DATA_X_ADV_PATH,
    DATA_X_PATH,
    DATA_Y_PATH,
)
from lib.plot import three_point_plane, three_point_plane_shape
from lib.SaliencyMaskGenerator import SaliencyMaskGenerator
from lib.utils import array_to_pillow, crop_tensor, pillow_to_array


def run_mask_attack(
    x: NDArray, y: int, prompt: str, percentile: float
) -> Tuple[Image.Image, Image.Image]:
    X: Final[Tensor] = torch.from_numpy(x)

    # 1: find mask
    X_small: Final[Tensor] = crop_tensor(X, 244)
    generator: SaliencyMaskGenerator = SaliencyMaskGenerator(CLASSIFIER)

    mask: NDArray = generator.blur_integrated(X_small, y, percentile, False)
    mask = np.expand_dims(mask, 0)
    mask: Tensor = crop_tensor(torch.from_numpy(mask), 512).to(
        "cuda", dtype=torch.float16
    )

    # 2: find perturbation
    X_large: Final[Tensor] = crop_tensor(X, 512).to(
        "cuda", dtype=torch.float16
    )

    X_adv: array = torch.from_numpy(
        pgd_single_diffuser(
            X_large, DIFFUSER, EPSILON, PGD_STEP, PGD_N_STEPS, mask
        )
    )

    # 3: diffuse
    Y_adv: Image.Image = diffuse_image(prompt, X_large, DIFFUSER)

    Y_adv: NDArray = pillow_to_array(Y_adv)
    return X_adv, Y_adv


def random_mask(shape: Tuple[int, int], percentile: float) -> array:
    mask: array = np.ones(shape)
    n_elements: Final[int] = np.prod(shape)
    n_changed: Final[int] = math.ceil(mask.size * percentile)

    mask.ravel()[
        np.random.choice(np.arange(n_elements), n_changed, replace=False)
    ] = 0

    return mask


def pgd_single_diffuser(
    image: Tensor,
    diffuser: DiffusionPipeline,
    eps: float,
    step_size: float,
    iters: int,
    mask: Optional[Tensor] = None,
    device: str = "cuda",
) -> array:
    with torch.autocast(device):
        return (
            latent_pgd(
                image.clone().to("cuda").unsqueeze(0),
                model=diffuser.vae.encode,
                clamp_min=0,
                clamp_max=1,
                eps=eps,
                step_size=step_size,  # Set smaller than eps
                iters=iters,
                mask=mask,
            )
            .squeeze(0)
            .detach()
            .to("cpu")
            .numpy()
        )


def diffuse_image(
    prompt: str,
    image: Tensor,
    diffuser: DiffusionPipeline,
    n_steps: int = 200,
    guidance: float = 7.5,
    strength: float = 0.5,
    device: str = "cuda",
) -> Image.Image:
    with torch.autocast(device):
        return diffuser(
            prompt=prompt,
            image=image.to(device).unsqueeze(0),
            strength=strength,
            guidance_scale=guidance,
            num_inference_steps=n_steps,
        ).images[0]


def plot_three_points(
    x_1: NDArray,
    x_2: NDArray,
    x_3: NDArray,
    step_size: float,
    padding_size: float,
) -> None:
    plane: Iterable[array] = three_point_plane(
        x_1, x_2, x_3, step_size, padding_size
    )
    losses: array = np.zeros(
        np.prod(
            three_point_plane_shape(x_1, x_2, x_3, step_size, padding_size)
        )
    )

    with torch.autocast("cuda"):
        pipe_img2img: DiffusionPipeline = (
            StableDiffusionImg2ImgPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                revision="fp16",
                torch_dtype=torch.float16,
                safety_checker=None,
            ).to("cuda")
        )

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
        losses, three_point_plane_shape(x_1, x_2, x_3, 1, 5)
    )
    plt.imshow(losses)
    plt.show()


if __name__ == "__main__":
    SEED: Final[int] = 42
    CLASSIFIER: Final[Module] = models.resnet34(
        weights=models.ResNet34_Weights.DEFAULT
    ).to("cuda", dtype=torch.float64)

    DIFFUSER: Final[DiffusionPipeline] = (
        StableDiffusionImg2ImgPipeline.from_pretrained(
            "stabilityai/stable-diffusion-2-1",
            revision="fp16",
            torch_dtype=torch.float16,
            safety_checker=None,
        ).to("cuda")
    )

    EPSILON: Final[float] = 0.06
    PGD_STEP: Final[float] = 0.01
    PGD_N_STEPS: Final[int] = 200

    PROMPT: Final[str] = "Canada goose breathing fire 4k ultrarealistic HD"
    x: Final[NDArray] = pillow_to_array(
        Image.open(DATA_X_PATH / "canada_goose.jpg")
    )

    from glob import iglob

    for path in iglob(str(DATA_X_ADV_PATH) + "/*"):
        torch.manual_seed(SEED)

        path = Path(path)
        img = Image.open(path)
        arr = pillow_to_array(img)
        Y = diffuse_image(PROMPT, torch.from_numpy(arr), DIFFUSER)
        Y.save(DATA_Y_PATH / f"{path.stem}.jpg")

    # for percentile in [0, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0]:
    #     torch.manual_seed(SEED)
    #     x_adv, y_adv = run_mask_attack(
    #         x,
    #         99,
    #         "Canada goose breathing fire 4k ultrarealistic HD",
    #         percentile,
    #     )

    #     array_to_pillow(x_adv).save(
    #         DATA_X_ADV_PATH
    #         / f"canada_goose-fire_percentile-{int(percentile * 100)}_eps-006.jpg"
    #     )
    #     array_to_pillow(y_adv).save(
    #         DATA_Y_PATH
    #         / f"canada_goose-fire_percentile-{int(percentile * 100)}_eps-006.jpg"
    #     )
