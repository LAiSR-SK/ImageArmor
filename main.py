# 2024 Steven Chiacchira
import math
from typing import Final, Iterable, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from diffusers import DiffusionPipeline, StableDiffusionImg2ImgPipeline
from numpy import array
from PIL import Image
from torch import Tensor

from lib.attack import latent_pgd
from lib.directories import DATA_X_ADV_PATH, DATA_X_PATH
from lib.plot import three_point_plane, three_point_plane_shape
from lib.SaliencyMaskGenerator import SaliencyMaskGenerator
from lib.utils import crop_tensor, pillow_to_array


def main() -> None:
    X: Final[Tensor] = torch.from_numpy(
        pillow_to_array(Image.open(DATA_X_PATH / "dog.png"))
    )
    X_small: Final[Tensor] = crop_tensor(X, 244)

    generator: SaliencyMaskGenerator = SaliencyMaskGenerator(
        models.resnet34(weights=models.ResNet34_Weights.DEFAULT).to(
            "cuda", dtype=torch.float64
        )
    )

    (mask, _) = generator.blur_integrated(X_small, 145, 0, True)

    mask = np.expand_dims(mask, 0)

    mask: Final[Tensor] = crop_tensor(torch.from_numpy(mask), 512)

    transforms.ToPILImage()(mask).show()

    # mask: Final[Tensor] = torch.from_numpy(random_mask((512, 512), 0.75)).to('cuda', dtype=torch.float16)

    X_large: Final[Tensor] = crop_tensor(X, 512).to(
        "cuda", dtype=torch.float16
    )

    pipe_img2img = StableDiffusionImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        revision="fp16",
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to("cuda")

    X_adv: array = torch.from_numpy(
        pgd_single_diffuser(X_large, pipe_img2img, 0.06, 0.02, 200, mask)
    )

    Y: Image.Image = diffuse_image(
        "Dog in the rain 4k ultrarealistic HD", X_large, pipe_img2img
    )
    Y_adv: Image.Image = diffuse_image(
        "Dog in the rain 4k ultrarealistic HD", X_adv, pipe_img2img
    )

    mask = transforms.ToPILImage()(mask)
    X_large = transforms.ToPILImage()(X_large)
    X_adv = transforms.ToPILImage()(X_adv)

    X_large.show()
    X_adv.show()
    Y.show()
    Y_adv.show()
    exit()

    # X_large.save(DATA_X_PATH / "corgi_512.jpg")
    X_adv.save(DATA_X_ADV_PATH / "corgi_75_rand.jpg")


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


if __name__ == "__main__":
    # main()
    # exit()
    x_1 = pillow_to_array(Image.open(DATA_X_PATH / "corgi_512.jpg"))
    x_2 = pillow_to_array(Image.open(DATA_X_ADV_PATH / "corgi_75_rand.jpg"))
    x_3 = pillow_to_array(Image.open(DATA_X_ADV_PATH / "corgi_75_grad.jpg"))

    plane: Iterable[array] = three_point_plane(x_1, x_2, x_3, 1, 5)
    losses: array = np.zeros(
        np.prod(three_point_plane_shape(x_1, x_2, x_3, 1, 5))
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
        losses, three_point_plane_shape(x_1, x_2, x_3, 1, 5)
    )
    plt.imshow(losses)
    plt.show()
