# 2024 Steven Chiacchira
from typing import Final, Iterable, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch
import torchvision.models as models
from diffusers import DiffusionPipeline, StableDiffusionImg2ImgPipeline
from numpy import array
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor

from lib.attack import latent_pgd
from lib.directories import (
    DATA_MASK_PATH,
    DATA_SALIENCY_MAP_PATH,
    DATA_X_ADV_PATH,
    DATA_X_PATH,
    DATA_Y_PATH,
)
from lib.mask import SaliencyMapGenerator, mask_from_percentile
from lib.plot import three_point_plane, three_point_plane_shape
from lib.utils import as_ndarray, as_pillow, as_tensor, square_crop


def run_mask_attack(
    x: NDArray, mask: NDArray, prompt: str
) -> Tuple[Image.Image, Image.Image]:
    X: Final[Tensor] = square_crop(torch.from_numpy(x), 512).to(
        "cuda", dtype=torch.float16
    )

    X_adv: Tensor = torch.from_numpy(
        pgd_single_diffuser(X, DIFFUSER, EPSILON, PGD_STEP, PGD_N_STEPS, mask)
    )

    Y_adv: Image.Image = diffuse_image(prompt, X_adv, DIFFUSER)
    X_adv: Image.Image = as_pillow(X_adv)

    return X_adv, Y_adv


def pgd_single_diffuser(
    image: Union[Image.Image, NDArray, Tensor],
    diffuser: DiffusionPipeline,
    eps: float,
    step_size: float,
    iters: int,
    mask: Union[Image.Image, NDArray, Tensor, None] = None,
    device: str = "cuda",
) -> array:
    with torch.autocast(device):
        _image = as_tensor(
            image, batched=True, device=device, dtype=torch.half
        )
        if mask is not None:
            _mask = as_tensor(mask, device=device, dtype=torch.half)
        return (
            latent_pgd(
                _image,
                model=diffuser.vae.encode,
                clamp_min=0,
                clamp_max=1,
                eps=eps,
                step_size=step_size,  # Set smaller than eps
                iters=iters,
                mask=_mask,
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
    DIFFUSER: Final[
        DiffusionPipeline
    ] = StableDiffusionImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        revision="fp16",
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to(
        "cuda"
    )

    IMAGE_CLASS: Final[int] = 236  # Canada Goose
    EPSILON: Final[float] = 0.06
    PGD_STEP: Final[float] = 0.01
    PGD_N_STEPS: Final[int] = 200

    PROMPT: Final[str] = "Dog in the rain ultrarealistic HD"
    x: Final[NDArray] = as_ndarray(Image.open(DATA_X_PATH / "doberman.png"))

    generator: SaliencyMapGenerator = SaliencyMapGenerator(
        models.resnet34(weights=models.ResNet34_Weights.DEFAULT).to(
            "cuda", dtype=torch.float64
        )
    )
    x_mask: NDArray = generator.blur_integrated(
        square_crop(torch.from_numpy(x), 244), IMAGE_CLASS, False
    )
    x_mask: Tensor = square_crop(torch.from_numpy(x_mask).unsqueeze(0), 512)

    tifffile.imwrite(
        DATA_SALIENCY_MAP_PATH / "doberman_blur_integrated.tiff",
        x_mask.numpy(),
    )

    for percentile in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        x_mask_percentile: Tensor = torch.from_numpy(
            mask_from_percentile(x_mask.clone().numpy(), percentile)
        ).to("cuda", dtype=torch.half)
        tifffile.imwrite(
            DATA_MASK_PATH
            / f"doberman_blur_integrated_{int(percentile * 100)}.tiff",
            x_mask.numpy(),
        )
        torch.manual_seed(SEED)

        x_adv, y_adv = run_mask_attack(x, x_mask_percentile, PROMPT)

        as_pillow(x_adv).save(
            DATA_X_ADV_PATH
            / f"dog-rain_percentile-{int(percentile * 100)}_eps-006.jpg"
        )
        as_pillow(y_adv).save(
            DATA_Y_PATH
            / f"dog-rain_percentile-{int(percentile * 100)}_eps-006.jpg"
        )
