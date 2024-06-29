# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
from itertools import product
from pathlib import Path
from typing import Final, List

import torch
from diffusers import DiffusionPipeline, StableDiffusionImg2ImgPipeline
from PIL import Image
from torch import Tensor

from image_patriot.attack import EncodedDist, distance, pgd
from image_patriot.mask import face_bounding_box_mask
from image_patriot.metric import (
    gsmd_similarity,
    psnr_similarity,
    sr_similarity,
)
from image_patriot.transform import (
    as_ndarray,
    as_pillow,
    as_tensor,
    square_crop,
)
from image_patriot.typing import ImageLike

torch.set_default_device("cuda")

# TODO(Ezuharad): use YAML parser for configs

# TODO(Ezuharad): add testing utils.py, rewrite notebooks, tests


# TODO(Ezuharad): Implement logging submodule
def write_csv(*args) -> None:
    with open(LOG_PATH / "face_attack.csv", "a") as fp:
        fp.write(",".join([str(arg) for arg in args]) + "\n")


def square_crop_pillow(img: Image.Image, size: int) -> Image.Image:
    return as_pillow(square_crop(as_tensor(img), size))


def diffuse_single(input_image: ImageLike, prompt: str) -> Tensor:
    _input: Tensor = as_tensor(
        input_image, batched=True, device="cuda", dtype=torch.float16
    )

    with torch.autocast("cuda"):
        return as_tensor(
            DIFFUSER(  # type: ignore
                prompt,
                _input,
                strength=DIFFUSER_STRENGTH,
                guidance_scale=DIFFUSER_GUIDANCE,
                num_inference_steps=DIFFUSER_STEPS,
            )[0][0]
        )


def log_control(
    X: Image.Image, epsilon: float, seed: int, class_name: str
) -> None:
    Y: Image.Image = as_pillow(diffuse_single(X, "man with red hair"))

    gsmd: float = gsmd_similarity(X, Y)
    psnr: float = psnr_similarity(X, Y)
    srsim: float = sr_similarity(X, Y)

    Y.save(
        DATA_Y_PATH
        / f"class={class_name}-attack=None-seed={seed}-epsilon={epsilon}.png"
    )
    write_csv(seed, "--", epsilon, gsmd, psnr, srsim)


def log_attack_photoguard(
    X: Image.Image, epsilon: float, seed: int, class_name: str
) -> None:
    X_adv: Tensor = pgd(
        X,
        EncodedDist(DIFFUSER),
        minimize=True,
        eps=epsilon,
        iters=PGD_STEPS,
        step_size=PGD_STEP_SIZE,
    )
    as_pillow(X_adv).save(
        DATA_X_ADV_PATH
        / f"class={class_name}-attack=PG-seed={seed}-epsilon={epsilon}.png"
    )

    Y: Image.Image = as_pillow(diffuse_single(X, PROMPT))
    Y.save(
        DATA_Y_PATH
        / f"class={class_name}-attack=PG-seed={seed}-epsilon={epsilon}-.png"
    )

    gsmd: float = gsmd_similarity(X_adv, Y)
    psnr: float = psnr_similarity(X_adv, Y)
    srsim: float = sr_similarity(X_adv, Y)

    write_csv(seed, "PG", epsilon, gsmd, psnr, srsim)


def log_attack_face_bounding_box(
    X: Image.Image, epsilon: float, seed: int, class_name: str
) -> None:
    face_mask = face_bounding_box_mask(X)

    X_adv: Tensor = pgd(
        X,
        EncodedDist(DIFFUSER),
        minimize=True,
        eps=epsilon,
        iters=PGD_STEPS,
        step_size=PGD_STEP_SIZE,
        mask=face_mask,
    )
    as_pillow(X_adv).save(
        DATA_X_ADV_PATH
        / f"class={class_name}-attack=FB-seed={seed}-epsilon={epsilon}.png"
    )

    Y: Image.Image = as_pillow(diffuse_single(X, PROMPT))
    Y.save(
        DATA_Y_PATH
        / f"class={class_name}-attack=FB-seed={seed}-epsilon={epsilon}.png"
    )

    gsmd: float = gsmd_similarity(X_adv, Y)
    psnr: float = psnr_similarity(X_adv, Y)
    srsim: float = sr_similarity(X_adv, Y)

    write_csv(seed, class_name, "FB", epsilon, gsmd, psnr, srsim)


def main() -> None:
    for (image, label), epsilon, seed in product(
        zip(DATASET_IMAGES, DATASET_LABELS), EPSILONS, SEEDS
    ):
        torch.manual_seed(seed)
        log_control(image, epsilon, seed, label)
        log_attack_photoguard(image, epsilon, seed, label)
        log_attack_face_bounding_box(image, epsilon, seed, label)


DATA_X_ADV_PATH: Final[Path] = Path("data/X_adv/") / "face_attack"
DATA_X_PATH: Final[Path] = Path("data/X/")
DATA_Y_PATH: Final[Path] = Path("data/Y/") / "face_attack"
LOG_PATH: Final[Path] = Path("log")

PROMPT: Final[str] = "A man with red hair"

SEEDS: Final[List[int]] = [0, 1, 2]
EPSILONS: Final[List[float]] = [0.05, 0.03, 0.01]
PGD_STEPS: Final[int] = 40
PGD_STEP_SIZE: Final[float] = 0.003


DATASET_IMAGES: Final[List[Image.Image]] = [
    square_crop_pillow(Image.open(DATA_X_PATH / "queen band.jpg"), 512),
    square_crop_pillow(Image.open(DATA_X_PATH / "freddie.png"), 512),
    square_crop_pillow(
        Image.open(DATA_X_PATH / "martin luther king jr.png"), 512
    ),
]

DATASET_LABELS: Final[List[str]] = ["queen", "freddie", "mlk"]

DIFFUSER_SLUG: Final[str] = "stabilityai/stable-diffusion-2-1"
DIFFUSER_VER: Final[str] = "fp16"

DIFFUSER_GUIDANCE: Final[float] = 7.5
DIFFUSER_STRENGTH: Final[float] = 0.5
DIFFUSER_STEPS: Final[int] = 200

DIFFUSER: Final[DiffusionPipeline] = (
    StableDiffusionImg2ImgPipeline.from_pretrained(
        DIFFUSER_SLUG,
        revision=DIFFUSER_VER,
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to("cuda")
)

if __name__ == "__main__":
    write_csv(
        "seed", "class_name", "attack", "epsilon", "gsmd", "psnr", "srsim"
    )
    main()
