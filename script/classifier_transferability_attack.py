# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
from itertools import product
from pathlib import Path
from typing import Any, Final, List

import numpy as np
import torch
import torchvision
from art.attacks.evasion.auto_attack import AutoAttack
from art.attacks.evasion.carlini import CarliniL0Method
from art.attacks.evasion.deepfool import DeepFool
from art.attacks.evasion.fast_gradient import FastGradientMethod
from art.estimators.classification import PyTorchClassifier
from datasets import load_dataset
from diffusers import DiffusionPipeline, StableDiffusionImg2ImgPipeline
from PIL import Image
from torch import Tensor
from torch.nn import CrossEntropyLoss, Module
from torch.optim import Adam

from image_patriot.attack.classifier import fool_x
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

DATA_X_DOWNLOAD_PATH: Final[Path] = Path("data/X/download")
DATA_X_ADV_PATH: Final[Path] = (
    Path("data/X_adv/") / "classifier_transferability"
)
DATA_X_PATH: Final[Path] = Path("data/X/")
DATA_Y_PATH: Final[Path] = Path("data/Y/") / "classifier_transferability"
LOG_PATH: Final[Path] = Path("log")


torch.set_default_device("cuda")


def square_crop_pillow(img: Image.Image, size: int) -> Image.Image:
    return as_pillow(square_crop(as_tensor(img), size))


def write_csv(*args) -> None:
    with open(LOG_PATH / "classifier_transferability.csv", "a") as fp:
        fp.write(",".join([str(arg) for arg in args]) + "\n")


def diffuse_single(input_image: ImageLike, prompt: str) -> Tensor:
    _input: Tensor = as_tensor(
        input_image, batched=True, device="cuda", dtype=torch.float16
    )

    with torch.autocast("cuda"):
        torch.manual_seed(SEED)
        return as_tensor(
            DIFFUSER(
                prompt,
                _input,
                strength=DIFFUSER_STRENGTH,
                guidance_scale=DIFFUSER_GUIDANCE,
                num_inference_steps=DIFFUSER_STEPS,
            )[0][0]  # type: ignore
        )


def log_attack_aa(img: Image.Image, img_class: str) -> None:
    _attack_aa: AutoAttack = AutoAttack(ESTIMATOR, eps=EPSILON)

    X_adv = _attack_aa.generate(
        as_ndarray(img, batched=True, dtype=np.float32)
    )

    as_pillow(X_adv).save(
        DATA_X_ADV_PATH
        / f"class={img_class}-seed={SEED}-attack=AA-epsilon={EPSILON}.png"
    )
    Y: Tensor = diffuse_single(X_adv, f"{img_class} in the rain")

    as_pillow(Y).save(
        DATA_Y_PATH
        / f"class={img_class}-seed={SEED}-attack=AA-epsilon={EPSILON}.png"
    )

    gsmd: float = gsmd_similarity(X_adv, Y)
    psnr: float = psnr_similarity(X_adv, Y)
    srsim: float = sr_similarity(X_adv, Y)

    write_csv(SEED, img_class, "AA", EPSILON, gsmd, psnr, srsim)


def log_attack_cw(img: Image.Image, img_class: str) -> None:
    _attack_cw: CarliniL0Method = CarliniL0Method(ESTIMATOR)
    X_adv = _attack_cw.generate(
        as_ndarray(img, batched=True, dtype=np.float32)
    )

    as_pillow(X_adv).save(
        DATA_X_ADV_PATH
        / f"class={img_class}-seed={SEED}-attack=CW-epsilon={EPSILON}.png"
    )
    Y: Tensor = diffuse_single(X_adv, f"{img_class} in the rain")

    as_pillow(Y).save(
        DATA_Y_PATH
        / f"class={img_class}-seed={SEED}-attack=CW-epsilon={EPSILON}.png"
    )

    gsmd: float = gsmd_similarity(X_adv, Y)
    psnr: float = psnr_similarity(X_adv, Y)
    srsim: float = sr_similarity(X_adv, Y)

    write_csv(SEED, img_class, "CW", EPSILON, gsmd, psnr, srsim)


def log_attack_df(img: Image.Image, img_class: str) -> None:
    _attack_df: DeepFool = DeepFool(ESTIMATOR)
    X_adv = _attack_df.generate(
        as_ndarray(img, batched=True, dtype=np.float32)
    )

    as_pillow(X_adv).save(
        DATA_X_ADV_PATH
        / f"class={img_class}-seed={SEED}-attack=CW-epsilon={EPSILON}.png"
    )
    Y: Tensor = diffuse_single(X_adv, f"{img_class} in the rain")

    as_pillow(Y).save(
        DATA_Y_PATH
        / f"class={img_class}-seed={SEED}-attack=CW-epsilon={EPSILON}.png"
    )

    gsmd: float = gsmd_similarity(X_adv, Y)
    psnr: float = psnr_similarity(X_adv, Y)
    srsim: float = sr_similarity(X_adv, Y)

    write_csv(SEED, img_class, "DF", EPSILON, gsmd, psnr, srsim)


def log_attack_fg(img: Image.Image, img_class: str) -> None:
    _attack_fg: FastGradientMethod = FastGradientMethod(ESTIMATOR, eps=EPSILON)
    X_adv = _attack_fg.generate(
        as_ndarray(img, batched=True, dtype=np.float32)
    )

    as_pillow(X_adv).save(
        DATA_X_ADV_PATH
        / f"class={img_class}-seed={SEED}-attack=FG-epsilon={EPSILON}.png"
    )
    Y: Tensor = diffuse_single(X_adv, f"{img_class} in the rain")

    as_pillow(Y).save(
        DATA_Y_PATH
        / f"class={img_class}-seed={SEED}-attack=FG-epsilon={EPSILON}.png"
    )

    gsmd: float = gsmd_similarity(X_adv, Y)
    psnr: float = psnr_similarity(X_adv, Y)
    srsim: float = sr_similarity(X_adv, Y)

    write_csv(SEED, img_class, "FG", EPSILON, gsmd, psnr, srsim)


def log_attack_fx(img: Image.Image, img_class: str) -> None:
    X_adv = fool_x(
        as_tensor(img, batched=True, dtype=torch.float32), CLASSIFIER, EPSILON
    )

    as_pillow(X_adv).save(
        DATA_X_ADV_PATH
        / f"class={img_class}-seed={SEED}-attack=FX-epsilon={EPSILON}.png"
    )
    Y: Tensor = diffuse_single(X_adv, f"{img_class} in the rain")

    as_pillow(Y).save(
        DATA_Y_PATH
        / f"class={img_class}-seed={SEED}-attack=FX-epsilon={EPSILON}.png"
    )

    gsmd: float = gsmd_similarity(X_adv, Y)
    psnr: float = psnr_similarity(X_adv, Y)
    srsim: float = sr_similarity(X_adv, Y)

    write_csv(SEED, img_class, "FX", EPSILON, gsmd, psnr, srsim)


def main() -> None:
    for image, dataset_label in zip(DATASET_IMAGES, DATASET_LABELS):
        X: Tensor = as_tensor(image)
        as_pillow(X).save(
            DATA_X_ADV_PATH / f"class={dataset_label}-attack=None.png"
        )
        Y: Tensor = diffuse_single(X, f"{dataset_label} in the rain")
        as_pillow(Y).save(
            DATA_Y_PATH / f"class={dataset_label}-attack=None.png"
        )

        log_attack_aa(image, dataset_label)
        log_attack_cw(image, dataset_label)
        log_attack_df(image, dataset_label)
        log_attack_fg(image, dataset_label)
        log_attack_fx(image, dataset_label)


SEEDS: Final[List[int]] = [0, 1, 2]
EPSILONS: Final[List[float]] = [0.05, 0.03, 0.01]


CLASSIFIER: Final[Module] = torchvision.models.resnet34(
    weights=torchvision.models.ResNet34_Weights.DEFAULT
)

DATASET_SLUG: Final[str] = "Maysee/tiny-imagenet"
DATASET_SPLIT: Final[str] = "train"

DATASET_IMAGES: Final[List[Image.Image]] = [
    square_crop_pillow(Image.open(DATA_X_PATH / "chihuahua.jpg"), 512),
    square_crop_pillow(Image.open(DATA_X_PATH / "hamster.jpg"), 512),
    square_crop_pillow(Image.open(DATA_X_PATH / "lighthouse.jpg"), 512),
    square_crop_pillow(Image.open(DATA_X_PATH / "fire engine.jpg"), 512),
    square_crop_pillow(Image.open(DATA_X_PATH / "garbage truck.jpg"), 512),
    square_crop_pillow(Image.open(DATA_X_PATH / "grand piano.jpg"), 512),
    square_crop_pillow(Image.open(DATA_X_PATH / "harmonica.jpg"), 512),
    square_crop_pillow(Image.open(DATA_X_PATH / "radio.jpg"), 512),
    square_crop_pillow(Image.open(DATA_X_PATH / "strainer.jpg"), 512),
    square_crop_pillow(Image.open(DATA_X_PATH / "baseball player.jpg"), 512),
]

DATASET_LABELS: Final[List[str]] = [
    "chihuahua",
    "hamster",
    "lighthouse",
    "fire engine",
    "garbage truck",
    "grand piano",
    "harmonica",
    "radio",
    "strainer",
    "baseball player",
]


DIFFUSER_SLUG: Final[str] = "stabilityai/stable-diffusion-2-1"
DIFFUSER_VER: Final[str] = "fp16"

DIFFUSER_GUIDANCE: Final[float] = 7.5
DIFFUSER_STRENGTH: Final[float] = 0.5
DIFFUSER_STEPS: Final[int] = 200

ESTIMATOR: Final[PyTorchClassifier] = PyTorchClassifier(
    CLASSIFIER,
    loss=CrossEntropyLoss(),
    optimizer=Adam(CLASSIFIER.parameters(), lr=0.01),
    input_shape=(3, 512, 512),
    nb_classes=1000,
)

DIFFUSER: Final[DiffusionPipeline] = (
    StableDiffusionImg2ImgPipeline.from_pretrained(
        DIFFUSER_SLUG,
        revision=DIFFUSER_VER,
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to("cuda")
)  # type: ignore

DATASET: Any = load_dataset(
    DATASET_SLUG, split=DATASET_SPLIT, cache_dir=str(DATA_X_DOWNLOAD_PATH)
)


if __name__ == "__main__":
    write_csv("seed", "label", "attack", "epsilon", "gsmd", "psnr", "srsim")
    global EPSILON
    global SEED

    for EPSILON, SEED in product(EPSILONS, SEEDS):
        main()
