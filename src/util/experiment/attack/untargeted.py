# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
import os
from pathlib import Path
from pprint import pformat
from typing import Final, List, Optional

import numpy as np
import torch
from diffusers import (
    AutoencoderKL,
    DiffusionPipeline,
    StableDiffusionXLImg2ImgPipeline,
)
from numpy.typing import NDArray
from pandas import DataFrame
from PIL import Image
from torch import Tensor

from image_patriot.attack import EncodedDist, pgd
from image_patriot.transform import as_ndarray, as_pillow
from image_patriot.typing import ImageSeriesLike
from util.load import load_image_file_names, load_images
from util.metric import all_similarity_metrics
from util.transform import diffuse, square_crop_images
from util.typing import Config


class UntargetedAttackExperiment:
    """Experiment for untargeted attack."""

    _DATAFRAME_COLUMNS: Final[List] = [
        "label",
        "prompt",
        "attack",
        "epsilon",
        "dss",
        "gsmd",
        "haarpsi",
        "psnr",
        "srsim",
        "vifs",
        "vsi",
    ]

    def __init__(self, conf: Config) -> None:
        conf_meta: Final[Config] = conf["meta"]  # type: ignore
        if (
            conf_meta["type"]  # type: ignore
            != "image_patriot.config.UntargetedAttackExperiment"
            or conf_meta["revision"] != 0  # type: ignore
        ):
            raise RuntimeError(
                f"Unknown configuration given: {pformat(conf)} (see conf/ for details)"
            )

        conf_diffuser: Final[Config] = conf["diffuser"]  # type: ignore

        default_device: Final[torch.device] = torch.get_default_device()

        torch.set_default_device("cpu")
        vae = vae = AutoencoderKL.from_pretrained(
            conf_diffuser["autoencoder"],  # type: ignore
            torch_dtype=torch.float16,
        )
        self._diffuser: DiffusionPipeline = (
            StableDiffusionXLImg2ImgPipeline.from_pretrained(
                conf_diffuser["slug"],  # type: ignore
                variant=conf_diffuser["revision"],  # type: ignore
                torch_dtype=torch.float16,
                safety_checker=None,
                vae=vae,
            ).to(default_device)
        )

        torch.set_default_device(default_device)

        self._diffuse_guidance: float = conf_diffuser["guidance"]  # type: ignore
        self._diffuse_strength: float = conf_diffuser["strength"]  # type: ignore
        self._diffuse_steps: int = conf_diffuser["steps"]  # type: ignore

        conf_data: Final[Config] = conf["data"]  # type: ignore
        self._input_shape: int = conf_data["size"]  # type: ignore
        self._dataset: NDArray = as_ndarray(
            square_crop_images(
                load_images(conf_data["in_directory"]),  # type: ignore
                conf_data["size"],  # type: ignore
            ),
            np.float32,
        )

        self._out_x_directory: Path = Path(conf_data["out_x_directory"])  # type: ignore
        self._out_y_directory: Path = Path(conf_data["out_y_directory"])  # type: ignore

        self._labels = [
            os.path.basename(file_name).split(".").pop(0)
            for file_name in load_image_file_names(conf_data["in_directory"])  # type: ignore
        ]
        self._prompts = [
            conf_data["prompt"].format(label)  # type: ignore
            for label in self._labels  # type: ignore
        ]

        attack_conf: Final[Config] = conf["attack"]  # type: ignore
        self._epsilons: List[float] = attack_conf["epsilon"]  # type: ignore
        self._attack_steps: int = attack_conf["steps"]  # type: ignore

    def _diffuse(
        self, images: ImageSeriesLike, prompts: List[str]
    ) -> List[Image.Image]:
        return diffuse(
            images,
            prompts,
            self._diffuser,  # type: ignore
            self._diffuse_steps,
            self._diffuse_strength,
            self._diffuse_guidance,
        )

    def _perturb(self, images: ImageSeriesLike, epsilon: float) -> Tensor:
        metric: Final[EncodedDist] = EncodedDist(self._diffuser, images)
        return pgd(
            images,
            metric,
            eps=epsilon,
            iters=self._attack_steps,
            minimize=False,
        )

    def __call__(self, seed: Optional[int] = None) -> DataFrame:
        if seed is not None:
            torch.manual_seed(seed)

        data_len: Final[int] = self._dataset.shape[0]

        logged_epsilons: List[float] = []
        logged_prompts: List[str] = []
        logged_attacks: List[str] = []
        logged_labels: List[str] = []

        inputs: NDArray = self._dataset
        logged_prompts += self._prompts
        logged_epsilons += [0] * data_len
        logged_attacks += ["None"] * data_len
        logged_labels += self._labels

        for epsilon in self._epsilons:
            _untargeted_attack: Final[NDArray] = (
                self._perturb(self._dataset, epsilon).cpu().detach().numpy()
            )
            logged_prompts += self._prompts
            logged_epsilons += [epsilon] * data_len
            logged_attacks += ["Untargeted"] * data_len
            logged_labels += self._labels

            inputs = np.concatenate([inputs, _untargeted_attack])

        for img, eps, att, label in zip(
            as_pillow(inputs), logged_epsilons, logged_attacks, logged_labels
        ):
            img.save(
                self._out_x_directory
                / f"att={att}_eps={eps}_lab={label}_seed={seed}.png"
            )

        diffused: Final[List[Image.Image]] = self._diffuse(
            inputs, logged_prompts
        )

        for img, eps, att, label in zip(
            diffused, logged_epsilons, logged_attacks, logged_labels
        ):
            img.save(
                self._out_y_directory
                / f"att={att}_eps={eps}_lab={label}_seed={seed}.png"
            )

        data: DataFrame = all_similarity_metrics(inputs, diffused)

        data.insert(0, "epsilon", logged_epsilons)
        data.insert(0, "attack", logged_attacks)
        data.insert(0, "prompt", logged_prompts)
        data.insert(0, "label", logged_labels)

        return data
