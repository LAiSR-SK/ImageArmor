# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Python code loaded before all other `ImagePatriot` tests.

Largely used to define fixtures and load configuration files.
"""

from pathlib import Path
from typing import Final, List

import pytest
import torch
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image
from pytest import Parser
from torch.nn import Module
from torchvision.models.resnet import resnet34

from util.load import load_images_from_path, load_yaml_config
from util.transform import square_crop_images
from util.typing import Config


def pytest_addoption(parser: Parser) -> None:
    """Adds an extra configuration file option to the pytest CLI.

    See `config/*/example.yml` for more details regarding configuration file formats.
    :param parser: dummy argument added by pytest.
    """
    parser.addoption(
        "--conf",
        action="store",
        type=Path,
        help="Path to the configuration file to use. See config/*/example.yml for more details.",
    )


@pytest.fixture(scope="session")
def fixture_config(request: Parser) -> Config:
    """Fixture providing parsed configuration for descendant fixtures."""
    path: Final[Path] = request.config.getoption("--conf")  # type: ignore
    config: Final[Config] = load_yaml_config(path)
    try:
        config_type: Final[str] = config["meta"]["type"]  # type: ignore
        revision: Final[int] = config["meta"]["revision"]  # type: ignore
    except KeyError:
        print(
            f"Unknown configuration specified at {path}. See config/examples for more details"
        )
        exit()
    if config_type != "image_patriot.config.unit_test":
        print(
            f"Invalid configuration type {config_type} specified at {path}. See config/examples for more details"
        )
        exit()
    elif revision != 0:
        print(f"Unknown configuration version {revision} specified at {path}")
        exit()

    return config


@pytest.fixture(scope="session")
def fixture_show(fixture_config: Config) -> bool:
    """Parameter for showing images during tests."""
    return fixture_config["show_image"]  # type: ignore


@pytest.fixture(scope="session")
def fixture_color_images(fixture_config: Config) -> List[Image.Image]:
    """Colored images used for `image_patriot` tests."""
    color_images: List[Image.Image] = load_images_from_path(
        fixture_config["dir"]["data_test_color"]  # type: ignore
    )
    color_images = square_crop_images(
        color_images,
        fixture_config["image_size"],  # type: ignore
    )

    return color_images


@pytest.fixture(scope="session")
def fixture_grayscale_images(fixture_config: Config) -> List[Image.Image]:
    """Grayscale images used for `image_patriot` tests."""
    grayscale_images: List[Image.Image] = load_images_from_path(
        fixture_config["dir"]["data_test_grayscale"]  # type: ignore
    )
    grayscale_images = square_crop_images(
        grayscale_images,
        fixture_config["image_size"],  # type: ignore
    )

    return grayscale_images


@pytest.fixture(scope="session")
def fixture_model_classifier() -> Module:
    """Classifier model used for `image_patriot` tests."""
    return resnet34()


@pytest.fixture(scope="session")
def fixture_model_diffuser() -> StableDiffusionImg2ImgPipeline:
    """Diffuser model used for `image_patriot` tests."""
    return StableDiffusionImg2ImgPipeline.from_pretrained(
        "stabilityai/stable-diffusion-2-1",
        revision="fp16",
        torch_dtype=torch.float16,
    ).to("cuda")  # type: ignore
