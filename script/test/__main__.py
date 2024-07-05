# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
from pathlib import Path
from typing import Final, List

from PIL import Image

from test.mask.face import test_face_bounding_box_mask
from test.mask.saliency import test_SaliencyMapGenerator
from test.transform.typing import (
    test_as_ndarray,
    test_as_pillow,
    test_as_tensor,
)

from util import (
    Config,
    load_images_from_path,
    load_yaml_config,
    square_crop_images,
)

CONFIG_PATH: Final[Path] = Path("config/test/dir.yml")


def test_battery_transform(images: List[Image.Image]) -> None:
    test_as_ndarray(images)
    test_as_pillow(images)
    test_as_tensor(images)


def test_battery_saliency(images: List[Image.Image]) -> None:
    test_face_bounding_box_mask(images)
    test_SaliencyMapGenerator(images)


def main() -> None:
    config: Final[Config] = load_yaml_config(CONFIG_PATH)
    revision: Final[int] = config["meta"]["revision"]  # type: ignore

    if revision != 0:
        print(
            f"Unknown configuration version {revision} specified at {CONFIG_PATH}"
        )
        exit()

    color_images: List[Image.Image] = load_images_from_path(
        config["dir"]["data_test_color"]  # type: ignore
    )
    color_images = square_crop_images(color_images)

    test_battery_saliency(color_images)
    test_battery_transform(color_images)


if __name__ == "__main__":
    main()
