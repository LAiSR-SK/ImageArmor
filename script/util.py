# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
from glob import iglob
from os import PathLike
from pathlib import Path
from typing import Any, Dict, Final, List, Set, Union

from PIL import Image
from ruamel_yaml import YAML

from image_patriot.transform import as_pillow, as_tensor, square_crop
from image_patriot.typing import ImageSeriesLike

Config = Union[Dict[str, "Config"], List["Config"], str, int, float]


def load_images_from_path(
    path: PathLike,
    recursive: bool = False,
    allowed_extensions: Set[str] = {"bmp", "jpeg", "jpg", "png"},
) -> List[Image.Image]:
    """Loads all of the images in `path` and returns them in a list.
    :param path: the path to load images from.
    :param recursive: `True` to load images recursively, and `False` to load only those in `path`.
    :param allowed_extensions: the list of file extensions to load.

    :returns: a list of images loaded from `path`.
    """
    _path: Path = Path(path)
    if str(_path)[-1] != "*":
        _path /= "*"

    return [
        Image.open(img_path)
        for img_path in iglob(str(_path))
        if img_path.split(".")[-1] in allowed_extensions
    ]


def load_yaml_config(path: PathLike) -> Config:
    """Loads the YAML file at `path` and returns the parsed Config.

    :param path: the location of the configuration file.

    :returns: the parsed yaml file.
    """
    return YAML(typ="safe").load(open(path))


def square_crop_images(
    images: ImageSeriesLike, size: int = 64
) -> List[Image.Image]:
    """Crops every image in `images` to `size x size`.

    :param images: a list of images to crop. Can be a torch Tensor, NDArray, or List of Pillow images.
    :param size: the size to crop the images to. Defaults to `64`.

    :returns: a list of cropped images.
    """
    return [as_pillow(square_crop(as_tensor(img), size))[0] for img in images]
