# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Utilities for loading from files or directories."""

import os
from glob import iglob
from os import PathLike
from pathlib import Path
from typing import Final, Iterable, List, Set

from PIL import Image
from ruamel_yaml import YAML

from util.typing import Config


def load_images(
    path: PathLike,
    recursive: bool = False,
    allowed_extensions: Set[str] = {"bmp", "jpeg", "jpg", "png", "webp"},
) -> List[Image.Image]:
    """Loads all of the images in `path` and returns them in a sorted list.
    :param path: the path to load images from.
    :param recursive: `True` to load images recursively, and `False` to load only those in `path`. Defaults to `False`.
    :param allowed_extensions: the list of file extensions to load.

    :returns: a list of images loaded from `path`.
    """
    _path: Path = Path(path)
    if "*" not in str(_path):
        _path /= "*"

    return [
        Image.open(img_path)
        for img_path in sorted(iglob(str(_path), recursive=recursive))
        if img_path.split(".")[-1].lower() in allowed_extensions
        and not os.path.isdir(img_path)
    ]


def load_images_from_glob(
    glob_pattern: str, recursive: bool = True
) -> List[Image.Image]:
    """Loads all image files matching `glob_pattern` and returns them as a sorted list.

    :param glob_pattern: a file glob pattern results will match
    :param recursive: `True` to follow `**` patterns, and `False` otherwise.

    :returns: a sorted list of Pillow images loaded from the matched glob.
    """
    glob_iter: Final[Iterable] = iglob(glob_pattern, recursive=recursive)
    return [Image.open(g) for g in sorted(glob_iter)]


def load_image_file_names(
    path: PathLike,
    recursive: bool = False,
    allowed_extensions: Set[str] = {"bmp", "jpeg", "jpg", "png", "webp"},
) -> List[str]:
    """Loads all of the names of images in `path` and returns them in a sorted list.
    :param path: the path to load images from.
    :param recursive: `True` to load images recursively, and `False` to load only those in `path`. Defaults to `False`.
    :param allowed_extensions: the list of file extensions to load.

    :returns: a list of names of images loaded from `path`.
    """
    _path: Path = Path(path)
    if "*" not in str(_path):
        _path /= "*"

    return [
        img_path
        for img_path in sorted(iglob(str(_path), recursive=recursive))
        if img_path.split(".")[-1].lower() in allowed_extensions
        and not os.path.isdir(img_path)
    ]


def load_file_names_from_glob(
    glob_pattern: str, recursive: bool = True
) -> List[str]:
    """Returns all names of files matching `glob_pattern` and returns them as a sorted list.

    :param glob_pattern: a file glob pattern results will match
    :param recursive: `True` to follow `**` patterns, and `False` otherwise.

    :returns: a sorted list of file stems matching `glob_pattern`.
    """
    glob_iter: Final[Iterable] = iglob(glob_pattern, recursive=recursive)
    return [Path(img).stem for img in sorted(glob_iter)]


def load_yaml_config(path: PathLike) -> Config:
    """Loads the YAML file at `path` and returns the parsed Config.

    :param path: the location of the configuration file.

    :returns: the parsed yaml file.
    """
    return YAML(typ="safe").load(open(path))
