# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Utilities for manipulating paths."""

from os import PathLike


def path_to_module_name(path: PathLike) -> str:
    """Returns a module name for the python file at `path`.

    :param path: a path to convert to a python module.
    :returns: a module name for the python file at `path`.

    :example: `image_patriot/util/transform.py` -> `image_patriot.util.transform`.
    """
    result: str = str(path)
    result = result.split(".py")[0]
    result = result.replace("/", ".")
    return result
