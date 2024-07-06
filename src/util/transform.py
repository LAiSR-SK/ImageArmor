# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Utilities for transforming images."""

from typing import List

from PIL import Image

from image_patriot.transform import as_pillow, as_tensor, square_crop
from image_patriot.typing import ImageSeriesLike


def square_crop_images(
    images: ImageSeriesLike, size: int
) -> List[Image.Image]:
    """Crops every image in `images` to `size x size`.

    :param images: a list of images to crop. Can be a torch Tensor, NDArray, or List of Pillow images.
    :param size: the size to crop the images to.

    :returns: a list of cropped images.
    """
    return [as_pillow(square_crop(as_tensor(img), size))[0] for img in images]
