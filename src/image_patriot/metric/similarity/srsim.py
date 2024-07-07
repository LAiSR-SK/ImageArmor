# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
from typing import Final

from numpy.typing import NDArray
from skimage.metrics import structural_similarity
from torch import Tensor

from image_patriot.transform import as_ndarray
from image_patriot.typing import ImageSeriesLike


def srsim(x: ImageSeriesLike, y: ImageSeriesLike) -> Tensor:
    """Gives the `Structural Similarity <https://ieeexplore.ieee.org/document/1284395/>`__ (SR) between two images.
    Implemented using `skimage`.

    :param x: the first set of images to compare. Can be a List of Pillow images, torch Tensor, or NDArray.
    :param y: the second set of images to compare. Can be a List of Pillow images, torch Tensor, or NDArray.

    :returns: the structural similarities between `x` and `y`.
    """
    _x: Final[NDArray] = as_ndarray(x)
    _y: Final[NDArray] = as_ndarray(y)

    return Tensor(
        [
            structural_similarity(_x_i, _y_i, data_range=1.0, channel_axis=0)
            for _x_i, _y_i in zip(_x, _y)
        ]
    ).detach()
