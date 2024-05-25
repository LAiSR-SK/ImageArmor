# 2024 Steven Chiacchira
"""Code for comparing the similarity between two images.

Currently implements the following measures using `skimage`:
- `Structural Similarity <https://ieeexplore.ieee.org/document/1284395>`_.
"""

from lib.typing import ImageLike
from lib.util import as_ndarray
from typing import Final
from numpy.typing import NDArray
from skimage.metrics import structural_similarity


def sr_similarity(image1: ImageLike, image2: ImageLike) -> float:
    """Gives the `Structural Similarity <https://ieeexplore.ieee.org/document/1284395>`_ between two images.

    :param image1: the first image to compare. Can be a Pillow image, torch Tensor, or NDArray.
    :param image2: the second image to compare. Can be a Pillow image, torch Tensor, or NDArray.

    :returns: the structural similarity between `image1` and `image2`.
    """
    _image1: Final[NDArray] = as_ndarray(image1)
    _image2: Final[NDArray] = as_ndarray(image2)

    return structural_similarity(
        _image1, _image2, data_range=1.0, channel_axis=0
    )
