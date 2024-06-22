# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
import math
from typing import Final, Tuple

import numpy as np
from numpy.typing import NDArray


def mask_from_percentile(image: NDArray, percentile: float) -> NDArray:
    """Generates a mask keeping the top `percentile` percent of the array.

    :param image: an image to generate a top percentile intensity mask from.
    :param percentile: the top percent of the image to keep in the mask. Should be in the range [0, 1].

    :returns: a numpy array of the same shape as `sal` with `percentile` percent of the array 1s and the rest 0s.

    :raises ValueError: `percentile` must be a float in the range [0, 1].
    """
    if image.shape[0] == 1:  # TODO(Ezuharad): better logic for multiple inputs
        _image: NDArray = image.squeeze(0)
    else:
        _image: NDArray = image

    if percentile < 0 or percentile > 1.000001:
        raise ValueError(
            f"mask::mask_from_percentile received percentile of invalid value {percentile} (should be in [0, 1])"
        )

    _percentile: Final[float] = float(
        np.percentile(_image, int(percentile * 100))
    )

    mask: NDArray = np.zeros(_image.shape)
    mask[(_image >= _percentile).nonzero()] = 1

    return mask


def random_mask(shape: Tuple[int, ...], percent: float) -> NDArray:
    """Generates a mask with `percent` 1s and everything else 0.

    :param shape: the shape of the mask to make.
    :param percent: the percent of the saliency map to keep in the mask. Should be in the range [0, 1].

    :returns: a numpy array of shape `shape` and `percent` 1s with everything else 0.
    """
    mask: NDArray = np.ones(shape)
    n_elements: Final[int] = int(np.prod(shape))
    n_changed: Final[int] = math.ceil(mask.size * percent)

    mask.ravel()[
        np.random.choice(np.arange(n_elements), n_changed, replace=False)
    ] = 0

    return mask
