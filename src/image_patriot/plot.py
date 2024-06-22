# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Utilities for plotting."""

import math
from itertools import product
from typing import Final, Iterable, Iterator, Tuple

import numpy as np
from torch import Tensor


def three_point_plane_shape(
    x_1: Tensor,
    x_2: Tensor,
    x_3: Tensor,
    step_size: float,
    padding_size: float = 0,
) -> Tuple[int, int]:
    """Gives the shape of a three point plane with the given parameters as a tuple of integers.

    :param x_1: the first point in the plane.
    :param x_2: the second point in the plane.
    :param x_3: the third point in the plane.
    :param step_size: the size of a step between samples in the plane. Measured by Euclidean distance.
    :param padding_size: amount of padding to be applied to the margins of the plane. Measured by Euclidean distance.

    :returns: (plane_height, plane_width).
    """
    # number of padding steps
    n_padding_steps: Final[int] = 2 * math.ceil(padding_size / step_size)

    # direction vectors
    x_1_to_x_2: Final[Tensor] = x_1 - x_2
    x_1_to_x_3: Final[Tensor] = x_1 - x_3

    # euclidean norms
    x_1_to_x_2_norm: Final[float] = float(np.linalg.norm(x_1_to_x_2.ravel()))
    x_1_to_x_3_norm: Final[float] = float(np.linalg.norm(x_1_to_x_3.ravel()))

    # number of steps for each vector
    x_1_to_x_2_n_steps: Final[int] = int(np.ceil(x_1_to_x_2_norm / step_size))
    x_1_to_x_3_n_steps: Final[int] = int(np.ceil(x_1_to_x_3_norm / step_size))

    return (
        1 + n_padding_steps + x_1_to_x_2_n_steps,
        1 + n_padding_steps + x_1_to_x_3_n_steps,
    )


def three_point_plane(
    x_1: Tensor,
    x_2: Tensor,
    x_3: Tensor,
    step_size: float,
    padding_size: float = 0,
) -> Iterator[Tensor]:
    """Lazily evaluates a set of evenly spaced sample points in the hyperplane containing `x_1`, `x_2`, `x_3`.
    Parametrically generates points from part of the hyperplane containing `x_1`, `x_2`, `x_3`.
    Points are spaced `step_size` apart from each other with optional points within `padding_size` of the margins.

    __Diagram__
    ```
    +----+----+----+----+----+----+
    |  PADDING                    | < step_size
    +    [x2]-+----+----+----+    +
    |    | INNER HYPERPLANE  |    |
    +    +    +    +    +    +    +
    |    |                   |    |
    +    +    +    +    +    +    +
    |    |                   |    |
    +    +    +    +    +    +    +
    |    |                   |    |
    +    [x1]-+----+----+----[x3] +
    |                             |
    +----+----+----+----+----+----+
    ```

    :param x_1: the first point in the plane.
    :param x_2: the second point in the plane.
    :param x_3: the third point in the plane.
    :param step_size: the size of a step between samples in the plane. Measured by Euclidean distance.
    :param padding_size: amount of padding to be applied to the margins of the plane. Measured by Euclidean distance.
    """
    # number of padding steps
    n_padding_steps: Final[int] = math.ceil(padding_size / step_size)

    # direction vectors
    x_1_to_x_2: Final[Tensor] = x_1 - x_2
    x_1_to_x_3: Final[Tensor] = x_1 - x_3

    # euclidean norms
    x_1_to_x_2_norm: Final[float] = float(np.linalg.norm(x_1_to_x_2.ravel()))
    x_1_to_x_3_norm: Final[float] = float(np.linalg.norm(x_1_to_x_3.ravel()))

    # number of steps for each vector
    x_1_to_x_2_n_steps: Final[int] = int(np.ceil(x_1_to_x_2_norm / step_size))
    x_1_to_x_3_n_steps: Final[int] = int(np.ceil(x_1_to_x_3_norm / step_size))

    # step for each
    x_1_to_x_2_step: Final[Tensor] = x_1_to_x_2 / x_1_to_x_2_n_steps
    x_1_to_x_3_step: Final[Tensor] = x_1_to_x_3 / x_1_to_x_3_n_steps

    x_1_to_x_2_index: Iterable[int] = range(
        -n_padding_steps, x_1_to_x_2_n_steps + n_padding_steps + 1
    )
    x_1_to_x_3_index: Iterable[int] = range(
        -n_padding_steps, x_1_to_x_3_n_steps + n_padding_steps + 1
    )

    for i, j in product(x_1_to_x_2_index, x_1_to_x_3_index):
        coord: Final[Tensor] = (
            x_1 + (x_1_to_x_2_step * i) + (x_1_to_x_3_step * j)
        )
        yield coord
