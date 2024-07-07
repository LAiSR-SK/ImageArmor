# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Support for measuring distances between imagelikes.

Currently implements all p-norm distances as well as the following special distances:
- `cosine similarity <https://en.wikipedia.org/wiki/Cosine_similarity>`_.
"""

from enum import Enum
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from image_patriot.typing import MetricLike


class MetricEnum(Enum):
    """Enum for keeping track of non lp-norm metrics.
    Currently includes the current metrics:
    - cosine: cosine similarity
    - inf: l-infinity norm
    """

    cosine = "cosine"
    inf = "inf"

    @classmethod
    def list(cls) -> List[str]:
        """Returns members of this enum as a list."""
        return [c.value for c in cls]


def distance(
    x1: Tensor,
    x2: Tensor,
    metric: MetricLike,
) -> Tensor:
    """Measures the distance between two torch Tensors.

    :param x1: the first tensor to compute distance.
    :param x2: the second tensor to compute distance.
    :param metric: the metric to use. Either a floating point to be interpreted as a p-norm, or a named metric in the `image_patriot.attack.metric.MetricEnum` enum.

    :raises ValueError: `x1` and `x2` must have the same number of elements.
    :raises ValueError: `metric` must be in the `image_patriot.attack.metric.MetricEnum` enum.
    :returns: the batched distances between `x1` and `x2` as a Tensor.
    """
    if torch.numel(x1) != torch.numel(x2):
        raise ValueError(
            f"received inputs of incompatible dimensions {torch.numel(x1)} and {torch.numel(x2)}"
        )

    if isinstance(metric, float) or metric == "inf":
        result: Tensor = torch.linalg.norm(
            x1.flatten(1) - x2.flatten(1),
            dim=1,
            ord=float(metric),
        )
    elif metric == "cosine":
        result: Tensor = F.cosine_similarity(
            x1.flatten(1), x2.flatten(1), dim=1
        )
    else:
        raise ValueError(f"received unsupported metric {metric}")

    return result
