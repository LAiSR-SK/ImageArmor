# 2024 Steven Chiacchira
"""Enumerations used as types in the images database."""

import enum
from typing import Final


class MetricEnum(enum.Enum):
    """Enum for specifying distance metrics.

    Currently includes:
    - "cosine": the cosine distance
    - "kl_divergence:": the `KL-Divergence <https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence>`_
    - "l0_norm": the l-0 norm
    - "l1_norm": the l-1 norm
    - "l2_norm": the l-2 (Euclidean) norm
    - "linf_norm": the l-infinity (Chebyshev) norm
    """

    cosine: Final[str] = "cosine"
    kl_divergence: Final[str] = "kl_divergence"

    l0_norm: Final[str] = "l0_norm"
    l1_norm: Final[str] = "l1_norm"
    l2_norm: Final[str] = "l2_norm"
    linf_norm: Final[str] = "linf_norm"
