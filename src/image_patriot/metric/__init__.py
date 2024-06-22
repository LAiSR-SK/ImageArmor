# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Module including a set of functions for measuring the similarity and quality of images.

Currently supported similarity methods include:
- `sr_similarity` for `Structural Similarity <https://ieeexplore.ieee.org/document/1284395/>`__.
- `gsmd_similarity` for `Gradient Magnitude Similarity Deviation <https://arxiv.org/pdf/1308.3052/>`__.
- `psnr_similarity` for `Peak Signal-to-Noise Ratio <https://en.wikipedia.org/wiki/Peak_signal-to-noise_ratio/>`__.
- `fid_similarity` for `Fréchet inception distance <https://arxiv.org/pdf/1706.08500.pdf/>`__.
- `vif_similarity` for `Visual Information Fidelity <https://ieeexplore.ieee.org/abstract/document/1576816/>`__.
- `dss_similarity` for `DCT Subband Similarity index <https://ieeexplore.ieee.org/document/7351172/>`__.
"""

from image_patriot.metric.similarity import (
    sr_similarity,
    gsmd_similarity,
    psnr_similarity,
    fid_similarity,
    vif_similarity,
    dss_similarity,
)

__all__ = [
    "sr_similarity",
    "gsmd_similarity",
    "psnr_similarity",
    "fid_similarity",
    "vif_similarity",
    "dss_similarity",
]
