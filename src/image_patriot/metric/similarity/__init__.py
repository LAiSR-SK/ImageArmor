# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Module including a set of functions for measuring the similarity of images.

Currently supported similarity methods include:
- `dss_similarity` for `DCT Subband Similarity index <https://ieeexplore.ieee.org/document/7351172/>`__.
- `fid_similarity` for `Fréchet inception distance <https://arxiv.org/pdf/1706.08500.pdf/>`__.
- `gsmd_similarity` for `Gradient Magnitude Similarity Deviation <https://arxiv.org/pdf/1308.3052/>`__.
- `haar_perceptual_similarity` for `Haar Perceptual Similarity Index <https://arxiv.org/abs/1607.06140>`__.
- `psnr_similarity` for `Peak Signal-to-Noise Ratio <https://en.wikipedia.org/wiki/Peak_signal-to-noise_ratio/>`__.
- `sr_similarity` for `Structural Similarity <https://ieeexplore.ieee.org/document/1284395/>`__.
- `vif_similarity` for `Visual Information Fidelity <https://ieeexplore.ieee.org/abstract/document/1576816/>`__.
- `visual_saliency_similarity` for `Visual Saliency Induced Index <https://ieeexplore.ieee.org/document/6873260>`__.
"""

from image_patriot.metric.similarity.dss import dss
from image_patriot.metric.similarity.fid import fid
from image_patriot.metric.similarity.gsmd import gsmd
from image_patriot.metric.similarity.haarpsi import haarpsi
from image_patriot.metric.similarity.psnr import psnr
from image_patriot.metric.similarity.srsim import srsim
from image_patriot.metric.similarity.vifs import vifs
from image_patriot.metric.similarity.vsi import vsi

__all__ = ["dss", "fid", "gsmd", "haarpsi", "psnr", "srsim", "vifs", "vsi"]
