# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Utilities for measuring things."""

import numpy as np
from pandas import DataFrame
from torch import Tensor

from image_patriot.metric import dss, fid, gsmd, haarpsi, psnr, srsim, vif, vsi
from image_patriot.transform import as_tensor
from image_patriot.typing import ImageSeriesLike


def all_metrics(x: ImageSeriesLike, y: ImageSeriesLike) -> DataFrame:
    """Measures all supported metrics and returns them as a dataframe"""
    return DataFrame(
        {
            "dss": np.asarray(dss(x, y)),
            # 'fid': np.asarray(fid(x, y)),
            "gsmd": np.asarray(gsmd(x, y)),
            "haarpsi": np.asarray(haarpsi(x, y)),
            "psnr": np.asarray(psnr(x, y)),
            "srsim": np.asarray(srsim(x, y)),
            "vif": np.asarray(vif(x, y)),
            "vsi": np.asarray(vsi(x, y)),
        }
    )
