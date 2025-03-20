# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Utilities for measuring things."""

from typing import Final

import lpips
import numpy as np
import torch
from pandas import DataFrame
from torch import Tensor

from image_patriot.metric import dss, gsmd, haarpsi, psnr, srsim, vifs, vsi
from image_patriot.transform import as_tensor
from image_patriot.typing import ImageSeriesLike


def all_similarity_metrics(
    x: ImageSeriesLike, y: ImageSeriesLike
) -> DataFrame:
    """Measures all supported metrics and returns them as a dataframe.
    Included metrics include:
    - `dss`
    - `gsmd`
    - `haarpsi`
    - `psnr`
    - `srsim`
    - `vifs`
    - `vsi`

    :param x: the first set of images to compare
    :param y: the second set of images to compare

    :returns: a dataframe containing all of the listed measurements
    """
    _x: Final[Tensor] = as_tensor(x)
    _y: Final[Tensor] = as_tensor(y)
    default_device = torch.get_default_device()
    torch.set_default_device("cpu")
    lpips_metric = lpips.LPIPS(net="alex")
    torch.set_default_device(default_device)

    return DataFrame(
        {
            "dss": np.asarray(dss(_x, _y).cpu()),
            # 'fid': np.asarray(fid(_x, _y).cpu()),
            "gmsd": np.asarray(gsmd(_x, _y).cpu()),
            "haarpsi": np.asarray(haarpsi(_x, _y).cpu()),
            "lpips": np.squeeze(np.asarray(lpips_metric(_x, _y).detach().cpu())),
            "psnr": np.asarray(psnr(_x, _y).cpu()),
            "srsim": np.asarray(srsim(_x, _y).cpu()),
            "vifs": np.asarray(vifs(_x, _y).cpu()),
            "vsi": np.asarray(vsi(_x, _y).cpu()),
        }
    )
