# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
from typing import Final, Optional, Tuple

import numpy as np
import torch
import torch.fft as fft
from torch import Tensor

from image_patriot.transform import rgb_to_xyz, xyz_to_lab
from image_patriot.typing import DeviceLike


def sdsp_filter(
    x: Tensor,
    omega_0: float = 0.021,
    sigma_f: float = 1.34,
) -> Tensor:
    """Returns the log-Gabor filter for the sdsp function.

    :param x: An input tensor of shape (*, H, W).
    :param omega_0: The center frequency of the log-Gabor filter. Defaults to 0.021.
    :param sigma_f: The standard deviation of the log-Gabor filter. Defaults to 1.34.

    :returns: The filter tensor of shape (H, W).
    """
    r, _ = filter_grid(x)
    filter: Tensor = log_gabor(r, omega_0, sigma_f)
    filter = filter * (r <= 0.5)  # low-pass filter

    return filter


def filter_grid(x: Tensor) -> Tuple[Tensor, Tensor]:
    """Gets the (quadrant-shifted) frequency grid for the input tensor.

    :param x: An input tensor of shape (*, H, W).

    :returns: A tuple of two tensors: the radius and phase tensors, both of shape (H, W).
    """
    H, W = x.shape[-2:]

    u: Tensor = (torch.arange(H).to(x) - H // 2) / (H - H % 2)
    v: Tensor = (torch.arange(W).to(x) - W // 2) / (W - W % 2)

    u = fft.ifftshift(u)[:, None]
    v = fft.ifftshift(v)[None, :]

    r: Tensor = torch.sqrt(u**2 + v**2)
    phi: Tensor = torch.atan2(-v, u)

    return r, phi


def log_gabor(freq: Tensor, f_0: float, sigma_f: float) -> Tensor:
    """Returns the ` log-Gabor <https://wikipedia.org/wiki/Log_filter`__ filter of `freq`.

    :param freq: A frequency tensor.
    :param f_0: The center frequency `f_0`.
    :param sigma_f: The bandwidth (log-)deviation `sigma_f`.

    :return The filter tensor.
    """
    return torch.exp(-((freq / f_0).log() ** 2) / (2 * sigma_f**2))


def sdsp(
    x: Tensor,
    filter: Tensor,
    value_range: float = 1.0,
    sigma_c: float = 0.001,
    sigma_d: float = 145.0,
) -> Tensor:
    """Detects salient regions from the input tensor.

    :param x: An input tensor of shape (N, 3, H, W).
    :param filter: The frequency domain filter of shape (H, W).
    :param value_range: The value range L of the input (usually 1 or 255). Defaults to 1.0.
    :param sigma_c: Parameter for the color prior. Defaults to 0.001.
    :param sigma_d: Parameter for the location prior. Defaults to 145.0.

    :returns: The visual saliency tensor of shape (N, H, W).
    """
    x_lab: Tensor = xyz_to_lab(rgb_to_xyz(x, value_range))

    # Frequency prior
    x_f = fft.ifft2(fft.fft2(x_lab) * filter).real
    s_f = torch.linalg.norm(x_f, dim=1, ord=2)

    # Color prior
    x_ab = x_lab[:, 1:]

    lo = x_ab.flatten(-2).min(dim=-1).values
    up = x_ab.flatten(-2).max(dim=-1).values

    lo = lo.reshape(lo.shape + (1, 1))
    up = up.reshape(lo.shape)

    x_ab = (x_ab - lo) / (up - lo + 1e-8)

    s_c: Final[Tensor] = 1 - torch.exp(-x_ab.square().sum(dim=1) / sigma_c**2)

    # Location prior
    a, b = [torch.arange(n).to(x) - (n - 1) / 2 for n in x.shape[-2:]]

    s_d: Final[Tensor] = torch.exp(
        -(a[None, :] ** 2 + b[:, None] ** 2) / sigma_d**2
    )

    # Visual saliency
    vs: Final[Tensor] = s_f * s_c * s_d

    return vs


def gaussian_filter(
    kernel_size: int,
    sigma: float,
    device: Optional[DeviceLike] = None,
    dtype: Optional[torch.dtype] = None,
) -> Tensor:
    """Returns 2D Gaussian kernel defining the distribution N(0,`sigma`^2).
    Code taken from `photosynthesis team <https://github.com/photosynthesis-team/piq/blob/master/piq/functional/filters.py#L38>`__.

    :param size: size of the kernel (`1` x `size` x `size`).
    :param sigma: std of the kernel distribtion.
    :param device: target device for kernel generation. Defaults to the default torch device.
    :param dtype: target data type for kernel generation. Defaults to the default torch dtype.

    :returns: The computed Gaussian kernel.
    """
    coords: Tensor = torch.arange(kernel_size, dtype=dtype, device=device)
    coords -= (kernel_size - 1) / 2.0

    g: Tensor = coords**2
    g = (-(g.unsqueeze(0) + g.unsqueeze(1)) / (2 * sigma**2)).exp()

    g /= g.sum()

    return g.unsqueeze(0)


def fspecial_gauss(size: int, sigma: float, channels: int) -> Tensor:
    """Function to mimic the 'fspecial' gaussian MATLAB.
    Function taken from IQA-optimizatin <https://github.com/dingkeyan93/IQA-optimization/blob/master/IQA_pytorch/utils.py#L137>_

    :param size: the size of the output filter. It determines the height and width of the output filter.
    :param sigma: the standard deviation of the Gaussian distribution. It determines the spread of the Gaussian function.
    :param channels: the number of channels in the input image. The output filter is replicated for each channel.

    :returns: the Gaussian kernel with mean 0 and standard deviation `sigma`.
    """
    x, y = np.mgrid[
        -size // 2 + 1 : size // 2 + 1, -size // 2 + 1 : size // 2 + 1
    ]
    g = np.exp(-((x**2 + y**2) / (2.0 * sigma**2)))
    g = torch.from_numpy(g / g.sum()).float().unsqueeze(0).unsqueeze(0)
    return g.repeat(channels, 1, 1, 1)
