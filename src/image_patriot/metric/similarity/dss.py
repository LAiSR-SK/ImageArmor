# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
import math
from typing import Final, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from image_patriot.transform import as_tensor, gaussian_filter, rgb_to_yiq
from image_patriot.typing import DeviceLike, ImageSeriesLike
from image_patriot.util import reduce_tensor


def dss(
    x: ImageSeriesLike,
    y: ImageSeriesLike,
    reduction: str = "mean",
    dct_size: int = 8,
    sigma_weight: float = 1.55,
    kernel_size: int = 3,
    sigma_similarity: float = 1.5,
    percentile: float = 0.05,
) -> Tensor:
    """Computes the `DCT Subband Similarity index <https://ieeexplore.ieee.org/document/7351172/>`__ (DSS) for a batch of images.
    Implementation taken from `piqa <https://github.com/photosynthesis-team/piq/blob/master/piq/dss.py#L181/>`__

    :param x: a set of input images. Can be a torch Tensor, Pillow Image, or NDArray.
    :param y: a set of input images. Can be a torch Tensor, Pillow Image, or NDArray.
    :param reduction: Specifies the reduction type as ``'none'`` | ``'mean'`` | ``'sum'``. Defaults to ``'mean'``.
    :param dct_size: Size of blocks in 2D Discrete Cosine Transform. DCT sizes must be in (0, input size].
    :param sigma_weight: STD of gaussian that determines the proportion of weight given to low freq and high freq. Defaults to 1.55.
    :param kernel_size: Size of gaussian kernel for computing subband similarity. Kernels size must be in (0, input size]. Defaults to 3.
    :param sigma_similarity: the standard deviation of gaussian kernel for computing subband similarity. Defaults to 1.55
    :param percentile: percent in (0, 1] of the worst similarity scores which should be kept. Defaults to 0.05

    :raises ValueError: `sigma_weight` must be nonzero.
    :raises ValueError: `sigma_similarity` must be nonzero.
    :raises ValueError: `percentile` must be in the range (0, 1].

    :returns: DSS indices of similarity between the images. Each element will be in the range [0, 1].
    """
    _x: Tensor = as_tensor(x)
    _y: Tensor = as_tensor(y)

    if sigma_weight == 0 or sigma_similarity == 0:
        raise ValueError(
            f"Gaussian sigmas must not be 0, got sigma_weight: {sigma_weight} and "
            f"sigma_similarity: {sigma_similarity}"
        )

    if percentile <= 0 or percentile > 1:
        raise ValueError(f"Percentile must be in (0,1], got {percentile}")

    for size in (dct_size, kernel_size):
        if size <= 0 or size > min(_x.size(-1), _x.size(-2)):
            raise ValueError(
                "DCT and kernels sizes must be included in (0, input size]"
            )

    # Rescale to [0, 255] range, because all constant are calculated for this factor
    _x *= 255
    _y *= 255

    num_channels: Final[int] = _x.size(1)

    # Use luminance channel in case of RGB images (Y from YIQ or YCrCb)
    if num_channels == 3:
        x_lum: Tensor = rgb_to_yiq(_x)[:, :1]
        y_lum: Tensor = rgb_to_yiq(_y)[:, :1]
    else:
        x_lum = _x
        y_lum = _y

    # Crop images size to the closest multiplication of `dct_size`
    rows, cols = x_lum.size()[-2:]
    rows: int = dct_size * (rows // dct_size)
    cols: int = dct_size * (cols // dct_size)
    x_lum = x_lum[:, :, 0:rows, 0:cols]
    y_lum = y_lum[:, :, 0:rows, 0:cols]

    # Channel decomposition for both images by `dct_size`x`dct_size` 2D DCT
    dct_x: Final[Tensor] = _dct_decomp(x_lum, dct_size)
    dct_y: Final[Tensor] = _dct_decomp(y_lum, dct_size)

    # Create a Gaussian window that will be used to weight subbands scores
    coords: Final[Tensor] = torch.arange(
        1, dct_size + 1, dtype=_x.dtype, device=_x.device
    )
    weight: Tensor = (coords - 0.5) ** 2
    weight = (
        -(weight.unsqueeze(0) + weight.unsqueeze(1)) / (2 * sigma_weight**2)
    ).exp()

    # Compute similarity between each subband in img1 and img2
    subband_sim_matrix: Final[Tensor] = torch.zeros(
        (_x.size(0), dct_size, dct_size), device=_x.device
    )
    threshold: Final[float] = 1e-2

    for m in range(dct_size):
        for n in range(dct_size):
            first_term: Final[bool] = m == 0 and n == 0

            if weight[m, n] < threshold:
                weight[m, n] = 0
                continue

            subband_sim_matrix[:, m, n] = _subband_similarity(
                dct_x[:, :, m::dct_size, n::dct_size],
                dct_y[:, :, m::dct_size, n::dct_size],
                first_term,
                kernel_size,
                sigma_similarity,
                percentile,
            )

    # Weight subbands similarity scores
    eps: Final[float] = torch.finfo(weight.dtype).eps
    similarity_scores: Final[Tensor] = torch.sum(
        subband_sim_matrix * (weight / (torch.sum(weight)) + eps), dim=[1, 2]
    )

    return reduce_tensor(similarity_scores, reduction).detach()


def _subband_similarity(
    x: Tensor,
    y: Tensor,
    first_term: bool,
    kernel_size: int = 3,
    sigma: float = 1.5,
    percentile: float = 0.05,
) -> Tensor:
    """Computes the similarity between 2 subbands.

    :param x: First input subband. Should be of shape (N, 1, H, W).
    :param y: Second input subband. Should be of shape (N, 1, H, W).
    :param first_term: whether this is is the first element of subband sim matrix to be calculated.
    :param kernel_size: Size of gaussian kernel for computing local variance. Kernels size must be in (0, input size]. Defaults to `3`.
    :param sigma: STD of gaussian kernel for computing local variance. Defaults to `1.5`.
    :param percentile: % in [0,1] of worst similarity scores which should be kept. Defaults to `0.05`.

    :returns: the similarity between 2 subbands.
    """
    # `c` takes value of DC or AC coefficient depending on stage
    dc_coeff, ac_coeff = (1000, 300)
    c: Final[int] = dc_coeff if first_term else ac_coeff

    # Compute local variance
    kernel: Tensor = gaussian_filter(
        kernel_size=kernel_size, sigma=sigma, dtype=x.dtype, device=x.device
    )
    kernel = kernel.view(1, 1, kernel_size, kernel_size)
    mu_x: Tensor = F.conv2d(x, kernel, padding=kernel_size // 2)
    mu_y = F.conv2d(y, kernel, padding=kernel_size // 2)

    sigma_xx: Final[Tensor] = (
        F.conv2d(x * x, kernel, padding=kernel_size // 2) - mu_x**2
    )
    sigma_yy: Final[Tensor] = (
        F.conv2d(y * y, kernel, padding=kernel_size // 2) - mu_y**2
    )

    sigma_xx[sigma_xx < 0] = 0
    sigma_yy[sigma_yy < 0] = 0
    left_term: Tensor = (2 * torch.sqrt(sigma_xx * sigma_yy) + c) / (
        sigma_xx + sigma_yy + c
    )

    # Spatial pooling of worst scores
    percentile_index: Final[int] = round(
        percentile * (left_term.size(-2) * left_term.size(-1))
    )
    sorted_left: Final[Tensor] = torch.sort(
        left_term.flatten(start_dim=1)
    ).values
    similarity: Tensor = torch.mean(sorted_left[:, :percentile_index], dim=1)

    # For DC, multiply by a right term
    if first_term:
        sigma_xy: Final[Tensor] = (
            F.conv2d(x * y, kernel, padding=kernel_size // 2) - mu_x * mu_y
        )
        right_term: Final[Tensor] = (sigma_xy + c) / (
            torch.sqrt(sigma_xx * sigma_yy) + c
        )
        sorted_right: Final[Tensor] = torch.sort(
            right_term.flatten(start_dim=1)
        ).values
        similarity *= torch.mean(sorted_right[:, :percentile_index], dim=1)

    return similarity


def _dct_matrix(
    size: int,
    device: Optional[DeviceLike] = None,
    dtype: Optional[torch.dtype] = None,
) -> Tensor:
    """Computes the matrix coefficients for DCT transform.

    :param size: the side length of the square size of DCT matrix to create
    :param device: the target device for generation
    :param dtype: the target data type for generation

    :returns: the matrix coefficients for the DCT transform.
    """
    if device is None:
        _device: torch.device = torch.get_default_device()
    else:
        _device: torch.device = torch.device(device)

    if dtype is None:
        _dtype: torch.dtype = torch.get_default_dtype()
    else:
        _dtype: torch.dtype = dtype

    p: Final[Tensor] = torch.arange(
        1, size, device=_device, dtype=_dtype
    ).reshape((size - 1, 1))
    q: Final[Tensor] = torch.arange(1, 2 * size, 2, device=device, dtype=dtype)
    return torch.cat(
        (
            math.sqrt(1 / size)
            * torch.ones((1, size), device=device, dtype=dtype),
            math.sqrt(2 / size) * torch.cos(math.pi / (2 * size) * p * q),
        ),
        0,
    )


def _dct_decomp(x: Tensor, dct_size: int = 8) -> Tensor:
    r"""Computes 2D Discrete Cosine Transform on `dct_size`x`dct_size` blocks of an image.

    :param x: a torch Tensor representing an input image. Should be in shape (B, 1, W, H).
    :param dct_size: size of DCT performed. Must be in (0, input size]. Defaults to `8`.
    :returns: the result of DCT on a `dct_size` x `dct_size` block of `x`.
    """
    bs, _, h, w = x.size()
    x = x.view(bs, 1, h, w)

    # make NxN blocks out of image
    blocks: Tensor = F.unfold(
        x, kernel_size=(dct_size, dct_size), stride=(dct_size, dct_size)
    )  # shape (1, NxN, block_num)
    blocks = blocks.transpose(1, 2)
    blocks = blocks.view(
        bs, 1, -1, dct_size, dct_size
    )  # shape (bs, 1, block_num, N, N)

    # apply DCT transform
    coeffs: Final[Tensor] = _dct_matrix(
        dct_size, device=x.device, dtype=x.dtype
    )

    blocks = (
        coeffs @ blocks @ coeffs.t()
    )  # @ does operation on last 2 channels only

    # Reconstruct image
    blocks = blocks.reshape(bs, -1, dct_size**2)
    blocks = blocks.transpose(1, 2)
    blocks = F.fold(
        blocks,
        output_size=x.size()[-2:],
        kernel_size=(dct_size, dct_size),
        stride=(dct_size, dct_size),
    )
    return blocks.reshape(bs, 1, x.size(-2), x.size(-1))
