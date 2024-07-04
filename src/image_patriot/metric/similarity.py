# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Code for comparing the similarity between two images.

Currently implements the following measures using `skimage`:
- `Structural Similarity <https://ieeexplore.ieee.org/document/1284395/>`__ (SR).
- `Gradient Magnitude Similarity Deviation <https://arxiv.org/pdf/1308.3052/>`__ (GSMD).
- `Fréchet inception distance <https://arxiv.org/pdf/1706.08500.pdf/>`__ (FID).
- `DCT Subband Similarity index <https://ieeexplore.ieee.org/document/7351172/>`__ (DSS).
"""

import math
from typing import Final, Optional

import torch
import torchmetrics
from numpy.typing import NDArray
from skimage.metrics import structural_similarity
from torch import Tensor
from torch.nn import functional as F
from torchmetrics.image import VisualInformationFidelity
from torchmetrics.image.fid import FrechetInceptionDistance

import image_patriot.transform
from image_patriot.transform import (
    ColorConv,
    as_ndarray,
    as_tensor,
    channel_conv,
    gradient_kernel,
    rgb_to_yiq,
    sdsp,
    sdsp_filter,
)
from image_patriot.typing import DeviceLike, ImageLike
from image_patriot.util import (
    l2_norm,
    reduce_tensor,
)


def sr_similarity(image1: ImageLike, image2: ImageLike) -> float:
    """Gives the `Structural Similarity <https://ieeexplore.ieee.org/document/1284395/>`__ (SR) between two images. Implemented used `skimage`.

    :param image1: the first image to compare. Can be a Pillow image, torch Tensor, or NDArray.
    :param image2: the second image to compare. Can be a Pillow image, torch Tensor, or NDArray.

    :returns: the structural similarity between `image1` and `image2`.
    """
    # TODO(Ezuharad): vectorize
    _image1: Final[NDArray] = as_ndarray(image1).squeeze(0)
    _image2: Final[NDArray] = as_ndarray(image2).squeeze(0)

    return structural_similarity(
        _image1, _image2, data_range=1.0, channel_axis=0
    ).item()


def gsmd_similarity(
    reference: ImageLike, distortion: ImageLike, t: int = 170
) -> float:
    """Gives the `Gradient Magnitude Similarity Deviation <https://arxiv.org/pdf/1308.3052/>`__ (GSMD) between a reference image and a distortion.
    Implementation taken from `IQA-Optimization <https://github.com/dingkeyan93/IQA-optimization/blob/master/IQA_pytorch/GMSD.py/>`__ and `IQA-torch <https://github.com/chaofengc/IQA-PyTorch/blob/main/pyiqa/archs/gmsd_arch.py>`_.

    :param reference: the reference image to compare. Can be a PIllow image, torch Tensor, or NDArray.
    :param distortion: the distortion image to compare. Can be a Pillow image, torch Tensor, or NDArray.
    :param t: a numerical stability constant.

    :return: the GSMD score between `reference` and `distortion`.
    """
    # TODO(Ezuharad): vectorize
    _reference: Final[Tensor] = as_tensor(reference) * 255
    _distortion: Final[Tensor] = as_tensor(distortion) * 255

    _dtype: torch.dtype = _distortion.dtype
    _device: DeviceLike = _distortion.device

    n_channels: Final[int] = _distortion.shape[1]

    dx: Tensor = (Tensor([[1, 0, -1], [1, 0, -1], [1, 0, -1]]) / 3.0).to(
        dtype=_dtype, device=_device
    )
    dy: Tensor = (Tensor([[1, 1, 1], [0, 0, 0], [-1, -1, -1]]) / 3.0).to(
        dtype=_dtype, device=_device
    )

    dx = dx.unsqueeze(0).unsqueeze(0).repeat(n_channels, 1, 1, 1)
    dy = dy.unsqueeze(0).unsqueeze(0).repeat(n_channels, 1, 1, 1)

    avg_kernel: Final[Tensor] = (
        torch.ones(n_channels, 1, 2, 2).to(dtype=_dtype, device=_device) / 4.0
    )

    Y1: Final[Tensor] = F.conv2d(
        _distortion, avg_kernel, stride=2, padding=0, groups=n_channels
    )
    Y2: Final[Tensor] = F.conv2d(
        _reference, avg_kernel, stride=2, padding=0, groups=n_channels
    )

    IxY1: Final[Tensor] = F.conv2d(
        Y1, dx, stride=1, padding=1, groups=n_channels
    )
    IyY1: Final[Tensor] = F.conv2d(
        Y1, dy, stride=1, padding=1, groups=n_channels
    )
    gradientMap1: Final[Tensor] = torch.sqrt(IxY1**2 + IyY1**2 + 1e-12)

    IxY2: Final[Tensor] = F.conv2d(
        Y2, dx, stride=1, padding=1, groups=n_channels
    )
    IyY2: Final[Tensor] = F.conv2d(
        Y2, dy, stride=1, padding=1, groups=n_channels
    )
    gradientMap2: Final[Tensor] = torch.sqrt(IxY2**2 + IyY2**2 + 1e-12)

    quality_map: Final[Tensor] = (2 * gradientMap1 * gradientMap2 + t) / (
        gradientMap1**2 + gradientMap2**2 + t
    )
    score: Final[Tensor] = torch.std(
        quality_map.view(quality_map.shape[0], -1), dim=1
    )

    return score.item()


def psnr_similarity(
    x: ImageLike,
    y: ImageLike,
    reduction: str = "mean",
    convert_to_greyscale: bool = False,
) -> float:
    """Computes the `Peak Signal-to-Noise Ratio <https://en.wikipedia.org/wiki/Peak_signal-to-noise_ratio/>`__ (PSNR).
    Supports both greyscale and color images with RGB channel order.
    Implementation taken from `piq <https://github.com/photosynthesis-team/piq/blob/master/piq/psnr.py/>`__.

    :param x: An input image. Can be a torch Tensor, Pillow Image, or NDArray.
    :param y: A target image. Can be a torch Tensor, Pillow Image, or NDArray.
    :param reduction: Specifies the reduction type:
        ``'none'`` | ``'mean'`` | ``'sum'``. Default:``'mean'``
    :param convert_to_greyscale: Convert RGB image to YIQ format and computes PSNR
        only on luminance channel if `True`. Compute on all 3 channels otherwise.

    :returns: the PSNR index of similarity between two images.
    """
    # Convert inputs to PyTorch tensors if they're not already
    # TODO(Ezuharad): vectorize
    _x: Tensor = as_tensor(x)
    _y: Tensor = as_tensor(y)

    # Constant for numerical stability
    EPS: Final[float] = 1e-8

    if (_x.size(1) == 3) and convert_to_greyscale:
        # Convert RGB image to YIQ and take luminance: Y = 0.299 R + 0.587 G + 0.114 B
        rgb_to_grey: Final[Tensor] = torch.tensor([0.299, 0.587, 0.114]).view(
            1, -1, 1, 1
        )
        _x: Tensor = torch.sum(_x * rgb_to_grey, dim=1, keepdim=True)
        _y: Tensor = torch.sum(_y * rgb_to_grey, dim=1, keepdim=True)

    mse: Final[Tensor] = torch.mean((_x - _y) ** 2, dim=[1, 2, 3])
    score: Final[Tensor] = -10 * torch.log10(mse + EPS)
    if reduction == "none":
        return score.item()
    elif reduction == "mean":
        return score.mean(dim=0).item()
    elif reduction == "sum":
        return score.sum(dim=0).item()
    else:
        raise ValueError(
            f"image_patriot.similarity.psnr_similarity received invalid reduction {reduction}. Expected one of {'none', 'mean', 'sum'}"
        )


def fid_similarity(
    fake: ImageLike, real: ImageLike, feature: int = 64
) -> float:
    """Computes the `Fréchet inception distance <https://arxiv.org/pdf/1706.08500.pdf/>`__ (FID).
    Supports both greyscale and color images with RGB channel order.
    Implementation taken from `torcheval <https://pytorch.org/torcheval/main/generated/torcheval.metrics.FrechetInceptionDistance.html>`__.

    :param fake: an input image. Can be a torch Tensor, Pillow Image, or NDArray.
    :param real: a target image. Can be a torch Tensor, Pillow Image, or NDArray.
    :param feature: the layer of the `inceptionv3 <https://en.wikipedia.org/wiki/Inceptionv3/>`__ model to use for extraction. Can be any of {64, 192, 768, 2048}. Defaults to `64`.

    :returns: the FID index of similarity between two images.
    """
    # TODO(Ezuharad): vectorize
    _fake: Tensor = as_tensor(fake).squeeze(0)
    _real: Tensor = as_tensor(real).squeeze(0)

    # Check if images are grayscale (i.e., have one channel)
    if _fake.shape[1] == 1:
        _fake = _fake.repeat(1, 3, 1, 1)
    if _real.shape[1] == 1:
        _real = _real.repeat(1, 3, 1, 1)

    fid: Final[torchmetrics.Metric] = FrechetInceptionDistance(feature)

    # Update FID with images
    fid.update((_fake * 255).to(torch.uint8), real=False)
    fid.update((_real * 255).to(torch.uint8), real=True)

    fid_score: Final[Tensor] = fid.compute()

    return fid_score.item()


def vif_similarity(image1: ImageLike, image2: ImageLike) -> float:
    """Compute `Visual Information Fidelity <https://ieeexplore.ieee.org/abstract/document/1576816/>`__ (VIF).
    Supports both greyscale and color images with RGB channel order.
    Implementation taken from `torchmetrics <https://lightning.ai/docs/torchmetrics/stable/image/visual_information_fidelity.html/>`__.

    :param image1: an input image. Can be a torch Tensor, Pillow Image, or NDArray.
    :param image2: a target image. Can be a torch Tensor, Pillow Image, or NDArray.

    :returns: the VIF Index of similarity between two images.
    """
    # TODO(Ezuharad): vectorize
    _image1: Final[Tensor] = as_tensor(image1).squeeze(0)
    _image2: Final[Tensor] = as_tensor(image2).squeeze(0)
    return VisualInformationFidelity()(_image1, _image2)


def dss_similarity(
    x: ImageLike,
    y: ImageLike,
    reduction: str = "mean",
    dct_size: int = 8,
    sigma_weight: float = 1.55,
    kernel_size: int = 3,
    sigma_similarity: float = 1.5,
    percentile: float = 0.05,
) -> float:
    """Computes the `DCT Subband Similarity index <https://ieeexplore.ieee.org/document/7351172/>`__ (DSS) for a batch of images.
    Implementation taken from `piqa <https://github.com/photosynthesis-team/piq/blob/master/piq/dss.py#L181/>`__
    :param x An input image. Can be a torch Tensor, Pillow Image, or NDArray.
    :param y An input image. Can be a torch Tensor, Pillow Image, or NDArray.
    :reduction Specifies the reduction type as ``'none'`` | ``'mean'`` | ``'sum'``. Defaults to ``'mean'``.
    :param dct_size: Size of blocks in 2D Discrete Cosine Transform. DCT sizes must be in (0, input size].
    :param sigma_weight: STD of gaussian that determines the proportion of weight given to low freq and high freq. Defaults to 1.55.
    :param kernel_size: Size of gaussian kernel for computing subband similarity. Kernels size must be in (0, input size]. Defaults to 3.
    :param sigma_similarity: the standard deviation of gaussian kernel for computing subband similarity. Defaults to 1.55
    :param percentile: % in (0, 1] of the worst similarity scores which should be kept. Defaults to 0.05

    :raises ValueError: `sigma_weight` must be nonzero.
    :raises ValueError: `sigma_similarity` must be nonzero.
    :raises ValueError: `percentile` must be in the range (0, 1].

    :returns: DSS Index of similarity between two images. Will be in the range [0, 1].

    """
    # TODO(Ezuharad: vectorize)
    _x: Tensor = as_tensor(x).squeeze(0)
    _y: Tensor = as_tensor(y).squeeze(0)
    if sigma_weight == 0:
        raise ValueError(
            "image_patriot.similarity.dss_similarity received zero-valued sigma_weight"
        )
    if sigma_similarity == 0:
        raise ValueError(
            "image_patriot.similarity.dss_similarity received zero-valued sigma_similarity"
        )
    if percentile < 0 or percentile > 1:
        raise ValueError(
            f"image_patriot.similarity.dss_similarity received percentile {percentile} (must be in the range (0, 1]"
        )

    for size in (dct_size, kernel_size):
        if size <= 0 or size > min(_x.size(-1), _x.size(-2)):
            raise ValueError(
                "DCT and kernels sizes must be included in (0, input size]"
            )

    # Rescale to [0, 255] range, because all constant are calculated for this factor
    _x = _x * 255
    _y = _y * 255

    num_channels = _x.size(1)

    # Use luminance channel in case of RGB images (Y from YIQ or YCrCb)
    if num_channels == 3:
        x_lum: Tensor = rgb_to_yiq(_x)[:, :1]
        y_lum: Tensor = rgb_to_yiq(_y)[:, :1]
    else:
        x_lum: Tensor = _x
        y_lum: Tensor = _y

    # Crop images size to the closest multiplication of `dct_size`
    rows, cols = x_lum.size()[-2:]
    rows = dct_size * (rows // dct_size)
    cols = dct_size * (cols // dct_size)
    x_lum = x_lum[:, :, 0:rows, 0:cols]
    y_lum = y_lum[:, :, 0:rows, 0:cols]

    # Channel decomposition for both images by `dct_size`x`dct_size` 2D DCT
    bs, _, h, w = x_lum.size()
    dct_x = x_lum.view(bs, 1, h, w)

    # make NxN blocks out of image
    blocks: Tensor = F.unfold(
        dct_x, kernel_size=(dct_size, dct_size), stride=(dct_size, dct_size)
    )  # shape (1, NxN, block_num)
    blocks = blocks.transpose(1, 2)
    blocks = blocks.view(
        bs, 1, -1, dct_size, dct_size
    )  # shape (bs, 1, block_num, N, N)

    # apply DCT transform
    p: Tensor = torch.arange(
        1, dct_size, device=dct_x.device, dtype=dct_x.dtype
    ).reshape((dct_size - 1, 1))
    q: Tensor = torch.arange(
        1, 2 * dct_size, 2, device=dct_x.device, dtype=dct_x.dtype
    )
    coeffs: Tensor = torch.cat(
        (
            math.sqrt(1 / dct_size)
            * torch.ones(
                (1, dct_size), device=dct_x.device, dtype=dct_x.dtype
            ),
            math.sqrt(2 / dct_size)
            * torch.cos(math.pi / (2 * dct_size) * p * q),
        ),
        0,
    )
    blocks = (
        coeffs @ blocks @ coeffs.t()
    )  # @ does operation on last 2 channels only

    # Reconstruct image
    blocks = blocks.reshape(bs, -1, dct_size**2)
    blocks = blocks.transpose(1, 2)
    blocks = F.fold(
        blocks,
        output_size=dct_x.size()[-2:],
        kernel_size=(dct_size, dct_size),
        stride=(dct_size, dct_size),
    )
    decomp = blocks.reshape(bs, 1, dct_x.size(-2), dct_x.size(-1))
    dct_x = decomp
    # Channel decomposition for both images by `dct_size`y`dct_size` 2D DCT
    bs, _, h, w = y_lum.size()
    dct_y = y_lum.view(bs, 1, h, w)

    # Create a Gaussian window that will be used to weight subbands scores
    coords: Tensor = torch.arange(
        1, dct_size + 1, dtype=_x.dtype, device=_x.device
    )
    weight: Tensor = (coords - 0.5) ** 2
    weight = (
        -(weight.unsqueeze(0) + weight.unsqueeze(1)) / (2 * sigma_weight**2)
    ).exp()

    # Compute similarity between each subband in img1 and img2
    subband_sim_matrix: Tensor = torch.zeros(
        (_x.size(0), dct_size, dct_size), device=_x.device
    )
    threshold: Final[float] = 1e-2
    for m in range(dct_size):
        for n in range(dct_size):
            first_term: Final[bool] = m == 0 and n == 0  # boolean

            # Skip subbands with very small weight
            if weight[m, n] < threshold:
                weight[m, n] = 0
                continue

            # `c` takes value of DC or AC coefficient depending on stage
            dc_coeff, ac_coeff = (1000, 300)
            c = dc_coeff if first_term else ac_coeff

            # Compute local variance
            coords = torch.arange(
                kernel_size, dtype=dct_x.dtype, device=dct_x.device
            )
            coords -= (kernel_size - 1) / 2.0

            g: Tensor = coords**2
            g = (
                -(g.unsqueeze(0) + g.unsqueeze(1)) / (2 * sigma_similarity**2)
            ).exp()

            g /= g.sum()

            kernel: Tensor = g.unsqueeze(0)
            kernel = kernel.view(1, 1, kernel_size, kernel_size)

            mu_x: Tensor = F.conv2d(
                dct_x[:, :, m::dct_size, n::dct_size],
                kernel,
                padding=kernel_size // 2,
            )
            mu_y: Tensor = F.conv2d(
                dct_y[:, :, m::dct_size, n::dct_size],
                kernel,
                padding=kernel_size // 2,
            )

            sigma_xx: Tensor = (
                F.conv2d(
                    dct_x[:, :, m::dct_size, n::dct_size]
                    * dct_x[:, :, m::dct_size, n::dct_size],
                    kernel,
                    padding=kernel_size // 2,
                )
                - mu_x**2
            )
            sigma_yy: Tensor = (
                F.conv2d(
                    dct_y[:, :, m::dct_size, n::dct_size]
                    * dct_y[:, :, m::dct_size, n::dct_size],
                    kernel,
                    padding=kernel_size // 2,
                )
                - mu_y**2
            )

            sigma_xx[sigma_xx < 0] = 0
            sigma_yy[sigma_yy < 0] = 0
            left_term: Tensor = (2 * torch.sqrt(sigma_xx * sigma_yy) + c) / (
                sigma_xx + sigma_yy + c
            )

            # Spatial pooling of worst scores
            percentile_index: int = round(
                percentile * (left_term.size(-2) * left_term.size(-1))
            )
            sorted_left: Tensor = torch.sort(
                left_term.flatten(start_dim=1)
            ).values
            similarity: Tensor = torch.mean(
                sorted_left[:, :percentile_index], dim=1
            )

            # For DC, multiply by a right term
            if first_term:
                sigma_xy: Tensor = (
                    F.conv2d(
                        dct_x[:, :, m::dct_size, n::dct_size]
                        * dct_y[:, :, m::dct_size, n::dct_size],
                        kernel,
                        padding=kernel_size // 2,
                    )
                    - mu_x * mu_y
                )
                right_term: Tensor = (sigma_xy + c) / (
                    torch.sqrt(sigma_xx * sigma_yy) + c
                )
                sorted_right: Tensor = torch.sort(
                    right_term.flatten(start_dim=1)
                ).values
                similarity *= torch.mean(
                    sorted_right[:, :percentile_index], dim=1
                )
            subband_sim_matrix[:, m, n] = similarity

    # Weight subbands similarity scores
    eps: float = torch.finfo(weight.dtype).eps
    similarity_scores: Tensor = torch.sum(
        subband_sim_matrix * (weight / (torch.sum(weight)) + eps), dim=[1, 2]
    )

    # TODO(Aibak): Is there a reason this does not use `image_patriot.util.reduce_tenosr`?
    if reduction == "none":
        dss_val: Tensor = similarity_scores
    elif reduction == "mean":
        dss_val = similarity_scores.mean(dim=0)
    elif reduction == "sum":
        dss_val = _x.sum(dim=0)
    else:
        raise ValueError(
            f"image_patriot.similarity.dss_similarity received unknown reduction {reduction}. Expected one of {'none', 'mean', 'sum'}"
        )
    return dss_val.item()


def vsi(
    x: Tensor,
    y: Tensor,
    chromatic: bool = True,
    downsample: bool = True,
    kernel: Optional[Tensor] = None,
    reduction: str = "mean",
    **kwargs,
) -> Tensor:
    """Computes the Visual Saliency-based Index https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=8515201`__ (VSI) for image quality assessment.

    :param x: Input image tensor.
    :param y: Target image tensor.
    :param chromatic: Boolean flag to indicate if chromatic conversion is needed. Defaults to True.
    :param downsample: Boolean flag to indicate if downsampling is needed. Defaults to True.
    :param kernel: Optional kernel tensor. If None, a gradient kernel is used.
    :param reduction: Specifies the reduction to apply to the output. Defaults to 'mean'.
    :param kwargs: Additional keyword arguments.

    :returns: The VSI index of similarity between two images.
    """
    if kernel is None:
        # To get the Scharr kernel <https://wikipedia.org/wiki/Scharr_operator>_.
        scharr_kernel = torch.outer(
            torch.tensor([3.0, 10.0, 3.0]) / 16,
            torch.tensor([1.0, 0.0, -1.0]),
        )
        kernel = gradient_kernel(scharr_kernel)

    convert = ColorConv("RGB", "LMN" if chromatic else "L")
    value_range: float = kwargs.get("value_range", 1.0)

    # Downsample
    if downsample:
        x = image_patriot.transform.downsample(x, 256)
        y = image_patriot.transform.downsample(y, 256)

    # Visual saliency
    filtr = sdsp_filter(x)

    vs_x = sdsp(x, filtr, value_range)
    vs_y = sdsp(y, filtr, value_range)

    # RGB to L(MN)
    x = convert(x)
    y = convert(y)

    # VSI
    c1: float = 1.27
    c2: float = 386 / 255**2
    c3: float = 130 / 255**2
    alpha: float = 0.4
    beta: float = 0.02
    c2 *= value_range**2
    c3 *= value_range**2

    l_x, l_y = x[:, :1], y[:, :1]

    # Visual saliency similarity
    vs_m = torch.max(vs_x, vs_y)
    s_vs = (2 * vs_x * vs_y + c1) / (vs_x**2 + vs_y**2 + c1)

    # Gradient magnitude similarity
    pad = kernel.shape[-1] // 2

    g_x = l2_norm(channel_conv(l_x, kernel, padding=pad), dim=1)
    g_y = l2_norm(channel_conv(l_y, kernel, padding=pad), dim=1)

    s_g = (2 * g_x * g_y + c2) / (g_x**2 + g_y**2 + c2)

    # Chrominance similarity
    if x.shape[1] == 3:
        mn_x, mn_y = x[:, 1:], y[:, 1:]

        s_c = (2 * mn_x * mn_y + c3) / (mn_x**2 + mn_y**2 + c3)
        s_c = s_c.prod(dim=1)

        s_c = torch.complex(s_c, torch.zeros_like(s_c))
        s_c_beta = (s_c**beta).real

        s_vs = s_vs * s_c_beta

    # Visual Saliency-based Index
    s = s_vs * s_g**alpha
    vsi = (s * vs_m).sum(dim=(-1, -2)) / vs_m.sum(dim=(-1, -2))
    return reduce_tensor(vsi, reduction)


def haar_psi(
    x: Tensor,
    y: Tensor,
    chromatic: bool = True,
    downsample: bool = True,
    reduction: str = "mean",
    **kwargs,
) -> Tensor:  # TODO(Aibak): Add docstrings
    # Convert the color space of the input images
    convert = ColorConv("RGB", "YIQ" if chromatic else "Y")
    value_range = kwargs.get("value_range", 1.0)

    # Downsample the input images if required
    if downsample:
        x = F.avg_pool2d(x, 2, ceil_mode=True)
        y = F.avg_pool2d(y, 2, ceil_mode=True)

    # Convert the color space of the input images
    x = convert(x)
    y = convert(y)

    # Constants for the calculation
    n_kernels: int = 3  # Number of kernels
    c: float = 30 / 255**2  # Constant for the gradient similarity calculation
    alpha: float = 4.2  # Constant for the sigmoid function
    c *= value_range**2  # Adjust the constant 'c' based on the value range

    # Separate the Y channel from the input images
    y_x, y_y = x[:, :1], y[:, :1]

    # List to store the gradient similarities
    gs = []

    # Loop over the number of kernels
    for j in range(1, n_kernels + 1):
        kernel_size = int(2**j)  # Size of the kernel

        # Calculate the Haar wavelet kernel
        haar_kernel = torch.outer(
            torch.ones(kernel_size) / kernel_size,
            torch.tensor([1.0, -1.0]).repeat_interleave(kernel_size // 2),
        )

        # Apply the gradient to the Haar wavelet kernel
        kernel = gradient_kernel(haar_kernel).to(x.device)

        # Apply the Haar filter (gradient)
        pad = kernel_size // 2
        g_x = channel_conv(y_x, kernel, padding=pad)[..., 1:, 1:].abs()
        g_y = channel_conv(y_y, kernel, padding=pad)[..., 1:, 1:].abs()

        # Calculate the gradient similarity and add it to the list
        if j < n_kernels:
            gs.append((2 * g_x * g_y + c) / (g_x**2 + g_y**2 + c))
        else:
            gs.append(g_x)
            gs.append(g_y)

    # Calculate the local similarities
    ls = torch.stack(gs[:-2], dim=-1).mean(dim=-1)  # (N, 2, H, W)

    # Calculate the weights
    w = torch.maximum(gs[-2], gs[-1])  # (N, 2, H, W)

    # If the input images have 3 channels (RGB)
    if x.shape[1] == 3:
        # Separate the IQ channels from the input images
        iq_x, iq_y = x[:, 1:], y[:, 1:]

        # Apply the mean filter to the IQ channels
        m_x = F.avg_pool2d(iq_x, 2, stride=1, padding=1)[..., 1:, 1:].abs()
        m_y = F.avg_pool2d(iq_y, 2, stride=1, padding=1)[..., 1:, 1:].abs()

        # Calculate the chromatic similarities
        cs = (2 * m_x * m_y + c) / (m_x**2 + m_y**2 + c)

        # Calculate the local similarities
        ls = torch.cat(
            (ls, cs.mean(dim=1, keepdim=True)), dim=1
        )  # (N, 3, H, W)

        # Calculate the weights
        w = torch.cat((w, w.mean(dim=1, keepdim=True)), dim=1)  # (N, 3, H, W)

    # Apply the sigmoid function to the local similarities
    hs = torch.sigmoid(ls * alpha)

    # Calculate the HaarPSI
    hpsi = (hs * w).sum(dim=(-1, -2, -3)) / w.sum(dim=(-1, -2, -3))
    hpsi_l = (torch.logit(hpsi) / alpha) ** 2

    # Return the reduced tensor
    return reduce_tensor(hpsi_l, reduction)
