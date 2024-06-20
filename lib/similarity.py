# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Code for comparing the similarity between two images.

Currently implements the following measures using `skimage`:
- `Structural Similarity <https://ieeexplore.ieee.org/document/1284395>`_ (SR).
- `Gradient Magnitude Similarity Deviation <https://arxiv.org/pdf/1308.3052>`_ (GSMD).
"""
import torch
from torch.nn import functional as F
from torch import Tensor
from lib.typing import DeviceLike, ImageLike
from lib.util import as_ndarray, as_tensor
from typing import Final
from numpy.typing import NDArray
from skimage.metrics import structural_similarity
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image import VisualInformationFidelity
import torch.fft as fft
from torch import nn
import math
from util import rgb_to_yiq
from util import gradient_kernel
from util import filter_grid
from util import channel_conv
from util import ColorConv
from util import scharr_kernel
from util import log_gabor
from util import l2_norm
from util import downsample
from util import reduce_tensor

def sr_similarity(image1: ImageLike, image2: ImageLike) -> float:
    """Gives the `Structural Similarity <https://ieeexplore.ieee.org/document/1284395/>`_ (SR) between two images. Implemented used `skimage`.

    :param image1: the first image to compare. Can be a Pillow image, torch Tensor, or NDArray.
    :param image2: the second image to compare. Can be a Pillow image, torch Tensor, or NDArray.

    :returns: the structural similarity between `image1` and `image2`.
    """
    _image1: Final[NDArray] = as_ndarray(image1)
    _image2: Final[NDArray] = as_ndarray(image2)

    return structural_similarity(
        _image1, _image2, data_range=1.0, channel_axis=0
    ).item()


def gsmd_similarity(reference: ImageLike, distortion: ImageLike, t: int = 170) -> float:
    """Gives the `Gradient Magnitude Similarity Deviation <https://arxiv.org/pdf/1308.3052>`_ (GSMD) between a reference image and a distortion.
    Implementation taken from `IQA-Optimization<https://github.com/dingkeyan93/IQA-optimization/blob/master/IQA_pytorch/GMSD.py>`_ and `IQA-torch <https://github.com/chaofengc/IQA-PyTorch/blob/main/pyiqa/archs/gmsd_arch.py>`_.
    
    :param reference: the reference image to compare. Can be a PIllow image, torch Tensor, or NDArray. 
    :param distortion: the distortion image to compare. Can be a Pillow image, torch Tensor, or NDArray.
    :param t: a numerical stability constant.

    :return: the GSMD score between `reference` and `distortion`.
    """
    _reference: Tensor = as_tensor(reference, batched=True) * 255
    _distortion: Tensor = as_tensor(distortion, batched=True) * 255

    _dtype: torch.dtype = _distortion.dtype
    _device: DeviceLike = _distortion.device

    n_channels: Final[int] = _distortion.shape[1]

    dx: Tensor = (Tensor([[1, 0, -1], [1, 0, -1], [1, 0, -1]]) / 3.0).to(dtype=_dtype, device=_device)
    dy: Tensor = (Tensor([[1, 1, 1], [0, 0, 0], [-1, -1, -1]]) / 3.0).to(dtype=_dtype, device=_device)
    
    dx = dx.unsqueeze(0).unsqueeze(0).repeat(n_channels, 1, 1, 1)
    dy = dy.unsqueeze(0).unsqueeze(0).repeat(n_channels, 1, 1, 1)

    avg_kernel: Final[Tensor] = torch.ones(n_channels, 1, 2, 2).to(dtype=_dtype, device=_device) / 4.0

    Y1: Final[Tensor] = F.conv2d(_distortion, avg_kernel, stride=2, padding=0, groups=n_channels)
    Y2: Final[Tensor] = F.conv2d(_reference, avg_kernel, stride=2, padding=0, groups=n_channels)

    IxY1: Final[Tensor] = F.conv2d(Y1, dx, stride=1, padding=1, groups=n_channels)
    IyY1: Final[Tensor] = F.conv2d(Y1, dy, stride=1, padding=1, groups=n_channels)
    gradientMap1: Final[Tensor] = torch.sqrt(IxY1**2 + IyY1**2 + 1e-12)

    IxY2: Final[Tensor] = F.conv2d(Y2, dx, stride=1, padding=1, groups=n_channels)
    IyY2: Final[Tensor] = F.conv2d(Y2, dy, stride=1, padding=1, groups=n_channels)
    gradientMap2: Final[Tensor] = torch.sqrt(IxY2**2 + IyY2**2 + 1e-12)

    quality_map: Final[Tensor] = (2 * gradientMap1 * gradientMap2 + t) / (gradientMap1**2 + gradientMap2**2 + t)
    score: Final[Tensor] = torch.std(quality_map.view(quality_map.shape[0], -1), dim=1)

    return score.item()


def psnr_similarity(x: ImageLike, 
         y: ImageLike, 
         reduction: str = 'mean', 
         convert_to_greyscale: bool = False) -> torch.Tensor:
    """Compute `Peak Signal-to-Noise Ratio <https://en.wikipedia.org/wiki/Peak_signal-to-noise_ratio>`_ (PSNR).
    Supports both greyscale and color images with RGB channel order.
    Implementation taken from `piq<https://github.com/photosynthesis-team/piq/blob/master/piq/psnr.py>`_.

    :param x: An input image. Can be a torch Tensor, Pillow Image, or NDArray.
    :param y: A target image. Can be a torch Tensor, Pillow Image, or NDArray.
    :param reduction: Specifies the reduction type:
        ``'none'`` | ``'mean'`` | ``'sum'``. Default:``'mean'``
    :param convert_to_greyscale: Convert RGB image to YIQ format and computes PSNR
        only on luminance channel if `True`. Compute on all 3 channels otherwise.

    :returns: the PSNR index of similarity between two images.
    """
    # Convert inputs to PyTorch tensors if they're not already
    _x: Tensor = as_tensor(x, batched=True)
    _y: Tensor = as_tensor(y, batched=True)
      
    # Constant for numerical stability
    EPS: Final[float] = 1e-8

    if (_x.size(1) == 3) and convert_to_greyscale:
        # Convert RGB image to YIQ and take luminance: Y = 0.299 R + 0.587 G + 0.114 B
        rgb_to_grey: Final[Tensor] = torch.tensor([0.299, 0.587, 0.114]).view(1, -1, 1, 1)
        _x: Tensor = torch.sum(_x * rgb_to_grey, dim=1, keepdim=True)
        _y: Tensor = torch.sum(_y * rgb_to_grey, dim=1, keepdim=True)

    mse: Final[Tensor] = torch.mean((_x - _y) ** 2, dim=[1, 2, 3])
    score: Final[Tensor] = - 10 * torch.log10(mse + EPS)
    if reduction == 'none':
        return score
    elif reduction == 'mean':
        return score.mean(dim=0)
    elif reduction == 'sum':
        return score.sum(dim=0)
    else:
        raise ValueError(f"lib::similarity::psnr_similarity received invalid reduction {reduction}. Expected one of {'none', 'mean', 'sum'}")



def fid_similarity(fake: ImageLike,
                 real: ImageLike) -> float:
    """Compute `Fréchet inception distance <https://arxiv.org/pdf/1706.08500.pdf>`_ (FID).
    Supports both greyscale and color images with RGB channel order.
    Implementation taken from `torcheval<https://pytorch.org/torcheval/main/generated/torcheval.metrics.FrechetInceptionDistance.html>`_.

    :param fake: an input image. Can be a torch Tensor, Pillow Image, or NDArray.
    :param real: a target image. Can be a torch Tensor, Pillow Image, or NDArray.

    :returns: the FID Index of similarity between two images.
    """
    _fake: Tensor = as_tensor(fake)
    _real: Tensor = as_tensor(real)
    
    # Check if images are grayscale (i.e., have one channel)
    if _fake.shape[1] == 1:
        _fake = _fake.repeat(1, 3, 1, 1)
    if _real.shape[1] == 1:
        _real = _real.repeat(1, 3, 1, 1)

  
    fid: Final[FrechetInceptionDistance] = FrechetInceptionDistance(64)
    
    # Update FID with images
    fid.update((_fake * 255).to(torch.uint8), real=False)
    fid.update((_real * 255).to(torch.uint8), real=True)

    fid_score: Final[Tensor] = fid.compute()

    return fid_score.item()


def vif_similarity(image1:ImageLike,
                  image2:ImageLike) -> float:
    """Compute `Visual Information Fidelity <https://ieeexplore.ieee.org/abstract/document/1576816>`_ (VIF).
    Supports both greyscale and color images with RGB channel order.
    Implementation taken from `torchmetrics<https://lightning.ai/docs/torchmetrics/stable/image/visual_information_fidelity.html>`_.

    :param image1: an input image. Can be a torch Tensor, Pillow Image, or NDArray.
    :param image2: a target image. Can be a torch Tensor, Pillow Image, or NDArray.

    :returns: the VIF Index of similarity between two images.
    """
    vif = VisualInformationFidelity()
    _image1 = as_tensor(image1)
    _image2 = as_tensor(image2)
    score = vif(_image1, _image2)

    return score

def dss_similarity(x: ImageLike,
        y: ImageLike,
        reduction: str = 'mean',
        dct_size: int = 8,
        sigma_weight: float = 1.55, kernel_size: int = 3,
        sigma_similarity: float = 1.5, percentile: float = 0.05) -> float:
    """Compute `DCT Subband Similarity index <https://ieeexplore.ieee.org/document/7351172>`_ (DSS) for a batch of images.
        Implementation taken from `piqa<https://github.com/photosynthesis-team/piq/blob/master/piq/dss.py#L181>`_
        :param x An input image. Can be a torch Tensor, Pillow Image, or NDArray.
        :param y An input image. Can be a torch Tensor, Pillow Image, or NDArray.
        :reduction Specifies the reduction type:
            ``'none'`` | ``'mean'`` | ``'sum'``. Default:``'mean'``
        :param dct_size: Size of blocks in 2D Discrete Cosine Transform. DCT sizes must be in (0, input size].
        :param sigma_weight: STD of gaussian that determines the proportion of weight given to low freq and high freq.
            Default: 1.55
        :param kernel_size: Size of gaussian kernel for computing subband similarity. Kernels size must be in (0, input size].
            Default: 3
        :param sigma_similarity: the standard deviation of gaussian kernel for computing subband similarity. Default: 1.55
        :param percentile: % in (0, 1] of the worst similarity scores which should be kept. Default: 0.05

        :raises ValueError: `sigma_weight` must be nonzero.
        :raises ValueError: `sigma_similarity` must be nonzero.
        :raises ValueError: `percentile` must be in the range (0, 1].

        :returns: DSS Index of similarity between two images. Will be in the range [0, 1].
    
    """
    _x: Tensor = as_tensor(x)
    _y: Tensor = as_tensor(y)
    if sigma_weight == 0:
        raise ValueError('lib::similarity::dss_similarity received zero-valued sigma_weight')
    if sigma_similarity == 0:
            raise ValueError('lib::similarity::dss_similarity received zero-valued sigma_similarity')
    if percentile not in range(1):
        raise ValueError(f'lib::similarity::dss_similarity received percentile {percentile} (must be in the range (0, 1])')


    for size in (dct_size, kernel_size):
        if size <= 0 or size > min(_x.size(-1), _x.size(-2)):
            raise ValueError('DCT and kernels sizes must be included in (0, input size]')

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
    blocks: Tensor = F.unfold(dct_x, kernel_size=(dct_size, dct_size), stride=(dct_size, dct_size))  # shape (1, NxN, block_num)
    blocks = blocks.transpose(1, 2)
    blocks = blocks.view(bs, 1, -1, dct_size, dct_size)  # shape (bs, 1, block_num, N, N)

    # apply DCT transform
    p: Tensor = torch.arange(1, dct_size, device=dct_x.device, dtype=dct_x.dtype).reshape((dct_size - 1, 1))
    q: Tensor = torch.arange(1, 2 * dct_size, 2, device=dct_x.device, dtype=dct_x.dtype)
    coeffs: Tensor = torch.cat((
        math.sqrt(1 / dct_size) * torch.ones((1, dct_size), device=dct_x.device, dtype=dct_x.dtype),
        math.sqrt(2 / dct_size) * torch.cos(math.pi / (2 * dct_size) * p * q)), 0)
    blocks = coeffs @ blocks @ coeffs.t()  # @ does operation on last 2 channels only

    # Reconstruct image
    blocks = blocks.reshape(bs, -1, dct_size ** 2)
    blocks = blocks.transpose(1, 2)
    blocks = F.fold(blocks, output_size=dct_x.size()[-2:], kernel_size=(dct_size, dct_size), stride=(dct_size, dct_size))
    decomp = blocks.reshape(bs, 1, dct_x.size(-2), dct_x.size(-1))
    dct_x = decomp
    # Channel decomposition for both images by `dct_size`y`dct_size` 2D DCT
    bs, _, h, w = y_lum.size()
    dct_y = y_lum.view(bs, 1, h, w)

    # Create a Gaussian window that will be used to weight subbands scores
    coords: Tensor = torch.arange(1, dct_size + 1, dtype=_x.dtype, device=_x.device)
    weight: Tensor = (coords - 0.5) ** 2
    weight = (- (weight.unsqueeze(0) + weight.unsqueeze(1)) / (2 * sigma_weight ** 2)).exp()

    # Compute similarity between each subband in img1 and img2
    subband_sim_matrix: Tensor = torch.zeros((_x.size(0), dct_size, dct_size), device=_x.device)
    threshold: Final[float] = 1e-2
    for m in range(dct_size):
        for n in range(dct_size):
            first_term: Final[bool] = (m == 0 and n == 0)  # boolean

            # Skip subbands with very small weight
            if weight[m, n] < threshold:
                weight[m, n] = 0
                continue

            # `c` takes value of DC or AC coefficient depending on stage
            dc_coeff, ac_coeff = (1000, 300)
            c = dc_coeff if first_term else ac_coeff

            # Compute local variance
            coords = torch.arange(kernel_size, dtype=dct_x.dtype, device=dct_x.device)
            coords -= (kernel_size - 1) / 2.

            g: Tensor = coords ** 2
            g = (- (g.unsqueeze(0) + g.unsqueeze(1)) / (2 * sigma_similarity ** 2)).exp()

            g /= g.sum()

            kernel: Tensor = g.unsqueeze(0)
            kernel = kernel.view(1, 1, kernel_size, kernel_size)
            
            mu_x: Tensor = F.conv2d(dct_x[:, :, m::dct_size, n::dct_size], kernel, padding=kernel_size // 2)
            mu_y: Tensor = F.conv2d(dct_y[:, :, m::dct_size, n::dct_size], kernel, padding=kernel_size // 2)

            sigma_xx: Tensor = F.conv2d(dct_x[:, :, m::dct_size, n::dct_size] * dct_x[:, :, m::dct_size, n::dct_size], kernel, padding=kernel_size // 2) - mu_x ** 2
            sigma_yy: Tensor = F.conv2d(dct_y[:, :, m::dct_size, n::dct_size] * dct_y[:, :, m::dct_size, n::dct_size], kernel, padding=kernel_size // 2) - mu_y ** 2

            sigma_xx[sigma_xx < 0] = 0
            sigma_yy[sigma_yy < 0] = 0
            left_term: Tensor = (2 * torch.sqrt(sigma_xx * sigma_yy) + c) / (sigma_xx + sigma_yy + c)

            # Spatial pooling of worst scores
            percentile_index: int = round(percentile * (left_term.size(-2) * left_term.size(-1)))
            sorted_left: Tensor = torch.sort(left_term.flatten(start_dim=1)).values
            similarity: Tensor = torch.mean(sorted_left[:, :percentile_index], dim=1)

            # For DC, multiply by a right term
            if first_term:
                sigma_xy: Tensor = F.conv2d(dct_x[:, :, m::dct_size, n::dct_size] * dct_y[:, :, m::dct_size, n::dct_size], kernel, padding=kernel_size // 2) - mu_x * mu_y
                right_term: Tensor = ((sigma_xy + c) / (torch.sqrt(sigma_xx * sigma_yy) + c))
                sorted_right: Tensor = torch.sort(right_term.flatten(start_dim=1)).values
                similarity *= torch.mean(sorted_right[:, :percentile_index], dim=1)
            subband_sim_matrix[:, m, n] = similarity

            

    # Weight subbands similarity scores
    eps: float = torch.finfo(weight.dtype).eps
    similarity_scores: Tensor = torch.sum(subband_sim_matrix * (weight / (torch.sum(weight)) + eps), dim=[1, 2])

    if reduction == 'none':
        dss_val: Tensor = similarity_scores
    elif reduction == 'mean':
        dss_val = similarity_scores.mean(dim=0)
    elif reduction == 'sum':
        dss_val = _x.sum(dim=0)
    else:
        raise ValueError(f"lib::similarity::dss_similarity received unknown reduction {reduction}. Expected one of {'none', 'mean', 'sum'}")
    return dss_val.item()

class FSIM(nn.Module):
    """Measures the FSIM between an input and a target fsim<https://ieeexplore.ieee.org/document/5705575>_.
       Implementation taken from `piqa<https://github.com/photosynthesis-team/piq/blob/master/piq/fsim.py#L181>`_

       :param x: An input image. Can be a torch Tensor, Pillow Image, or NDArray.
       :param y: An input image. Can be a torch Tensor, Pillow Image, or NDArray.
       :param kernel_size: The size of the Gaussian kernel.
       :param downsample: reduce the resoultion to 255.
       :param reduction: pick the wanet center tend.  
       
       :returns: The fsim  index of similarity betwenn images.
    """

    def __init__(
        self,
        chromatic: bool = True,
        downsample: bool = True,
        kernel: Tensor = None,
        reduction: str = 'mean',
        **kwargs,
    ):
        super().__init__()

        if kernel is None:
            kernel = gradient_kernel(scharr_kernel())

        self.register_buffer('kernel', kernel)
        self.convert = ColorConv('RGB', 'YIQ' if chromatic else 'Y')
        self.downsample = downsample
        self.reduction = reduction
        self.value_range = kwargs.get('value_range', 1.0)
        self.kwargs = kwargs

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        
        """
            :param x: An input tensor, :math:`(N, 3, H, W)`.
            :param y: A target tensor, :math:`(N, 3, H, W)`.

            :return The FSIM vector, :math:`(N,)` or :math:`()` depending on `reduction`.
        """
        # Downsample
        if self.downsample:
            x = downsample(x, 256)
            y = downsample(y, 256)

        # RGB to Y(IQ)
        x = self.convert(x)
        y = self.convert(y)

        # Phase congruency####################
        scales: int = 4
        orientations: int = 4
        wavelength: float = 6.0
        factor: float = 2.0
        sigma_f: float = 0.5978  # -log(0.55)
        sigma_theta: float = 0.6545
        r, theta = filter_grid(x)

        # Low-pass filter
        lowpass = 1 / (1 + (r / 0.45) ** (2 * 15))

        # Radial
        radial = []

        for i in range(scales):
            f_0 = 1 / (wavelength * factor ** i)
            lg = log_gabor(r, f_0, sigma_f)
            radial.append(lg)

        radial = torch.stack(radial)

        # Angular
        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)

        theta_j = math.pi * torch.arange(orientations).to(x) / orientations
        theta_j = theta_j.reshape(orientations, 1, 1)

        ## Measure (theta - theta_j) in the sine/cosine domains
        ## to prevent wrap-around errors
        delta_sin = sin_theta * theta_j.cos() - cos_theta * theta_j.sin()
        delta_cos = cos_theta * theta_j.cos() + sin_theta * theta_j.sin()
        delta_theta = torch.atan2(delta_sin, delta_cos)

        angular = torch.exp(-delta_theta ** 2 / (2 * sigma_theta ** 2))

        # Combination
        filters = lowpass * radial[:, None] * angular[None, :]
        # Phase congruency for x tensor
        k = 2.0
        rescale = 1.7
        eps= 1e-8
        _x = x[:, :1] * (255 / self.value_range)

        # Filters
        _M_hat = filters
        _M = fft.ifft2(_M_hat).real

        # Even & odd (real and imaginary) responses
        _eo = fft.ifft2(fft.fft2(_x)[:, None] * _M_hat)

        # Expected E^2
        _A = _eo.abs()
        _A2 = _A[:, 0].square()
        _median_A2 = _A2.flatten(-2).median(dim=-1).values
        _expect_A2 = _median_A2 / math.log(2)

        _expect_M2_hat = _M_hat[0].square().mean(dim=(-1, -2))
        _expect_MiMj = (_M[:, None] * _M[None, :]).sum(dim=(0, 1, 3, 4))

        _expect_E2 = _expect_A2 * _expect_MiMj / _expect_M2_hat

        # Threshold
        _sigma_G = _expect_E2.sqrt()
        _mu_R = _sigma_G * math.sqrt(math.pi / 2)
        _sigma_R = _sigma_G * math.sqrt(2 - math.pi / 2)

        _T = _mu_R + k * _sigma_R
        _T = _T / rescale  # empirical rescaling
        _T = _T[..., None, None]

        # Phase deviation
        _fh = _eo.sum(dim=1, keepdim=True)
        _fh = _fh / (_fh.abs() + eps)

        dot = _eo.real * _fh.real + _eo.imag * _fh.imag
        cross = _eo.real * _fh.imag - _eo.imag * _fh.real

        _E = (dot - cross.abs()).sum(dim=1)

        pc_x = (_E - _T).relu().sum(dim=1) / (_A.sum(dim=(1, 2)) + eps)
        # Phase congruency for y tensor
        k = 2.0
        rescale = 1.7
        eps= 1e-8
        _x = y[:, :1] * (255 / self.value_range)

        # Filters
        _M_hat = filters
        _M = fft.ifft2(_M_hat).real

        # Even & odd (real and imaginary) responses
        _eo = fft.ifft2(fft.fft2(_x)[:, None] * _M_hat)

        # Expected E^2
        _A = _eo.abs()
        _A2 = _A[:, 0].square()
        _median_A2 = _A2.flatten(-2).median(dim=-1).values
        _expect_A2 = _median_A2 / math.log(2)

        _expect_M2_hat = _M_hat[0].square().mean(dim=(-1, -2))
        _expect_MiMj = (_M[:, None] * _M[None, :]).sum(dim=(0, 1, 3, 4))

        _expect_E2 = _expect_A2 * _expect_MiMj / _expect_M2_hat

        # Threshold
        _sigma_G = _expect_E2.sqrt()
        _mu_R = _sigma_G * math.sqrt(math.pi / 2)
        _sigma_R = _sigma_G * math.sqrt(2 - math.pi / 2)

        _T = _mu_R + k * _sigma_R
        _T = _T / rescale  # empirical rescaling
        _T = _T[..., None, None]

        # Phase deviation
        _fh = _eo.sum(dim=1, keepdim=True)
        _fh = _fh / (_fh.abs() + eps)

        dot = _eo.real * _fh.real + _eo.imag * _fh.imag
        cross = _eo.real * _fh.imag - _eo.imag * _fh.real

        _E = (dot - cross.abs()).sum(dim=1)

        # Phase congruency
        pc_y = (_E - _T).relu().sum(dim=1) / (_A.sum(dim=(1, 2)) + eps)

        # FSIM Math
        kernel = self.kernel
        value_range: float = 1.0
        t1: float = 0.85
        t2: float = 160 / 255 ** 2
        t3: float = 200 / 255 ** 2
        t4: float = 200 / 255 ** 2
        lmbda: float = 0.03
        t2 *= value_range ** 2
        t3 *= value_range ** 2
        t4 *= value_range ** 2
        y_x, y_y = x[:, :1], y[:, :1]

        # Phase congruency similarity
        pc_m = torch.max(pc_x, pc_y)
        s_pc = (2 * pc_x * pc_y + t1) / (pc_x ** 2 + pc_y ** 2 + t1)

        # Gradient magnitude similarity
        pad = kernel.shape[-1] // 2
        g_x = l2_norm(channel_conv(y_x, kernel, padding=pad), dim=1)
        g_y = l2_norm(channel_conv(y_y, kernel, padding=pad), dim=1)
        s_g = (2 * g_x * g_y + t2) / (g_x ** 2 + g_y ** 2 + t2)

        # Chrominance similarity
        s_l = s_pc * s_g

        if x.shape[1] == 3:
            i_x, i_y = x[:, 1], y[:, 1]
            q_x, q_y = x[:, 2], y[:, 2]
            s_i = (2 * i_x * i_y + t3) / (i_x ** 2 + i_y ** 2 + t3)
            s_q = (2 * q_x * q_y + t4) / (q_x ** 2 + q_y ** 2 + t4)
            s_iq = s_i * s_q
            s_iq = torch.complex(s_iq, torch.zeros_like(s_iq))
            s_iq_lambda = (s_iq ** lmbda).real
            s_l = s_l * s_iq_lambda

        # Feature similarity
        fs = (s_l * pc_m).sum(dim=(-1, -2)) / pc_m.sum(dim=(-1, -2))
        fs_before_reduction = fs
        return reduce_tensor(fs_before_reduction, self.reduction)


class HaarPSI(nn.Module):
    """Measures the HaarPSI between an input and a target; smaller result indicate higher difference <2018 IEEE High Performance extreme Computing Conference (HPEC). IEEE. 2018, pp. 1-6>_.
        The implementation has been taken from piqa<https://github.com/francois-rozet/piqa/blob/master/piqa/haarpsi.py>_

        :param chromatic: Whether to use the chromatic channels (IQ) or not.
        :param downsample: Whether downsampling is enabled or not.
        :param reduction: Specifies the reduction to apply to the output:
            `'none'`, `'mean'` or `'sum'`.
        :param kwargs: Keyword arguments passed to :func:`haarpsi`.

        :return the HaarPSI index of similarity between two tensors.
    """

    def __init__(
        self,
        chromatic: bool = True,
        downsample: bool = True,
        reduction: str = 'mean',
        **kwargs,
    ):
        super().__init__()

        self.convert = ColorConv('RGB', 'YIQ' if chromatic else 'Y')
        self.downsample = downsample
        self.reduction = reduction
        self.value_range = kwargs.get('value_range', 1.0)
        self.kwargs = kwargs

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        """
            :param x: An input tensor, :math:`(N, 3, H, W)`.
            :param y:A target tensor, :math:`(N, 3, H, W)`.

        
            :return The HaarPSI vector, :math:`(N,)` or :math:`()` depending on `reduction`.
        """

        # Downsample
        if self.downsample:
            x = F.avg_pool2d(x, 2, ceil_mode=True)
            y = F.avg_pool2d(y, 2, ceil_mode=True)

        # RGB to Y(IQ)
        x = self.convert(x)
        y = self.convert(y)

        # Needed for the calculation
        n_kernels: int = 3
        value_range: float = 1.0
        c: float = 30 / 255 ** 2
        alpha: float = 4.2
        c *= value_range ** 2

        # Y
        y_x, y_y = x[:, :1], y[:, :1]

        ## Gradient similarity(ies)
        gs = []

        for j in range(1, n_kernels + 1):
            kernel_size = int(2 ** j)
            # calculating the haar_kernel
            haar_kernel = torch.outer(
             torch.ones(kernel_size) / kernel_size,
            torch.tensor([1.0, -1.0]).repeat_interleave(kernel_size // 2))
            ### Haar wavelet kernel
            kernel = gradient_kernel(haar_kernel).to(x.device)

            ### Haar filter (gradient)
            pad = kernel_size // 2

            g_x = channel_conv(y_x, kernel, padding=pad)[..., 1:, 1:].abs()
            g_y = channel_conv(y_y, kernel, padding=pad)[..., 1:, 1:].abs()

            if j < n_kernels:
                gs.append((2 * g_x * g_y + c) / (g_x ** 2 + g_y ** 2 + c))
            else:
                gs.append(g_x)
                gs.append(g_y)

        ## Local similarity(ies)
        ls = torch.stack(gs[:-2], dim=-1).mean(dim=-1)  # (N, 2, H, W)

        ## Weight(s)
        w = torch.maximum(gs[-2], gs[-1])  # (N, 2, H, W)

        # IQ
        if x.shape[1] == 3:
            iq_x, iq_y = x[:, 1:], y[:, 1:]

            ## Mean filter
            m_x = F.avg_pool2d(iq_x, 2, stride=1, padding=1)[..., 1:, 1:].abs()
            m_y = F.avg_pool2d(iq_y, 2, stride=1, padding=1)[..., 1:, 1:].abs()

            ## Chromatic similarity(ies)
            cs = (2 * m_x * m_y + c) / (m_x ** 2 + m_y ** 2 + c)

            ## Local similarity(ies)
            ls = torch.cat((ls, cs.mean(dim=1, keepdim=True)), dim=1)  # (N, 3, H, W)

            ## Weight(s)
            w = torch.cat((w, w.mean(dim=1, keepdim=True)), dim=1)  # (N, 3, H, W)

        # HaarPSI
        hs = torch.sigmoid(ls * alpha)
        hpsi = (hs * w).sum(dim=(-1, -2, -3)) / w.sum(dim=(-1, -2, -3))
        hpsi_l = (torch.logit(hpsi) / alpha) ** 2

        return reduce_tensor(hpsi_l, self.reduction)




