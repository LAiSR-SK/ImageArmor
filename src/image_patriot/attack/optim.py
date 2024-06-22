# (c) 2023 MadryLab and (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)

"""Includes methods for adversarial attack on images with masks.

Currently included methods are:
- Projected gradient descent
"""

from typing import Final, Optional

import torch
from torch import Tensor
from tqdm import tqdm
from image_patriot.attack.objective import ObjectiveFunction
from image_patriot.typing import DeviceLike, ImageLike
from image_patriot.util import as_tensor

def pgd(
    X: ImageLike,
    objective: ObjectiveFunction,
    eps: float = 0.1,
    step_size: float = 0.015,
    iters: int = 40,
    clamp_min: float = 0,
    clamp_max: float = 1,
    mask: Optional[Tensor] = None,
    device: Optional[DeviceLike] = None,
    dtype: Optional[torch.dtype] = None,
    minimize: bool = True,
) -> Tensor:
    """Creates an adversarial example within `eps` of `X` by iteratively subtracting (minimize=True) or adding (minimize=False) the gradients obtained by `grad_calc` from `X`.

    :param X: the example to start with. Can be a Pillow image, torch Tensor, or NDArray.
    :param grad_calc: an ObjectiveFunction object.
    :param eps: the maximum l_infinity distance from `X` allowed.
    :param step_size: the size of steps to take during projected gradient descent.
    :param iters: the number of steps to take during projected gradient descent:
    :param clamp_min: the minimum value for elements of the adversarial example.
    :param clamp_max: the maximum value for elements of the adversarial example.
    :param mask: a mask with '1' where pixels can be edited and '0' otherwise.
    :param device: the device to use ('cuda' or 'cpu'). Defaults to torch's default device.
    :param dtype: the torch dtype to use for the adversarial example. Should be the same as any models used to create `grad_calc`. Defaults to torch's default dtype.  
    :param minimize: `True` to minimize the objective expressed by `grad_calc`, and `False` to maximize.

    :raises RuntimeError: cuda is required to run this optimizer.

    :returns: an adversarial example within `eps` of `X` clamped to [`clamp_min`, `clamp_max`].
    """
    if device is None:
        device = torch.get_default_device()

    if dtype is None:
        dtype = torch.get_default_dtype()

    if not torch.cuda.is_available():
        raise RuntimeError("image_patriot.optim.pgd requires cuda!")

    _X: Tensor = as_tensor(X, batched=True, dtype=dtype, device='cuda')

    with torch.autocast(
        "cuda"
    ):  # something is wrong with the model and this autocast fixes it
        X_adv: Tensor = _X + (
            torch.rand(*_X.shape) * 2 * eps - eps
        ).to("cuda")

        progress: tqdm = tqdm(range(iters))

        for iter in progress:
            actual_step_size: Final[float] = (
                step_size - (step_size - step_size / 100) / iters * iter
            )

            X_adv.requires_grad_(True)

            objective(X_adv)

            loss: Final[Tensor] = objective.value()
            grad: Final[Tensor] = objective.x_grad()

            progress.set_description(
                f"[Running PGD]: Loss {loss.item():.5f} | step size: {actual_step_size:.4}"
            )

            if minimize:
                X_adv: Tensor = X_adv - grad.sign() * actual_step_size
            else:
                X_adv: Tensor = X_adv + grad.sign() * actual_step_size

            X_adv: Tensor = torch.minimum(
                torch.maximum(X_adv, _X - eps), _X + eps
            )
            X_adv.data = torch.clamp(X_adv, min=clamp_min, max=clamp_max)

            X_adv.grad = None

            if mask is not None:
                X_adv = (X_adv * mask) + ((1 - mask) * _X)

                X_adv.grad = None
                mask.grad = None

        return X_adv
