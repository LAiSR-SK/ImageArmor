# 2023 Madrylab. Modified by Steven Chiacchira
"""Includes methods for adversarial attack on images with masks.

Currently included methods are:
- Projected gradient descent
"""
from typing import Final

import numpy as np
import torch
from torch import Tensor
from torch.nn import Module
from tqdm import tqdm


def latent_pgd(
    X: Tensor,
    model: Module,
    eps: float = 0.1,
    step_size: float = 0.015,
    iters: int = 40,
    clamp_min: float = 0,
    clamp_max: float = 1,
    mask: Tensor = None,
    device: str = "cuda",
) -> Tensor:
    """Creates an adversarial example within `eps` of `X` which maximizes the loss of the latent diffusion model `model`.

    :param X: the example to start with.
    :param model: the model to maximize the loss of.
    :param eps: the maximum l_infinity distance from `X` allowed.
    :param step_size: the size of steps to take during projected gradient descent.
    :param iters: the number of steps to take during projected gradient descent:
    :param clamp_min: the minimum value for elements of the adversarial example.
    :param clamp_max: the maximum value for elements of the adversarial example.
    :param mask: a mask with '1' where pixels can be edited and '0' otherwise.
    :param device: the device to use ('cuda' or 'cpu').

    :returns: an adversarial example within `eps` of `X` clamped to [`clamp_min`, `clamp_max`].
    """
    X_adv: Tensor = X.clone().detach() + (
        torch.rand(*X.shape) * 2 * eps - eps
    ).to(device)

    antimask: Tensor = X.clone().detach()
    antimask.requires_grad_ = False
    antimask *= torch.abs(mask - 1)

    progress: tqdm = tqdm(range(iters))

    for iter in progress:
        actual_step_size: Final[float] = (
            step_size - (step_size - step_size / 100) / iters * iter
        )

        X_adv.requires_grad_(True)

        loss: Final[Tensor] = (model(X_adv).latent_dist.mean).norm()

        progress.set_description(
            f"[Running latent PGD]: Loss {loss.item():.5f} | step size: {actual_step_size:.4}"
        )

        (grad,) = torch.autograd.grad(loss, [X_adv])

        X_adv: Tensor = X_adv - grad.detach().sign() * actual_step_size
        X_adv: Tensor = torch.minimum(torch.maximum(X_adv, X - eps), X + eps)
        X_adv.data = torch.clamp(X_adv, min=clamp_min, max=clamp_max)

        if mask is not None:
            X_adv = (X_adv * mask) + antimask

        X_adv.grad = None
        mask.grad = None
        antimask.grad = None

    return X_adv
