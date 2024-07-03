# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Module implementing objective functions for attacking latent diffusion models.

Currently implements:
- The distance between the encodings of two images
- The distance between the decodings of the encodings of two images.
"""

from abc import ABC, abstractmethod
from typing import Final, Optional

import torch
from diffusers import DiffusionPipeline
from torch import Tensor

from image_patriot.attack.metric import distance
from image_patriot.transform import as_tensor
from image_patriot.typing import ImageLike, MetricLike


class ObjectiveFunction(ABC):
    """Abstract class for defining objective functions."""

    _x_grad: Optional[Tensor]
    _value: Optional[Tensor]

    @abstractmethod
    def __init__(self) -> None:
        """Initializes the objective function."""
        raise NotImplementedError("image_patriot.attack.objective.ObjectiveFunction.__init__ is abstract!")

    @abstractmethod
    def __call__(self, x: Tensor) -> None:
        """Runs the objective function on `x`.

        :param x: the `Tensor` to measure with this objective function.
        """
        raise NotImplementedError("image_patriot.attack.objective.ObjectiveFunction.__call__ is abstract!")

    def x_grad(self) -> Tensor:
        """Returns the gradient of the computed objective function with respect to `x` passed in `__call__`.

        :raises RuntimeError: `__call__` must be called before accessing `x_grad()`.

        :returns: the gradient of the computed objective function with respect to `x` passed in `__call__`.
        """
        if self._x_grad is None:
            raise RuntimeError(
                f"image_patriot.attack.objective.{self.__class__.__name__}.__call__ must be called before accessing x_grad()"
            )
        return self._x_grad

    def value(self) -> Tensor:
        """Returns the computed value of the objective function given `x` passed in `__call__`.

        :raises RuntimeError: `__call__` must be called before accessing `value()`.

        :returns: the computed objective value with respect to `x` passed in `__call__`.
        """
        if self._value is None:
            raise RuntimeError(
                f"image_patriot.attack.objective.{self.__class__.__name__}.__call__ must be called before accessing value()"
            )
        return self._value


class EncodedDist(ObjectiveFunction):
    """ObjectiveFunction for measuring the distance between a sample `Tensor` encoded with a latent diffusion model's encoder and a similarly encoded target Image."""

    def __init__(
        self,
        model: DiffusionPipeline,
        target: Optional[ImageLike] = None,
        metric: MetricLike = 2.0,
        sample: bool = False,
    ):
        """Initializes the objective function.

        :param model: the latent diffusion model to use for encoding.
        :param target: an image to be encoded and measured against. Defaults to the theoretical image yielding the zero vector as an encoding.
        :param metric: the metric to use for measuring the distance between the encodings. Defaults to the l2-norm (Euclidean distance). See `image_patriot.attack.metric.MetricEnum` for a list of supported metrics.
        :param sample: `True` to use monte carlo sampling to yield the encodings of `target` and the sample passed in `__call__` and `False` to use the mean encoding. Defaults to `False`.
        """
        self._model: Final[DiffusionPipeline] = model
        self._metric: Final[MetricLike] = metric
        self._target: Optional[ImageLike] = target

        self._sample: Final[bool] = sample

        self._x_grad: Optional[Tensor] = None
        self._value: Optional[Tensor] = None

    def __call__(self, x: Tensor) -> None:
        """Measures the value of the objective function and its gradient with respect to `x`. Must be called before `x_grad()` or `value()`

        :param x: a tensor which is first encoded, then used in the distance measurement to the encoding of `target` passed in `__init__`.
        """
        x.requires_grad_(True)
        if self._sample:
            _encoded: Tensor = self._model.vae.encode(x).latent_dist.sample()
        else:
            _encoded: Tensor = self._model.vae.encode(x).latent_dist.mean

        if self._target is None:
            _target: Tensor = torch.zeros(
                _encoded.shape, dtype=_encoded.dtype, device=_encoded.device
            )
        elif self._sample:
            _target_tensor: Tensor = as_tensor(
                self._target,
                batched=True,
                dtype=_encoded.dtype,
                device=_encoded.device,
            )
            _target: Tensor = self._model.vae.encode(
                _target_tensor
            ).latent_dist.sample()
        else:
            _target_tensor: Tensor = as_tensor(
                self._target,
                batched=True,
                dtype=_encoded.dtype,
                device=_encoded.device,
            )
            _target: Tensor = self._model.vae.encode(
                _target_tensor
            ).latent_dist.mean

        loss: Final[Tensor] = Tensor(
            distance(_encoded, _target, self._metric, output_tensor=True)
        )

        (grad,) = torch.autograd.grad(loss, [x])

        self._x_grad = grad
        self._value = loss


class DecodedDist(ObjectiveFunction):
    def __init__(
        self,
        model: DiffusionPipeline,
        target: Optional[Tensor] = None,
        metric: MetricLike = 2.0,
        sample: bool = True,
    ):
        """Initializes the objective function.

        :param model: the latent diffusion model to use for autoencoding.
        :param target: an image to be encoded and measured against. Defaults to a black image.
        :param metric: the metric to use for measuring the distance between the outputs of `model`'s autoencoder. Defaults to the l2-norm (Euclidean distance). See `image_patriot.attack.metric.MetricEnum` for a list of supported metrics.
        :param sample: `True` to use monte carlo sampling to yield the outputs of `model` given `target` and the sample passed in `__call__` and `False` to use the mean autoencodings. Defaults to `False`.
        """
        self._model: Final[DiffusionPipeline] = model
        self._metric: Final[MetricLike] = metric
        self._target: Optional[ImageLike] = target

        self._sample: Final[bool] = sample

        self._x_grad: Optional[Tensor] = None
        self._value: Optional[Tensor] = None

    def __call__(self, x: Tensor) -> None:
        """Measures the value of the objective function and its gradient with respect to `x`. Must be called before `x_grad()` or `value()`

        :param x: a tensor which is autoencoded, then used in the distance measurement to the `target` passed in `__init__`.
        """
        x.requires_grad_(True)
        if self._sample:
            _decoded: Tensor = self._model.vae(x).sample
        else:
            _encoded: Final[Tensor] = self._model.vae.encode(
                x
            ).latent_dist.mean
            _decoded: Tensor = self._model.vae.decode(_encoded).sample

        if self._target is None:
            _target: Tensor = torch.zeros(
                _decoded.shape, dtype=_decoded.dtype, device=_decoded.device
            )
        else:
            _target: Tensor = as_tensor(
                self._target,
                batched=True,
                dtype=_decoded.dtype,
                device=_decoded.device,
            )

        loss: Final[Tensor] = Tensor(
            distance(_decoded, _target, self._metric, output_tensor=True)
        )

        (grad,) = torch.autograd.grad(loss, [x])

        self._x_grad = grad
        self._value = loss
