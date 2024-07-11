# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Code for generating saliency maps from images.

Much of this code was implemented by Google PAIR's `saliency library <https://pair-code.github.io/saliency/#home>`_.
"""

from typing import Any, Dict, Final, List, Literal, Optional

import numpy as np
import saliency.core as saliency
import torch
import torchvision
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import Module

from image_patriot.transform import as_ndarray, as_tensor
from image_patriot.typing import DeviceLike, ImageLike


class SaliencyMapGenerator(object):
    def call_model_function(
        self,
        images: Tensor,
        call_model_args: Optional[Dict[str, Any]] = None,
        expected_keys: Optional[
            List[Literal["INPUT_OUTPUT_GRADIENTS"]]
        ] = None,
    ):
        """Method used by the `saliency` module to run a model."""
        _images_ndarray: NDArray = np.array(images)
        _images_ndarray = _images_ndarray / 255
        _images_ndarray = np.transpose(_images_ndarray, (0, 3, 1, 2))

        _images: Final[Tensor] = torch.tensor(
            _images_ndarray,
            dtype=self._dtype,
            device=self._device,
            requires_grad=True,
        )

        if not isinstance(call_model_args, Dict):
            raise ValueError(f"received Nonetype invalid call_model_args")

        target_class_idx: Final[int] = call_model_args["class_idx"]
        output: Tensor = call_model_args["model"](_images)
        output: Tensor = torch.nn.Softmax(dim=1)(output)

        if (
            expected_keys is not None
            and saliency.base.INPUT_OUTPUT_GRADIENTS in expected_keys
        ):
            outputs = output[:, target_class_idx]
            grads = torch.autograd.grad(
                outputs, _images, grad_outputs=torch.ones_like(outputs)
            )
            grads = torch.movedim(grads[0], 1, 3)
            gradients = grads.detach().to("cpu").numpy()
            return {saliency.base.INPUT_OUTPUT_GRADIENTS: gradients}
        else:
            raise ValueError(
                f"{self.__class__.__name__}.call_model_function received unexpected keys {expected_keys}"
            )

    @staticmethod
    def _as_grayscale(image: NDArray) -> NDArray:
        """Makes `image` grayscale if it is not already."""
        if len(image.shape) > 2:
            attrs: NDArray = saliency.VisualizeImageGrayscale(image)
        else:
            attrs: NDArray = image

        return attrs

    def __init__(
        self,
        model: Module = torchvision.models.resnet34(
            weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1
        ),
        device: Optional[DeviceLike] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        """Creates a new `SaliencyMapGenerator` based on `model`'s saliency maps.

        :param model: the model to use to generate saliency maps. Defaults to resnet34. See information on the `Resnet architecture <https://arxiv.org/abs/1512.03385>`_ and the `dataset <https://ieeexplore.ieee.org/document/5206848>`_ used to train it.
        :param dtype: the dtype to use for the model and inputs. Defaults to torch's default dtype.
        :param device: the device to use for the model and inputs. Defaults to torch's default device.
        """
        if device is None:
            device = torch.get_default_device()
        if dtype is None:
            dtype = torch.get_default_dtype()

        self._model: Module = model.to(device=device, dtype=dtype)

        self._dtype: torch.dtype = dtype
        self._device: DeviceLike = device

    def _predict_class(self, x: ImageLike) -> int:
        """Predicts the class of `x` using the `SaliencyMapGenerator`'s model.

        :param x: the image to predict the class of. Can be a Pillow image, torch Tensor, or NDArray.

        :returns: the class of the image as predicted by the `SaliencyMapGenerator`'s model.
        """
        _x: Final[Tensor] = as_tensor(
            x, dtype=self._dtype, device=self._device
        )
        logits: Final[Tensor] = self._model(_x)
        return int(torch.argmax(logits, dim=1).item())

    def gradient(
        self,
        x: ImageLike,
        y: Optional[int] = None,
        smooth: bool = True,
        grayscale: bool = True,
    ) -> Tensor:
        """Implements the Vanilla and SmoothGrad method for saliency.

        Implements the `Vanilla <https://scholar.google.com/scholar?q=Visualizing+higher-layer+features+of+a+deep+network&btnG=&hl=en&as_sdt=0%2C22>`_ and `SmoothGrad <https://arxiv.org/abs/1706.03825>`_ methods for saliency maps using the `saliency` library. Returns an NDArray with dimensions (W H) if greyscale or (C W H) otherwise.

        :param x: a Pillow Image, NDArray, or torch Tensor representing the input. Should be in either (C, H, W) or (H, W, C) format if an NDArray or Tensor.
        :param y: optionally the class index of the image. If `None`, the generator's model will make a prediction and use its output as the class.
        :param smooth: `True` to enable gradient smoothing and `False` otherwise.
        :param grayscale: `True` to output the image as single-channel grayscale ((H, W)), and `False` otherwise ((C, H, W)). Defaults to `True`.

        :returns: a Tensor representing the computed saliency map with dimensions (H, W) if grayscale or (C, H, W) otherwise.

        :raises RuntimeError: `x` must represent exactly 1 image.
        """
        _image: NDArray = as_ndarray(x)
        if _image.shape[0] != 1:
            raise RuntimeError(
                f"Received x with multiple images ({_image.shape}). Consider using a for loop"
            )

        _image = _image.squeeze(0)

        if y is None:
            y = self._predict_class(_image)

        _image = np.transpose(_image, (1, 2, 0))

        saliency_map: saliency.GradientSaliency = saliency.GradientSaliency()
        if smooth:
            attrs: NDArray = saliency_map.GetSmoothedMask(
                _image,
                self.call_model_function,
                {"class_idx": y, "model": self._model},
            )
        else:
            attrs: NDArray = saliency_map.GetMask(
                _image,
                self.call_model_function,
                {"class_idx": y, "model": self._model},
            )

        if grayscale:
            return torch.from_numpy(SaliencyMapGenerator._as_grayscale(attrs))
        else:
            return torch.from_numpy(np.transpose(attrs, (2, 0, 1)))

    def integrated(
        self,
        x: ImageLike,
        y: Optional[int] = None,
        smooth: bool = True,
        grayscale: bool = True,
        x_steps: int = 25,
    ) -> Tensor:
        """Implements the Integrated method for saliency.

        Implements the `Integrated Gradients <https://arxiv.org/abs/1703.01365>`_ method for saliency maps using the `saliency` library. Returns an NDArray with dimensions (W H) if greyscale or (C W H) otherwise.

        :param x: a Pillow Image, NDArray, or torch Tensor representing the input. Should be in either (C, H, W) or (H, W, C) format if an NDArray or Tensor.
        :param y: optionally the class index of the image. If `None`, the generator's model will make a prediction and use its output as the class.
        :param smooth: `True` to enable gradient smoothing and `False` otherwise.
        :param grayscale: `True` to output the image as single-channel grayscale ((H, W)), and `False` otherwise ((C, H, W)). Defaults to `True`.
        :param x_steps: number of steps to take during the saliency integration. Defaults to `25`.

        :returns: a Tensor representing the computed saliency map with dimensions (H, W) if grayscale or (C, H, W) otherwise.

        :raises RuntimeError: `x` must represent exactly 1 image.
        """
        _image: NDArray = as_ndarray(x)
        if _image.shape[0] != 1:
            raise RuntimeError(
                f"Received x with multiple images ({_image.shape}). Consider using a for loop"
            )

        _image = _image.squeeze(0)

        if y is None:
            y = self._predict_class(_image)

        _image = np.transpose(_image, (1, 2, 0))

        baseline: Final[NDArray] = np.zeros(_image.shape)
        saliency_map: saliency.CoreSaliency = saliency.IntegratedGradients()
        if smooth:
            attrs: NDArray = saliency_map.GetSmoothedMask(
                _image,
                self.call_model_function,
                {"class_idx": y, "model": self._model},
                x_baseline=baseline,
                x_steps=x_steps,
            )
        else:
            attrs: NDArray = saliency_map.GetMask(
                _image,
                self.call_model_function,
                {"class_idx": y, "model": self._model},
                x_baseline=baseline,
                x_steps=x_steps,
            )

        if grayscale:
            return torch.from_numpy(SaliencyMapGenerator._as_grayscale(attrs))
        else:
            return torch.from_numpy(np.transpose(attrs, (2, 0, 1)))

    def xrai(
        self,
        x: ImageLike,
        y: Optional[int] = None,
        smooth: bool = False,  # TODO(Ezuharad): set back to `True` when `smooth=True` is fixed.
    ) -> Tensor:
        """Implements the XRAI method for saliency.

        Implements the `XRAI <https://arxiv.org/abs/1906.02825>`_ method for saliency maps using the `saliency` library. Returns an NDArray with dimensions (W H).

        :param x: a Pillow Image, NDArray, or torch Tensor representing the input. Should be in either (C, H, W) or (H, W, C) format if an NDArray or Tensor.
        :param y: optionally the class index of the image. If `None`, the generator's model will make a prediction and use its output as the class.
        :param smooth: `True` to enable gradient smoothing and `False` otherwise.

        :returns: a Tensor representing the computed saliency map with dimensions (W H).

        :raises RuntimeError: `x` must represent exactly 1 image.
        """
        _image: NDArray = as_ndarray(x)
        if _image.shape[0] != 1:
            raise RuntimeError(
                f"Received x with multiple images ({_image.shape}). Consider using a for loop"
            )
        _image = _image.squeeze(0)

        if y is None:
            y = self._predict_class(_image)

        _image = np.transpose(_image, (1, 2, 0))

        saliency_map: saliency.CoreSaliency = saliency.XRAI()
        if smooth:  # TODO(Ezuharad): something is wrong here; continues to crash if `smooth` is `True`.
            attrs: NDArray = saliency_map.GetSmoothedMask(
                _image,
                self.call_model_function,
                {"class_idx": y, "model": self._model},
            )
        else:
            attrs: NDArray = saliency_map.GetMask(
                _image,
                self.call_model_function,
                {"class_idx": y, "model": self._model},
            )

        return torch.from_numpy(attrs)

    def blur_integrated(
        self,
        x: ImageLike,
        y: Optional[int] = None,
        smooth: bool = True,
        grayscale: bool = True,
        batch_size: int = 20,
    ) -> Tensor:
        """Implements the Blur Integrated Gradients method for saliency.

        Implements the `Blur Integrated Gradients <https://arxiv.org/abs/2004.03383>`_ method for saliency maps using the `saliency` library. Returns an NDArray with dimensions (W H).

        :param x: a Pillow Image, NDArray, or torch Tensor representing the input. Should be in either (C, H, W) or (H, W, C) format if an NDArray or Tensor.
        :param y: optionally the class index of the image. If `None`, the generator's model will make a prediction and use its output as the class.
        :param smooth: `True` to enable gradient smoothing and `False` otherwise.
        :param grayscale: `True` to output the image as single-channel grayscale ((H, W)), and `False` otherwise ((C, H, W)). Defaults to `True`.
        :param batch_size: size of batches for the saliency calculation. Defaults to `25`.

        :returns: a Tensor representing the computed saliency map with dimensions (H, W) if grayscale or (C, H, W) otherwise.

        :raises RuntimeError: `x` must represent exactly 1 image.
        """
        _image: NDArray = as_ndarray(x)
        if _image.shape[0] != 1:
            raise RuntimeError(
                f"Received x with multiple images ({_image.shape}). Consider using a for loop"
            )
        _image = _image.squeeze(0)
        if y is None:
            y = self._predict_class(_image)

        _image = np.transpose(_image, (1, 2, 0))

        saliency_map: saliency.CoreSaliency = saliency.BlurIG()
        if smooth:
            attrs: NDArray = saliency_map.GetSmoothedMask(
                _image.copy(),
                self.call_model_function,
                {"class_idx": y, "model": self._model},
                batch_size=batch_size,
            )
        else:
            attrs: NDArray = saliency_map.GetMask(
                _image.copy(),
                self.call_model_function,
                {"class_idx": y, "model": self._model},
                batch_size=batch_size,
            )

        if grayscale:
            return torch.from_numpy(SaliencyMapGenerator._as_grayscale(attrs))
        else:
            return torch.from_numpy(np.transpose(attrs, (2, 0, 1)))
