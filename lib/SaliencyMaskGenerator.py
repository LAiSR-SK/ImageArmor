# 2024 Steven Chiacchira
from typing import Dict, Final, Tuple, Union

import numpy as np
import saliency.core as saliency
import torch
import torchvision.transforms as transforms
from numpy import array
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor
from torch.nn import Module

from lib.utils import array_to_pillow


class SaliencyMaskGenerator(object):
    """Object for generating masks from saliency maps."""

    @staticmethod
    def make_PIL_image(
        image: Union[array, Tensor, Image.Image]
    ) -> Image.Image:
        if isinstance(image, Image.Image):
            _image: Image.Image = image.copy().convert("rgb")
            return _image

        if isinstance(image, Tensor):
            _image: NDArray = image.detach().cpu().clone().numpy()
        elif isinstance(image, np.ndarray):
            _image: NDArray = np.copy(image)
        else:
            raise TypeError(
                f"SaliencyMaskGenerator::make_PIL_image received invalid type for image {type(image)}"
            )

        return array_to_pillow(_image)

    @staticmethod
    def call_model_function(
        images: Tensor, call_model_args=None, expected_keys=None
    ):
        """Method used by the `saliency` module to run a model."""
        images: Tensor = SaliencyMaskGenerator._preprocess(images)
        target_class_idx: Final[int] = call_model_args["class_idx"]

        output: Tensor = call_model_args["model"](images)
        output: Tensor = torch.nn.Softmax(dim=1)(output)

        if saliency.base.INPUT_OUTPUT_GRADIENTS in expected_keys:
            outputs = output[:, target_class_idx]
            grads = torch.autograd.grad(
                outputs, images, grad_outputs=torch.ones_like(outputs)
            )
            grads = torch.movedim(grads[0], 1, 3)
            gradients = grads.detach().to("cpu").numpy()
            return {saliency.base.INPUT_OUTPUT_GRADIENTS: gradients}
        else:
            raise ValueError(
                f"SaliencyMaskGenerator::call_model_function received unexpected keys {expected_keys}"
            )

    @staticmethod
    def _preprocess(image: NDArray) -> NDArray:
        image = np.array(image)
        image = image / 255
        image = np.transpose(image, (0, 3, 1, 2))
        image = torch.tensor(image, dtype=torch.float64).to("cuda")

        return image.requires_grad_(True)

    @staticmethod
    def mask_from_percentile(sal: NDArray, percentile: float) -> NDArray:
        """Generates a mask keeping the top `percentile` percent of the array.

        :param sal: a saliency map to generate a mask from.
        :param percentile: the percent of the saliency map to keep in the mask. Should be in the range [0, 1].

        :returns: a numpy array of the same shape as `sal` with `percentile` percent of the array 1s and the rest 0s.
        """
        _percentile: Final[float] = np.percentile(sal, int(percentile * 100))

        mask: NDArray = np.zeros(sal.shape)
        mask[(sal >= _percentile).nonzero()] = 1

        return mask

    @staticmethod
    def _postprocess(sal: NDArray, percentile: float) -> NDArray:
        if len(sal.shape) > 2:
            attrs: NDArray = saliency.VisualizeImageGrayscale(sal)
        else:
            attrs: NDArray = sal

        mask: NDArray = SaliencyMaskGenerator.mask_from_percentile(
            attrs, percentile
        )

        return mask

    def __init__(self, model: Module) -> None:
        """Creates a new `SaliencyMaskGenerator` based on `model`'s saliency maps.

        :param model: the model to use to generate saliency maps.
        """
        self._model: Module = model

    def grad(
        self,
        x: Union[Image.Image, NDArray, Tensor],
        y: int,
        percentile: float,
        smooth: bool = True,
    ) -> array:
        _image: Image.Image = SaliencyMaskGenerator.make_PIL_image(x)
        _image = _image.astype(np.float32)
        _image: NDArray = SaliencyMaskGenerator._preprocess(_image)

        saliency_map: saliency.GradientSaliency = saliency.GradientSaliency()
        if smooth:
            attrs: NDArray = saliency_map.GetSmoothedMask(
                _image,
                SaliencyMaskGenerator.call_model_function,
                {"class_idx": y, "model": self._model},
            )
        else:
            attrs: NDArray = saliency_map.GetMask(
                _image,
                SaliencyMaskGenerator.call_model_function,
                {"class_idx": y, "model": self._model},
            )

        return SaliencyMaskGenerator._postprocess(attrs, percentile)

    def integrated(
        self,
        x: Union[Image.Image, NDArray, Tensor],
        y: int,
        percentile: float,
        x_steps: int = 25,
        smooth: bool = True,
    ) -> NDArray:
        _image: Image.Image = SaliencyMaskGenerator.make_PIL_image(x)
        _image = _image.astype(np.float32)

        baseline: Final[NDArray] = np.zeros(_image.shape)
        saliency_map: saliency.IntegratedGradients = (
            saliency.IntegratedGradients()
        )
        if smooth:
            attrs: NDArray = saliency_map.GetSmoothedMask(
                _image,
                SaliencyMaskGenerator.call_model_function,
                {"class_idx": y, "model": self._model},
                x_baseline=baseline,
                x_steps=x_steps,
            )
        else:
            attrs: NDArray = saliency_map.GetMask(
                _image,
                SaliencyMaskGenerator.call_model_function,
                {"class_idx": y, "model": self._model},
                x_baseline=baseline,
                x_steps=x_steps,
            )

        return SaliencyMaskGenerator._postprocess(attrs, percentile)

    def xrai(
        self,
        x: Union[Image.Image, NDArray, Tensor],
        y: int,
        percentile: float,
        smooth: bool = True,
    ) -> NDArray:
        _image: Image.Image = SaliencyMaskGenerator.make_PIL_image(x)
        _image = _image.astype(np.float32)

        saliency_map: saliency.GradientSaliency = saliency.XRAI()
        if smooth:
            attrs: NDArray = saliency_map.GetSmoothedMask(
                _image,
                SaliencyMaskGenerator.call_model_function,
                {"class_idx": y, "model": self._model},
            )
        else:
            attrs: NDArray = saliency_map.GetMask(
                _image,
                SaliencyMaskGenerator.call_model_function,
                {"class_idx": y, "model": self._model},
            )

        return SaliencyMaskGenerator._postprocess(attrs, percentile)

    def blur_integrated(
        self,
        x: Union[Image.Image, NDArray, Tensor],
        y: int,
        percentile: float,
        batch_size: int = 20,
        smooth: bool = True,
    ) -> NDArray:
        _image: Image.Image = SaliencyMaskGenerator.make_PIL_image(x)
        _image: NDArray = np.asarray(_image).astype(np.float64)

        saliency_map: saliency.GradientSaliency = saliency.BlurIG()
        if smooth:
            attrs: NDArray = saliency_map.GetSmoothedMask(
                _image,
                SaliencyMaskGenerator.call_model_function,
                {"class_idx": y, "model": self._model},
                batch_size=batch_size,
            )
        else:
            print(_image.dtype)
            attrs: NDArray = saliency_map.GetMask(
                _image,
                SaliencyMaskGenerator.call_model_function,
                {"class_idx": y, "model": self._model},
                batch_size=batch_size,
            )

        return SaliencyMaskGenerator._postprocess(attrs, percentile)
