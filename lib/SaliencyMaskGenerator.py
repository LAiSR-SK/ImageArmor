# 2024 Steven Chiacchira
from typing import Dict, Final, Tuple, Union

import numpy as np
import saliency.core as saliency
import torch
import torchvision.transforms as transforms
from numpy import array
from torch import Tensor
from torch.nn import Module

from lib.utils import array_to_pillow


class SaliencyMaskGenerator(object):
    """Object for generating masks from saliency maps."""

    @staticmethod
    def call_model_function(
        images: Tensor, call_model_args=None, expected_keys=None
    ):
        """Method used by the `saliency` module to run a model."""
        images = np.array(images)
        images = images / 255
        images = torch.tensor(images).to("cuda", dtype=torch.float64)
        images = images.permute((0, 3, 1, 2))
        images = images.requires_grad_(True)
        target_class_idx = call_model_args["class_idx_str"]
        model = call_model_args["model"]

        output = model(images)
        output = torch.nn.Softmax(dim=1)(output)
        if saliency.base.INPUT_OUTPUT_GRADIENTS in expected_keys:
            outputs = output[:, target_class_idx]
            grads = torch.autograd.grad(
                outputs, images, grad_outputs=torch.ones_like(outputs)
            )
            grads = torch.movedim(grads[0], 1, 3)
            gradients = grads.detach().to("cpu").numpy()
            return {saliency.base.INPUT_OUTPUT_GRADIENTS: gradients}
        else:
            one_hot = torch.zeros_like(output)
            one_hot[:, target_class_idx] = 1
            model.zero_grad()
            output.backward(gradient=one_hot, retain_graph=True)
            return conv_layer_outputs

    @staticmethod
    def _preprocess(image: Union[array, Tensor]) -> array:
        if isinstance(image, Tensor):  # change type
            _img: array = image.detach().clone().to("cpu").numpy()
        else:
            _img: array = np.copy(image)

        _img: array = 255 - np.array(array_to_pillow(_img))

        return _img

    @staticmethod
    def mask_from_percentile(sal: array, percentile: float) -> array:
        """Generates a mask keeping the top `percentile` percent of the array.

        :param sal: a saliency map to generate a mask from.
        :param percentile: the percent of the saliency map to keep in the mask. Should be in the range [0, 1].

        :returns: a numpy array of the same shape as `sal` with `percentile` percent of the array 1s and the rest 0s.
        """
        _percentile: Final[float] = np.percentile(sal, int(percentile * 100))

        mask: array = np.zeros(sal.shape)
        mask[(sal >= _percentile).nonzero()] = 1

        return mask

    @staticmethod
    def _postprocess(sal: array, percentile: float) -> Tuple[array, array]:
        if len(sal.shape) > 2:
            attrs: array = saliency.VisualizeImageGrayscale(sal)
        else:
            attrs: array = sal

        mask: array = SaliencyMaskGenerator.mask_from_percentile(
            attrs, percentile
        )

        return mask, np.abs(mask - 1)

    def __init__(self, model: Module) -> None:
        """Creates a new `SaliencyMaskGenerator` based on `model`'s saliency maps.

        :param model: the model to use to generate saliency maps.
        """
        self._model: Module = model

    def grad(
        self,
        x: Union[array, Tensor],
        y: int,
        percentile: float,
        smooth: bool = True,
    ) -> Tuple[array, array]:
        _image: Final[array] = SaliencyMaskGenerator._preprocess(x)

        saliency_map: saliency.GradientSaliency = saliency.GradientSaliency()
        if smooth:
            attrs: array = saliency_map.GetSmoothedMask(
                _image,
                SaliencyMaskGenerator.call_model_function,
                {"class_idx_str": y, "model": self._model},
            )
        else:
            attrs: array = saliency_map.GetMask(
                _image,
                SaliencyMaskGenerator.call_model_function,
                {"class_idx_str": y, "model": self._model},
            )

        return SaliencyMaskGenerator._postprocess(attrs, percentile)

    def integrated(
        self,
        x: Union[array, Tensor],
        y: int,
        percentile: float,
        smooth: bool = True,
    ) -> Tuple[array, array]:
        _image: Final[array] = SaliencyMaskGenerator._preprocess(x)

        saliency_map: saliency.GradientSaliency = (
            saliency.IntegratedGradients()
        )
        if smooth:
            attrs: array = saliency_map.GetSmoothedMask(
                _image,
                SaliencyMaskGenerator.call_model_function,
                {"class_idx_str": y, "model": self._model},
            )
        else:
            attrs: array = saliency_map.GetMask(
                _image,
                SaliencyMaskGenerator.call_model_function,
                {"class_idx_str": y, "model": self._model},
            )

        return SaliencyMaskGenerator._postprocess(attrs, percentile)

    def xrai(
        self,
        x: Union[array, Tensor],
        y: int,
        percentile: float,
        smooth: bool = True,
    ) -> Tuple[array, array]:
        _image: Final[array] = SaliencyMaskGenerator._preprocess(x)

        saliency_map: saliency.GradientSaliency = saliency.XRAI()
        if smooth:
            attrs: array = saliency_map.GetSmoothedMask(
                _image,
                SaliencyMaskGenerator.call_model_function,
                {"class_idx_str": y, "model": self._model},
            )
        else:
            attrs: array = saliency_map.GetMask(
                _image,
                SaliencyMaskGenerator.call_model_function,
                {"class_idx_str": y, "model": self._model},
            )

        return SaliencyMaskGenerator._postprocess(attrs, percentile)

    def blur_integrated(
            self,
            x: Union[array, Tensor],
            y: int,
            percentile: float,
            smooth: bool = True,
    ) -> Tuple[array, array]:
        _image: Final[array] = SaliencyMaskGenerator._preprocess(x)

        saliency_map: saliency.GradientSaliency = saliency.BlurIG()
        if smooth:
            attrs: array = saliency_map.GetSmoothedMask(
                _image,
                SaliencyMaskGenerator.call_model_function,
                {"class_idx_str": y, "model": self._model},
            )
        else:
            attrs: array = saliency_map.GetMask(
                _image,
                SaliencyMaskGenerator.call_model_function,
                {"class_idx_str": y, "model": self._model},
            )

        return SaliencyMaskGenerator._postprocess(attrs, percentile)