# 2024 Steven Chiacchira
import numpy as np
from numpy import array

import saliency.core as saliency

import torch
from torch import Tensor
from torch.nn import Module
import torchvision.transforms as transforms

from typing import Dict, Final, Tuple, Union

from lib.utils import array_to_pillow


class MaskGenerator(object):
    @staticmethod
    def call_model_function(
        images: Tensor, call_model_args=None, expected_keys=None
    ):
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
    def preprocess(image: Union[array, Tensor]) -> array:
        if isinstance(image, Tensor):  # change type
            _img: array = image.detach().clone().to("cpu").numpy()
        else:
            _img: array = np.copy(image)

        _img = np.array(array_to_pillow(_img))

        return _img

    @staticmethod
    def mask_from_percentile(sal: array, percentile: float) -> array:
        _percentile: float = np.percentile(sal, int(percentile * 100))

        mask: array = np.zeros(sal.shape)
        mask[(sal >= _percentile).nonzero()] = 1

        return mask

    @staticmethod
    def mask_antimask(mask: array) -> Tuple[array, array]:
        return mask, np.abs(mask - 1)

    @staticmethod
    def postprocess(sal: array, percentile: float) -> Tuple[array, array]:
        if len(sal.shape) > 2:
            attrs: array = saliency.VisualizeImageGrayscale(sal)
        else:
            attrs: array = sal

        mask: array = MaskGenerator.mask_from_percentile(attrs, percentile)

        return MaskGenerator.mask_antimask(mask)

    def __init__(self, model: Module) -> None:
        self._model: Module = model

    def grad(
        self,
        x: Union[array, Tensor],
        y: int,
        percentile: float,
        smooth: bool = True,
    ) -> Tuple[array, array]:
        _image: Final[array] = MaskGenerator.preprocess(x)

        saliency_map: saliency.GradientSaliency = saliency.GradientSaliency()
        if smooth:
            attrs: array = saliency_map.GetSmoothedMask(
                _image,
                MaskGenerator.call_model_function,
                {"class_idx_str": y, "model": self._model},
            )
        else:
            attrs: array = saliency_map.GetMask(
                _image,
                MaskGenerator.call_model_function,
                {"class_idx_str": y, "model": self._model},
            )

        return MaskGenerator.postprocess(attrs, percentile)

    def integrated(
        self,
        x: Union[array, Tensor],
        y: int,
        percentile: float,
        smooth: bool = True,
    ) -> Tuple[array, array]:
        _image: Final[array] = MaskGenerator.preprocess(x)

        saliency_map: saliency.GradientSaliency = (
            saliency.IntegratedGradients()
        )
        if smooth:
            attrs: array = saliency_map.GetSmoothedMask(
                _image,
                MaskGenerator.call_model_function,
                {"class_idx_str": y, "model": self._model},
            )
        else:
            attrs: array = saliency_map.GetMask(
                _image,
                MaskGenerator.call_model_function,
                {"class_idx_str": y, "model": self._model},
            )

        return MaskGenerator.postprocess(attrs, percentile)

    def xrai(
        self,
        x: Union[array, Tensor],
        y: int,
        percentile: float,
        smooth: bool = True,
    ) -> Tuple[array, array]:
        _image: Final[array] = MaskGenerator.preprocess(x)

        saliency_map: saliency.GradientSaliency = saliency.XRAI()
        if smooth:
            attrs: array = saliency_map.GetSmoothedMask(
                _image,
                MaskGenerator.call_model_function,
                {"class_idx_str": y, "model": self._model},
            )
        else:
            attrs: array = saliency_map.GetMask(
                _image,
                MaskGenerator.call_model_function,
                {"class_idx_str": y, "model": self._model},
            )

        return MaskGenerator.postprocess(attrs, percentile)
