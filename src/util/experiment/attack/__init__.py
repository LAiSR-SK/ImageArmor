# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Experiments for novel attacks."""

from util.experiment.attack.classifier_transfer import (
    ClassifierTransferExperiment,
)
from util.experiment.attack.face import FaceAttackExperiment
from util.experiment.attack.saliency import SaliencyAttackExperiment
from util.experiment.attack.untargeted import UntargetedAttackExperiment

__all__ = [
    "ClassifierTransferExperiment",
    "FaceAttackExperiment",
    "SaliencyAttackExperiment",
    "UntargetedAttackExperiment",
]
