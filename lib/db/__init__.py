# 2024 Steven Chiacchira
"""Module for interacting with the image databse. Used to store information on how adversarial examples were obtained and where they are kept."""

from lib.db.conn import database_session
from lib.db.types.entity import (
    ClassifierModelTable,
    EncodedDistanceLossTable,
    ImageTable,
    LossFunctionTable,
    OptimizerTable,
    PGDOptimizerTable,
    SegmentationModelTable,
)
from lib.db.types.relation import (  # TODO(Ezuharad): Finish mask table
    DiffusedByTable,
    PerturbedByTable,
)

__all__ = [
    "database_session",
    "ClassifierModelTable",
    "EncodedDistanceLossTable",
    "ImageTable",
    "LossFunctionTable",
    "OptimizerTable",
    "PGDOptimizerTable",
    "SegmentationModelTable",
    "DiffusedByTable",
    "PerturbedByTable",
]
