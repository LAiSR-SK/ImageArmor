# 2024 Steven Chiacchira
"""Definitions for entities in the image database.

Currently defines the following entity tables:
- classifier_model
- segmentation_model
- image
- loss_function
  - encoded_distance_loss
- optimizer
  - pgd_optimizer
"""

from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from lib.db.types.base import Table
from lib.db.types.enum import MetricEnum


class ClassifierModelTable(Table):
    """SQLAlchemy table used to track image classifier models.

    Defines the "classifier_model" table in the image database.

    __attributes__:
    - name* (str): name of the model. Should be kept to the name used in `torchvision.models`.
    - weights* (str): name of the weights used in the model. Should be kept to the name used in `torchvision.models`.

    (* denotes a primary or composite primary key. -> denotes a foreign key)
    """

    __tablename__ = "classifier_model"
    name: Mapped[str] = mapped_column(primary_key=True)
    weights: Mapped[str] = mapped_column(primary_key=True)


class SegmentationModelTable(Table):
    """SQLAlchemy table used to track image segmentation models.

    Defines the "segmentation_model" table in the image database.

    __attributes__:
    - name* (str): name of the model. Should be kept to the name used in `torchvision.models`.
    - weights* (str): name of the weights used in the model. Should be kept to the name used in `torchvision.models`.

    (* denotes a primary or composite primary key. -> denotes a foreign key)
    """

    __tablename__ = "segmentation_model"
    name: Mapped[str] = mapped_column(primary_key=True)
    weights: Mapped[str] = mapped_column(primary_key=True)


class ImageTable(Table):
    """SQLAlchemy table used to track images.

    Used for all image types, including diffused, perturbed, clean, and mask.

    Defines the "image" table in the image database.

    __attributes__:
    - id* (int): surrogate primary key of the model. Automatically increments.
    - filepath (str): relative filepath to the image from the project root directory. Should be unique to each image.
    - channels (int): the number of channels present in the image (1 for greyscale, 3 otherwise).
    - height (int): the height of the image in pixels.
    - width (int): the width of the image in pixels.

    (* denotes a primary or composite primary key. -> denotes a foreign key)
    """

    __tablename__: str = "image"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    filepath: Mapped[str] = mapped_column()

    channels: Mapped[int] = mapped_column()
    height: Mapped[int] = mapped_column()
    width: Mapped[int] = mapped_column()


class LossFunctionTable(Table):
    """Abstract SQLAlchemy table used to track loss functions.

    Defines the "loss_function" table in the image database.

    __attributes__:
    - id* (int): surrogate primary key of the loss function. Automatically increments.

    (* denotes a primary or composite primary key. -> denotes a foreign key)
    """

    __tablename__: str = "loss_function"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)


class EncodedDistanceLossTable(LossFunctionTable):
    """Abstract SQLAlchemy table used to track encoded distance loss.

    Defines the "encoded_distance_loss" table in the image database. Inherits from the "loss_function" table. See `lib::attack::grad::EncodedTargetDist` for more details.

    __attributes__:
    - id* (int): surrogate primary key of the loss function. Automatically increments.
    - diffuser (str): slug to the diffuser used to encode `target` on HuggingFace.
    - metric (MetricEnum): the metric used to calculate the distance.
    - target (int->"image.id"): foreign key to the target image used for the distance.

    (* denotes a primary or composite primary key. -> denotes a foreign key)
    """

    __tablename__: str = "encoded_distance_loss"

    id: Mapped[int] = mapped_column(
        ForeignKey("loss_function.id"), primary_key=True, autoincrement=True
    )
    diffuser: Mapped[str] = mapped_column()
    metric: Mapped[MetricEnum] = mapped_column()
    target: Mapped["ImageTable"] = mapped_column(ForeignKey("image.id"))


class OptimizerTable(Table):
    """Abstract SQLAlchemy table used to track optimizers.

    Defines the `optimizer` table in the image database.

    __attributes__:
    - id* (int): surrogate primary key of the optimizer. Automatically increments.
    - minimized (bool): `True` to denote a quantity was minimized, and `False` to denote it was maximized.

    (* denotes a primary or composite primary key. -> denotes a foreign key)
    """

    __tablename__: str = "optimizer"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    minimized: Mapped[bool] = mapped_column()


class PGDOptimizerTable(OptimizerTable):
    """SQLAlchemy table used to track PGD optimization.

    Defines the `pgd_optimizer` table in the image database. Inherits from the "optimizer" table. See `lib::attack::optim::pgd` for more details.

    __attributes__:
    - id* (int): surrogate primary key of the optimizer. Automatically increments.
    - steps (int): the number of steps used for optimization.
    - step_size (float): the size of the steps taken during optimization.

    (* denotes a primary or composite primary key. -> denotes a foreign key)
    """

    __tablename__: str = "pgd_optimizer"

    id: Mapped[int] = mapped_column(
        ForeignKey("optimizer.id"), primary_key=True, autoincrement=True
    )
    steps: Mapped[int] = mapped_column()
    step_size: Mapped[float] = mapped_column()
