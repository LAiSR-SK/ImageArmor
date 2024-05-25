# 2024 Steven Chiacchira
"""Definitions for relations in the image database.

Currently defines the following relation tables:
- diffused_by
- perturbed_by
"""

from typing import Optional

from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from lib.db.types.base import Table
from lib.db.types.entity import ImageTable, LossFunctionTable, OptimizerTable
from lib.db.types.enum import MetricEnum


class DiffusedByTable(Table):
    """SQLAlchemy table used to track how images were diffused (created).

    Defines the "diffused_by" table in the image database.

    __attributes__:
    - seed (int): seed used to generated the image.
    - steps (int): the number of steps used during diffusion.
    - prompt (str): the prompt used for diffusion.
    - guidance (float): guidance parameter used for diffusion.
    - strength (float): the strength parameter used for diffusion.
    - diffuser (str): slug to the diffuser on HuggingFace.
    - image_x (int->"image.id"): a foreign key to the image input to the diffuser.
    - image_y (*int->"image.id): a foreign key to the image obtained from diffusion.

    (* denotes a primary or composite primary key. -> denotes a foreign key)
    """

    __tablename__: str = "diffused_by"
    seed: Mapped[int] = mapped_column()
    steps: Mapped[int] = mapped_column()
    prompt: Mapped[str] = mapped_column()
    guidance: Mapped[float] = mapped_column()
    strength: Mapped[float] = mapped_column()

    diffuser: Mapped[str] = mapped_column()  # should be the diffuser slug
    image_x: Mapped["ImageTable"] = mapped_column(ForeignKey("image.id"))
    image_y: Mapped["ImageTable"] = mapped_column(
        ForeignKey("image.id"), primary_key=True
    )


class PerturbedByTable(Table):
    """SQLAlchemy table used to track how images were perturbed (created).

    Defines the "perturbed_by" table in the image database.

    __attributes__:
    - optimizer (int->"optimizer.id"): foreign key to the optimizer used for the perturbation.
    - loss_function (nullable int->"loss_function.id): foreign key to the loss function used for the perturbation.
    - loss_value (float): the final loss obtained during perturbation.
    - epsilon (float): the maximum size of the perturbation measured in `epsilon_metric`.
    - epsilon_metric (MetricEnum): the metric used to keep the perturbation under or equal to magnitude `epsilon`.
    - image_x (int->"image.id"): foreign key to the image used to create the perturbation.
    - image_y (*int->"image.id"): foreign key to the image created by perturbation.
    - mask (int->"image.id"): foreign key to the mask image used to create the perturbation.

    (* denotes a primary or composite primary key. -> denotes a foreign key)
    """

    __tablename__: str = "perturbed_by"

    optimizer: Mapped["OptimizerTable"] = mapped_column(
        ForeignKey("optimizer.id")
    )
    loss_function: Mapped[Optional["LossFunctionTable"]] = mapped_column(
        ForeignKey("loss_function.id")
    )
    loss_value: Mapped[Optional[float]] = mapped_column()

    epsilon: Mapped[float] = mapped_column()
    epsilon_metric: Mapped[MetricEnum] = mapped_column()

    image_x: Mapped["ImageTable"] = mapped_column(ForeignKey("image.id"))
    image_y: Mapped["ImageTable"] = mapped_column(
        ForeignKey("image.id"), primary_key=True
    )
    mask: Mapped[Optional["ImageTable"]] = mapped_column(
        ForeignKey("image.id")
    )


class MaskTable(Table):  # TODO(Ezuharad): Finish mask tables
    pass
