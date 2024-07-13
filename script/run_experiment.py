# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Run ImagePatriot experiments from the command line."""

from argparse import ArgumentParser, Namespace
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import torch
from pandas import DataFrame

from util import Config, load_yaml_config
from util.experiment.attack import (
    ClassifierTransferExperiment,
    FaceAttackExperiment,
    SaliencyAttackExperiment,
    UntargetedAttackExperiment,
)


def arguments() -> ArgumentParser:
    result: Final[ArgumentParser] = ArgumentParser(
        prog="ImagePatriotExperimentFramework",
        description="Command line interface for running experiments with ImagePatriot",
    )

    result.add_argument(
        "configuration",
        help="Path to the configuration file to use for running an experiment.",
        type=Path,
    )

    return result


def experiment_factory(config: Config) -> Any:
    experiment_type: Final[str] = config["meta"]["type"]  # type: ignore
    if experiment_type == "image_patriot.config.ClassifierTransferExperiment":
        return ClassifierTransferExperiment(config)
    elif experiment_type == "image_patriot.config.SaliencyAttackExperiment":
        return SaliencyAttackExperiment(config)
    elif experiment_type == "image_patriot.config.FaceAttackExperiment":
        return FaceAttackExperiment(config)
    elif experiment_type == "image_patriot.config.UntargetedAttackExperiment":
        return UntargetedAttackExperiment(config)
    else:
        raise NotImplementedError(
            f"Received undefined experiment type {experiment_type}"
        )


if __name__ == "__main__":
    torch.set_default_device("cuda" if torch.cuda.is_available() else "cpu")

    parser: Final[ArgumentParser] = arguments()
    args: Final[Namespace] = parser.parse_args()

    time_started: Final[datetime] = datetime.now()

    config: Final[Config] = load_yaml_config(args.configuration)
    log_path: Final[Path] = Path(config["log"]["out_log_directory"])  # type: ignore
    experiment_type: Final[str] = config["meta"]["type"].split(".")[-1]  # type: ignore
    experiment: Final[Any] = experiment_factory(config)

    data: Final[DataFrame] = experiment()

    data.to_csv(log_path / f"{experiment_type}_{time_started}.csv")
