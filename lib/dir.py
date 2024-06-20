# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Includes paths used by the project.

All specified paths are related to project data storage, configuration, or logging.
"""

from pathlib import Path
from typing import Final


CONFIG_PATH: Final[Path] = Path("config")

CONFIG_TEST_PATH: Final[Path] = CONFIG_PATH / Path("test")


DATA_PATH: Final[Path] = Path("data")
DATA_X_PATH: Final[Path] = DATA_PATH / Path("X")
DATA_X_DOWNLOAD_PATH: Final[Path] = DATA_X_PATH / Path("download")

DATA_X_ADV_PATH: Final[Path] = DATA_PATH / Path("X_adv")
DATA_Y_PATH: Final[Path] = DATA_PATH / Path("Y")

DATA_MASK_PATH: Final[Path] = DATA_PATH / Path("mask")
DATA_SALIENCY_MAP_PATH: Final[Path] = DATA_PATH / Path("saliency_map")

DATABASE_PATH: Final[Path] = DATA_PATH / Path("images.db")


LOG_PATH: Final[Path] = Path("log")
