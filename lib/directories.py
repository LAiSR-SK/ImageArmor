# 2024 Steven Chiacchira
from pathlib import Path

from typing import Final

DATA_PATH: Final[Path] = Path("data")
DATA_X_PATH: Final[Path] = DATA_PATH / Path("X")
DATA_Y_PATH: Final[Path] = DATA_PATH / Path("Y")

DATA_X_ADV_PATH: Final[Path] = DATA_PATH / Path("X_adv")
DATA_Y_ADV_PATH: Final[Path] = DATA_PATH / Path("Y_adv")
