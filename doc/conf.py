# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
import os
import sys
from typing import Dict, Final, List, Optional, Tuple

sys.path.insert(0, os.path.abspath("../src/"))

project: Final[str] = "ImagePatriot"
copyright: Final[str] = "2024, LAiSR-SK"
author: Final[str] = "Steven Chiacchira, Samer Khamaiseh, Aibak Aljadayah"
release: Final[str] = "0.1"
extensions: Final[List[str]] = [
    "sphinx.ext.autodoc",
    "sphinx.ext.extlinks",
    "sphinx.ext.intersphinx",
    "sphinx.ext.githubpages",
]

templates_path: Final[List[str]] = ["templates"]
exclude_patterns: Final[List[str]] = [".conda"]

source_suffix: Final[str] = ".rst"
language: Final[str] = "en"

html_theme: Final[str] = "alabaster"
html_static_path: Final[List[str]] = ["static"]

intersphinx_mapping: Dict[str, Optional[Tuple[str, None]]] = {
    "python": ("https://docs.python.org/3", (None)),
    "numpy": ("https://numpy.org/doc/stable/", None),
}
