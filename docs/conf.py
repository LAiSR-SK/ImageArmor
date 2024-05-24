# 2024 Steven Chiacchira
from typing import Any, Dict, Final, List

master_doc: Final[str] = "main"

project: Final[str] = "AdversarialDiffusion"
copyright: Final[str] = "2024 NSSRLab"
author: Final[str] = "Steven Chiacchira"

extensions: List[str] = [
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.intersphinx",
]

intersphinx_mapping: Final[Dict[str, Any]] = {
    "numpy": ("https://numpy.org/doc/stable", None)
}
