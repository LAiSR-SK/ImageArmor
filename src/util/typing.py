# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Type annotation support for `util`.
Currently includes:
- `Config`: a type representing a configuration
"""

from typing import Dict, List, Union

Config = Union[Dict[str, "Config"], List["Config"], str, int, float]
