# 2024 Steven Chiacchira
from functools import reduce
from glob import glob
from operator import add, mul
from typing import Any, Dict, List
from yaml import safe_load

from lib.dir import CONFIG_TEST_PATH


def calculate_n_runs(conf: Dict[Any, Any]) -> int:
  if isinstance(conf, List):
    return reduce(add, [calculate_n_runs(c) for c in conf])
  elif isinstance(conf, Dict):
    return reduce(mul, [calculate_n_runs(c) for c in conf.values()])
  else:
    return 1


def run_configured_test(version: int = 1) -> None:
  print(f"Loading test configurations in {CONFIG_TEST_PATH}...")
  print("")

  conf_files: List[Any] = glob(f"{CONFIG_TEST_PATH}/*")

  print(conf_files)

  for file in conf_files:
    print(file)
    conf = safe_load(open(file))
    print(calculate_n_runs(conf['test'].pop('metric')))
