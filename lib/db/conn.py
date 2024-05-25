# 2024 Steven Chiacchira
"""Utilities for initializing a database connection."""

from os import PathLike
from pathlib import Path
from typing import Final

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, SessionTransaction

from lib.db.types.base import Table


def database_session(
    path: PathLike, api: str = "sqlite+pysqlite", debug: bool = False
) -> SessionTransaction:
    """Creates a new SQLalchemy Session from the file at `path` using api `api`.

    If a file exists at `path`, a new session will be created interfacing with the database file. If the file does not exist, a new one will be created and populated with tables described in `lib::db::types`.

    :param path: a relative path to the database file to be accessed or created.
    :param api: the api interface to be used. Defaults to `sqlite+pysqlite`.
    :param debug: `True` to log database messages to the console, and `False` otherwise. Defaults to `False`.

    :returns: a new Session to the database at `path`.
    """
    _path: Final[Path] = Path(path)
    if not _path.exists():
        _path.touch()
        engine: Engine = create_engine(f"{api}:///{path}", echo=debug)
        Table.metadata.create_all(engine)
    else:
        engine: Engine = create_engine(f"{api}:///{path}", echo=debug)

    return Session(engine)
