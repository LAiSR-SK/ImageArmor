# 2024 Steven Chiacchira
"""Base class for tables in the image database.."""

from sqlalchemy.orm import DeclarativeBase


class Table(DeclarativeBase):
    """Base table type used as a superclass to all other types defined in `lib::db::types`."""

    pass
