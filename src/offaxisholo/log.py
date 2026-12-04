"""Logger factory of the package (P7).

:func:`make_logger` sets up a named logger of the ``offaxisholo`` hierarchy with a
console handler and, optionally, a rotating log file, at a chosen level. Calling it
again for the same name replaces the handlers it added before (no duplicate lines),
so scripts and the GUI can reconfigure logging at run time.

The old :func:`offaxisholo.utils.get_logger` (console + file, always DEBUG, the log
file path as logger name) stays unchanged for its callers.

Standard library only: importing this module loads nothing else of the package.

Examples
--------
>>> from offaxisholo.log import make_logger
>>> log = make_logger("pipeline", level="INFO", logfile="run/offaxisholo.log")
>>> log.info("reconstruction started")                       # doctest: +SKIP
"""

from __future__ import annotations

import logging
import logging.handlers
from pathlib import Path

__all__ = ["LOG_FORMAT", "ROOT_NAME", "make_logger"]

#: Root of the logger names of the package.
ROOT_NAME = "offaxisholo"
#: Format of every handler made here.
LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"

_MARK = "_offaxisholo_factory"


def _level(level) -> int:
    if isinstance(level, str):
        value = logging.getLevelName(level.upper())
        if not isinstance(value, int):
            raise ValueError(f"unknown log level {level!r}")
        return value
    return int(level)


def make_logger(
    name: str = ROOT_NAME,
    *,
    level="INFO",
    console: bool = True,
    logfile=None,
    file_level=None,
    max_bytes: int = 10 * 1024 * 1024,
    backups: int = 5,
    propagate: bool = False,
) -> logging.Logger:
    """Configure and return a logger of the package.

    Parameters
    ----------
    name : str
        ``"offaxisholo"`` or a part below it; a name without the prefix gets it
        (``"pipeline"`` → ``"offaxisholo.pipeline"``).
    level : int or str
        Level of the logger and the console handler (default ``INFO``).
    console : bool
        Add a console (stderr) handler.
    logfile : str or Path, optional
        Rotating log file; its folder is created.
    file_level : int or str, optional
        Level of the file handler; default ``level``.
    max_bytes : int
        Size at which the file rotates (default 10 MiB).
    backups : int
        Rotated files kept (``<file>.1`` ...).
    propagate : bool
        Pass records on to the parent loggers (default False, so a record is
        written once).

    Returns
    -------
    logging.Logger

    Raises
    ------
    ValueError
        Unknown level name.
    """
    full = (
        name
        if name == ROOT_NAME or name.startswith(ROOT_NAME + ".")
        else (f"{ROOT_NAME}.{name}")
    )
    logger = logging.getLogger(full)
    for handler in list(logger.handlers):
        if getattr(handler, _MARK, False):
            logger.removeHandler(handler)
            handler.close()
    console_level = _level(level)
    levels = [console_level]
    formatter = logging.Formatter(LOG_FORMAT)
    if console:
        stream = logging.StreamHandler()
        stream.setLevel(console_level)
        stream.setFormatter(formatter)
        setattr(stream, _MARK, True)
        logger.addHandler(stream)
    if logfile is not None:
        path = Path(logfile)
        path.parent.mkdir(parents=True, exist_ok=True)
        rotating = logging.handlers.RotatingFileHandler(
            path, maxBytes=int(max_bytes), backupCount=int(backups), encoding="utf-8"
        )
        file_value = console_level if file_level is None else _level(file_level)
        rotating.setLevel(file_value)
        rotating.setFormatter(formatter)
        setattr(rotating, _MARK, True)
        logger.addHandler(rotating)
        levels.append(file_value)
    logger.setLevel(min(levels))
    logger.propagate = bool(propagate)
    return logger
