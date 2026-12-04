"""Logger factory (P7)."""

import logging

import pytest

from offaxisholo.log import make_logger


@pytest.fixture
def cleanup():
    names = []
    yield names
    for name in names:
        logger = logging.getLogger(name)
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()


def test_names_levels_and_no_duplicate_handlers(tmp_path, cleanup):
    log = make_logger("pipeline_test", level="WARNING", console=True)
    cleanup.append(log.name)
    assert log.name == "offaxisholo.pipeline_test" and log.level == logging.WARNING
    again = make_logger("offaxisholo.pipeline_test", level="DEBUG")
    assert again is log and len(log.handlers) == 1 and log.level == logging.DEBUG
    assert not log.propagate
    with pytest.raises(ValueError):
        make_logger("pipeline_test", level="LOUD")


def test_rotating_file_with_its_own_level(tmp_path, cleanup):
    path = tmp_path / "logs" / "run.log"
    log = make_logger(
        "rotation_test",
        level="WARNING",
        console=False,
        logfile=path,
        file_level="DEBUG",
        max_bytes=500,
        backups=2,
    )
    cleanup.append(log.name)
    log.debug("debug line goes to the file only")
    for _ in range(40):
        log.info("x" * 40)
    for handler in log.handlers:
        handler.flush()
    assert (tmp_path / "logs" / "run.log.1").exists()
    assert not (tmp_path / "logs" / "run.log.3").exists()
    text = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "logs").glob("*"))
    assert "offaxisholo.rotation_test" in text


def test_old_get_logger_is_unchanged():
    pytest.importorskip("scidatacontainer")
    from offaxisholo.utils import get_logger

    logger = get_logger()
    assert logger.name == "dummy" and logger.level == logging.DEBUG
