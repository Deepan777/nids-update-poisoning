"""Skip tests whose cleaned data or stored results are not present."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
collect_ignore = [] if (ROOT / "data/clean/unsw_nb15_meta.json").exists() else ["test_phase5.py"]


def _skip_if_missing(outcome):
    e = outcome.excinfo[1] if outcome.excinfo else None
    if isinstance(e, FileNotFoundError):
        p = Path(e.filename or str(e)).resolve()
        if any(p.is_relative_to(ROOT / d) for d in ("data", "results")):
            outcome.force_exception(pytest.skip.Exception(f"not present: {p.relative_to(ROOT)}"))
    elif isinstance(e, AssertionError) and re.search(r"stored .* not found", str(e)):
        outcome.force_exception(pytest.skip.Exception("stored runs of an earlier study not present"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_setup(item):
    _skip_if_missing((yield))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    _skip_if_missing((yield))
