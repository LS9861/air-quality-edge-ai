"""pytest configuration for the ML tests.

Why this file exists
--------------------
Some tests need the recorded CSVs under data/raw/. Those files are deliberately
git-ignored (they are measurements, not source), so a fresh clone - and every
CI checkout - has no data.

Those tests also import training modules that pull in torch. If pytest tried to
import them without data, collection would fail with a 2 GB dependency error
instead of a clear "no recordings" message. `collect_ignore` tells pytest not to
import those files at all when the data is absent.

CI additionally sets AQ_SKIP_DATA_TESTS=1, which makes the intent explicit and
keeps the run fast even if a stray CSV is ever committed. Locally, with data
present, the full suite runs.
"""

from __future__ import annotations

import os
from pathlib import Path

# Path(__file__) is <repo>/ml/tests/conftest.py, so parents[2] is the repo root.
_DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw"

# A recording is <data/raw>/<class>/<session>.csv.
_DATA_PRESENT = any(_DATA_ROOT.glob("*/*.csv"))
_SKIP_REQUESTED = os.environ.get("AQ_SKIP_DATA_TESTS") == "1"

# Tests that call load_all()/stage1_cv and therefore need real recordings.
# test_scripts_pass.py is included because it imports the two fold tests and
# executes their main(), so it needs the same data.
_DATA_DEPENDENT = [
    "test_balanced_folds.py",
    "test_mode_safe_folds.py",
    "test_rotated_tests.py",
    "test_scripts_pass.py",
]

# pytest reads this list before collecting, so the modules are never imported.
collect_ignore: list[str] = []
if not _DATA_PRESENT or _SKIP_REQUESTED:
    collect_ignore = list(_DATA_DEPENDENT)


def pytest_report_header(config) -> str | None:
    """Explain a shortened run in the pytest header, where it is visible."""
    if collect_ignore:
        return (
            "data/raw contains no recordings (or AQ_SKIP_DATA_TESTS=1): "
            f"not collecting {len(collect_ignore)} data-dependent test files"
        )
    return None
