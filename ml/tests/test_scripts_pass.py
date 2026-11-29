"""Run each narrative test script through pytest.

The project's checks in this folder are written as scripts with a `main()`
that prints a report and returns 0 on success. That reads well in a terminal
but pytest collects none of them, so `pytest ml/tests` looked green while
testing a single function. These wrappers execute each script's main() and
assert it reports success, which is the behaviour that was always intended.

Run: PYTHONPATH=. python -m pytest ml/tests -q
"""
from __future__ import annotations

import importlib

import pytest

SCRIPTS = [
    "test_balanced_folds",
    "test_mode_safe_folds",
    "test_norm_params_literal",
]


@pytest.mark.parametrize("name", SCRIPTS)
def test_script_reports_success(name):
    mod = importlib.import_module(f"ml.tests.{name}")
    assert mod.main() == 0, f"{name}.main() reported failure"
