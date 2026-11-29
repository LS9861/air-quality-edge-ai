"""Regression tests for the header generator's literal formatting.

The bug this guards against: `_c_float(4537.0)` used to emit "4537f", which is
valid C but NOT valid C++. The firmware failed to compile with
"unable to find numeric literal operator operator\"\"f". Trivial to reintroduce.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml.src.training.generate_norm_params import _c_float  # noqa: E402


def main() -> int:
    cases = [
        (4537.0, "4537.0f"),
        (0.114288, "0.114288f"),
        (1.0, "1.0f"),
        (0.0, "0.0f"),
        (0.086925, "0.086925f"),
        (1234.0, "1234.0f"),
        (-96.0, "-96.0f"),
    ]
    failures = 0
    for value, expected in cases:
        got = _c_float(value)
        ok = got == expected
        # The real requirement: every literal must be valid C++.
        has_point = "." in got or "e" in got or "E" in got
        ok = ok and has_point and got.endswith("f")
        print(f"{'ok  ' if ok else 'FAIL'} {value!r:>12} -> {got!r}"
              + ("" if ok else f"  (expected {expected!r})"))
        failures += 0 if ok else 1

    # exponential forms must keep their precision and stay valid
    for value in (1e-8, 2.5e-12):
        got = _c_float(value)
        ok = got.endswith("f") and ("e" in got or "E" in got)
        print(f"{'ok  ' if ok else 'FAIL'} {value!r:>12} -> {got!r}")
        failures += 0 if ok else 1

    print()
    print("RESULT:", "PASS" if failures == 0 else f"{failures} FAILURE(S)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
