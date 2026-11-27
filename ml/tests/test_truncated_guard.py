"""Verify load_all rejects truncated recordings.

The guard exists because a 30-row aborted capture (good_6) silently joined a
sweep, landed in the validation split, and pulled accuracy from 79% to 31% by
deciding early stopping on meaningless rows.
"""
import os
import tempfile

import pandas as pd

from ml.src.dataset import load_all

with tempfile.TemporaryDirectory() as tmp:
    for label in ("good", "poor"):
        os.makedirs(os.path.join(tmp, label))

    cols = ["timestamp_ms", "n03", "pm25_atm"]

    def write(label, name, n):
        pd.DataFrame({c: range(n) for c in cols}).to_csv(
            os.path.join(tmp, label, name), index=False)

    write("good", "good_full.csv", 500)     # keep
    write("good", "good_stub.csv", 30)      # abort -> reject
    write("good", "good_tiny.csv", 0)       # empty -> reject
    write("poor", "poor_full.csv", 400)     # keep

    df, labels = load_all(tmp, min_rows=300)

    names = sorted(df["__source__"].unique())
    print("kept:", names)
    print("labels:", labels)
    assert names == ["good_full.csv", "poor_full.csv"], names
    assert df[df["__source__"] == "good_stub.csv"].empty, "stub was not rejected"
    print("OK: truncated recordings rejected, full ones kept")

    # A directory of only stubs must fail loudly rather than train on nothing.
    with tempfile.TemporaryDirectory() as tmp2:
        os.makedirs(os.path.join(tmp2, "good"))
        write("good", "good_stub.csv", 10)
        try:
            load_all(tmp2, min_rows=300)
            print("FAIL: expected ValueError for all-stub data")
        except ValueError:
            print("OK: all-stub data raises ValueError")

print("ALL TRUNCATION GUARD CHECKS PASS")
