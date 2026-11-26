"""Check the three-way file split behaves correctly at 5 files per class."""
import numpy as np

from ml.src.split import split_by_file_three_way

y, src = [], []
for ci, cls in enumerate(["good", "moderate", "poor"]):
    for fi in range(5):
        for _ in range(200):
            y.append(ci)
            src.append(f"{cls}_{fi}")

y = np.array(y)
src = np.array(src)

tr, va, te, info = split_by_file_three_way(
    y, src, val_size=0.2, test_size=0.2, random_state=0
)

print("train files", len(info["train"]), info["train"])
print("val   files", len(info["val"]), info["val"])
print("test  files", len(info["test"]), info["test"])

assert not set(info["train"]) & set(info["test"]), "leak train/test"
assert not set(info["val"]) & set(info["test"]), "leak val/test"
assert not set(info["train"]) & set(info["val"]), "leak train/val"
assert len(tr) + len(va) + len(te) == len(y), "coverage"
print("OK: no leakage, full coverage")

for ci, cls in enumerate(["good", "moderate", "poor"]):
    n_tr = sum(1 for i in tr if y[i] == ci)
    n_va = sum(1 for i in va if y[i] == ci)
    n_te = sum(1 for i in te if y[i] == ci)
    print(f"  {cls:<9} train={n_tr:4d} val={n_va:4d} test={n_te:4d}")
    assert n_tr > 0 and n_va > 0 and n_te > 0, f"{cls} missing a side"

print("OK: every class present on all three sides")
