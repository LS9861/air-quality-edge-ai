"""Show which files landed in train/val/test for a saved metrics.json."""
import glob
import json
import sys

paths = sys.argv[1:] or sorted(glob.glob("ml/artifacts/seed*_metrics.json"))
for p in paths:
    d = json.load(open(p, encoding="utf-8"))
    print(f"=== {p}")
    print(f"  accuracy : {d.get('accuracy', 0) * 100:.2f}%")
    print(f"  n_test   : {d.get('n_test')}   n_val: {d.get('n_val')}")
    print(f"  test     : {d.get('test_files')}")
    print(f"  val      : {d.get('val_files')}")
    print(f"  best_ep  : {d.get('best_epoch')}")
    print()
