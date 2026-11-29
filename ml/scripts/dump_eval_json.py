"""Dump the keys and the non-epoch contents of one stage1_eval metrics file."""
import json
import sys

p = sys.argv[1] if len(sys.argv) > 1 else "ml/artifacts/stage1_eval_good_2_metrics.json"
d = json.loads(open(p).read())
print("keys:", list(d.keys()))
for k, v in d.items():
    if k == "epoch_metrics":
        print(f"{k}: <{len(v)} entries>")
    else:
        print(f"{k}: {v}")
