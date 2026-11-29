"""Print every stage-1 fold's confusion and the composed 3-class confusion.

The stage-1 confusion is 2x2 (not_good / good); the end-to-end confusion is 3x3
(good / moderate / poor). They are easy to confuse, and a "bad" 3x3 is usually
one specific cell, so this prints both side by side.
"""
from __future__ import annotations

import json
from pathlib import Path

ART = Path("ml/artifacts")


def main() -> int:
    print("=" * 78)
    print(" STAGE 1 confusion per fold   (rows=true, cols=pred)")
    print("   labels: [not_good, good]")
    print("=" * 78)
    print(f"{'held-out file':<36} {'acc':>7} {'best_ep':>8}  confusion")
    print("-" * 78)

    for f in sorted(ART.glob("stage1_cv_good_*_wd3_metrics.json")):
        d = json.loads(f.read_text())
        cm = d["confusion"]
        val = (d.get("val_files") or ["?"])[0]
        flag = ""
        if d["accuracy"] < 0.9:
            flag = "   <-- FAILS"
        print(f"{val[:35]:<36} {d['accuracy']*100:>6.2f}% "
              f"{d.get('best_epoch', 0):>8}  {cm}{flag}")

    # ---- composed 3-class confusion -------------------------------------
    print()
    print("=" * 78)
    print(" PER-FOLD end-to-end metrics   (same artifact as above)")
    print("=" * 78)
    print(" NOTE: there is NO composed 3x3 confusion matrix in the artifacts.")
    print(" eval_two_stage_cv stores only the BINARY stage-1 matrix. The 3-class")
    print(" verdict is not scored per-class anywhere, so 'how often did it say")
    print(" poor when it was moderate' is currently unknown. Do not read the 2x2")
    print(" above as a 3x3.")
    print()

    evals = sorted(ART.glob("stage1_eval_good_*_metrics.json"))
    if evals:
        print(f"{'held-out file':<36} {'e2e acc':>8} {'not_good rec':>13}")
        print("-" * 78)
        for f in evals:
            d = json.loads(f.read_text())
            acc = d.get("accuracy")
            rec = d.get("per_class_recall", {}).get("not_good")
            val = (d.get("val_files") or ["?"])[0]
            flag = "   <-- FAILS" if acc is not None and acc < 0.9 else ""
            print(f"{val[:35]:<36} {acc*100:>7.2f}% "
                  f"{rec:>13.2f}{flag}")
    else:
        print(f"(no stage1_eval_*_metrics.json found in {ART})")
        print("Re-run: python -m ml.src.training.eval_two_stage_cv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
