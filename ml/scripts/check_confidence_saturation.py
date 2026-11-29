"""Is the on-device 'conf=100%' a bug or genuine saturation?

The board printed p_good=100% for most windows while the local n0.3 median was
427-450, i.e. right at the `good` p95 (448) - borderline air. Two explanations:

  (a) the CNN genuinely saturates: the int8 output step is 0.036, so anything
      with logit margin > ~3 rounds to 1.00;
  (b) something is wrong - the wrong normalisation, a mis-scaled input, or the
      wrong channel order - and the model is confidently wrong.

Feeding the SAME recorded windows through the exported int8 file and printing
the raw logits distinguishes them. If the logit margin is genuinely large on
good air, (a) holds and 100% is honest. If the margin is small but the rounded
probability reads 100, the quantisation is too coarse and worth widening.

Run:
    PYTHONPATH=. python -m ml.scripts.check_confidence_saturation
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def main() -> int:
    import tensorflow as tf

    from ml.src.config import PipelineConfig
    from ml.src.dataset import load_all
    from ml.src.preprocess import clean, select_feature_columns
    from ml.src.training.stage1_cv import _build_split_data

    tfl = Path("ml/artifacts/tflite/stage1_cnn_int8.tflite")
    params = json.loads(Path("ml/artifacts/tflite/stage1_model_params.json").read_text())

    interp = tf.lite.Interpreter(model_path=str(tfl))
    interp.allocate_tensors()
    ind = interp.get_input_details()[0]
    outd = interp.get_output_details()[0]
    i_s, i_z = ind["quantization"]
    o_s, o_z = outd["quantization"]

    cfg = PipelineConfig(data_root="data/raw", window_size=params["window_size"],
                         window_stride=50, split_mode="file", three_way=True).resolve()
    combined, _ = load_all(cfg.data_root)
    combined = clean(combined, cfg)
    feature_cols = select_feature_columns(combined, cfg)

    print(f"int8 output step (scale) = {o_s:.4f}")
    print("  -> a probability is reported as 100% once p >= "
          f"{1 - o_s / 2:.3f}, i.e. logit margin >= "
          f"{np.log((1 - o_s / 2) / (o_s / 2)):.2f}")
    print()

    # Score every recording, so good AND moderate AND poor are covered.
    import torch
    from ml.src.training.model import build_model
    ckpt = torch.load("ml/artifacts/stage1_cv_good_7_wd3.pt",
                      map_location="cpu", weights_only=False)
    model = build_model(ckpt["n_channels"], len(ckpt["class_names"]),
                        ckpt["window_size"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    names = ["not_good", "good"]
    print(f"{'recording':<34} {'n':>4} {'raw n03':>8} "
          f"{'logit margin':>13} {'p_good':>7} {'reported':>9}")
    print("-" * 82)

    # Score each recording's OWN windows. Do NOT go through _build_split_data:
    # it treats the named file as the validation set, so X_train excludes
    # exactly the windows being asked about (that mistake made poor air read
    # p_good=0.998 on the first run of this script).
    import torch
    from ml.src.preprocess import build_windows_with_source

    X_flat, y3, cls_names, sources = build_windows_with_source(
        combined, feature_cols, cfg
    )
    X_all = (X_flat.reshape(-1, cfg.window_size, len(feature_cols))
             .transpose(0, 2, 1).astype(np.float32))
    # Normalise with the SAME mean/std the model was trained with.
    mean = np.asarray(ckpt["mean"], dtype=np.float32)
    std = np.asarray(ckpt["std"], dtype=np.float32)
    X_all = (X_all - mean[None, :, None]) / std[None, :, None]
    n03_col = feature_cols.index("n03")

    if ind["shape"][1] == params["window_size"]:
        def to_tf(a):
            return np.transpose(a, (0, 2, 1))
    else:
        def to_tf(a):
            return a

    for label in ("good", "moderate", "poor"):
        for f in sorted(Path(f"data/raw/{label}").glob("*.csv")):
            sel = sources == f.name
            if not sel.any():
                continue
            X = X_all[sel]
            Xt = to_tf(X)

            margins, pgoods = [], []
            for i in range(len(Xt)):
                x = Xt[i:i + 1]
                q = np.clip(np.round(x / i_s) + i_z, -128, 127).astype(np.int8)
                interp.set_tensor(ind["index"], q)
                interp.invoke()
                raw = interp.get_tensor(outd["index"])[0]
                logits = (raw.astype(np.float32) - o_z) * o_s
                margins.append(float(logits[1] - logits[0]))
                e = np.exp(logits - logits.max())
                pgoods.append(float(e[1] / e.sum()))

            raw_n03 = float(np.median(X[:, n03_col, :]) * std[n03_col]
                            + mean[n03_col])
            pg = float(np.mean(pgoods))
            margin = float(np.mean(margins))
            rep = "100%" if pg >= 1 - o_s / 2 else f"{pg * 100:.0f}%"
            print(f"{f.name:<34} {len(pgoods):>4} {raw_n03:>8.0f} "
                  f"{margin:>13.2f} {pg:>7.3f} {rep:>9}")

    print()
    print("Reading this table:")
    print("  logit margin ~ 0 with reported 100%  -> quantisation too coarse (BUG)")
    print("  logit margin >> 3 with reported 100% -> genuine saturation (honest)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
