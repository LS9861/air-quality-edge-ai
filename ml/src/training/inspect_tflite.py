"""Inspect the exported int8 .tflite: ops used, sizes, and what TFLM needs.

Prints the operator list so we can confirm every op has a TFLite Micro kernel
and estimate the tensor arena / .bin size before writing any firmware.

Usage:
    python -m ml.src.training.inspect_tflite --path ml/artifacts/tflite/air_quality_cnn_int8.tflite
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Ops with a kernel in the TFLite Micro reference kernel set (tflite-micro).
TFLM_SUPPORTED = {
    "CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "ADD", "MUL", "SUB",
    "RELU", "RELU6", "SOFTMAX", "RESHAPE", "AVERAGE_POOL_2D", "MAX_POOL_2D",
    "MEAN", "PAD", "CONCATENATION", "LOGISTIC", "EXPAND_DIMS", "SQUEEZE",
    "QUANTIZE", "DEQUANTIZE", "TRANSPOSE", "STRIDED_SLICE", "GATHER", "BATCH_MATMUL",
}

# BuiltinOperator id -> name. `schema_py_generated.BuiltinOperator` in the TF
# build used here is neither an IntEnum nor exposes Name(), so decode ids with
# an explicit table covering everything this pipeline can emit.
_BUILTIN_NAMES = {
    0: "ADD", 1: "AVERAGE_POOL_2D", 2: "CONCATENATION", 3: "CONV_2D",
    4: "DEPTHWISE_CONV_2D", 6: "DEQUANTIZE", 9: "FULLY_CONNECTED",
    14: "LOGISTIC", 17: "MAX_POOL_2D", 22: "RESHAPE", 25: "SOFTMAX",
    39: "TRANSPOSE", 51: "DELEGATE", 114: "QUANTIZE",
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Inspect a .tflite model for TFLM.")
    p.add_argument("--path", required=True)
    p.add_argument("--params", default=None,
                   help="Sidecar params JSON (default: model_params.json next "
                        "to the .tflite). Point at stage1_model_params.json to "
                        "audit the two-stage model.")
    args = p.parse_args(argv)

    try:
        import tensorflow as tf
    except ImportError:
        raise SystemExit("TensorFlow is required: pip install tensorflow")

    path = Path(args.path)
    if not path.exists():
        raise SystemExit(f"Not found: {path}")

    interp = tf.lite.Interpreter(model_path=str(path))
    interp.allocate_tensors()

    in_d = interp.get_input_details()[0]
    out_d = interp.get_output_details()[0]

    print("=" * 62)
    print(f" {path.name}")
    print("=" * 62)
    print(f"size            : {path.stat().st_size / 1024:.1f} KB "
          f"({path.stat().st_size} bytes)")
    print(f"input           : {tuple(int(v) for v in in_d['shape'])} "
          f"{in_d['dtype'].__name__}")
    print(f"  quantization  : scale={in_d['quantization'][0]:.6f} "
          f"zero_point={in_d['quantization'][1]}")
    print(f"output          : {tuple(int(v) for v in out_d['shape'])} "
          f"{out_d['dtype'].__name__}")
    print(f"  quantization  : scale={out_d['quantization'][0]:.6f} "
          f"zero_point={out_d['quantization'][1]}")

    # Operator list. Read the flatbuffer directly: the host interpreter also
    # reports its XNNPACK delegate as a fake "DELEGATE" node, which does not
    # exist in the file the MCU reads. There is normally one subgraph, but we
    # iterate all of them and sum the operators so a multi-graph model is not
    # silently mis-reported.
    names: list[str] = []
    try:
        from tensorflow.lite.python import schema_py_generated as schema

        model = schema.Model.GetRootAsModel(path.read_bytes(), 0)
        # BuiltinOperator in this TF build is not an IntEnum and has no Name();
        # map the ids we care about from an explicit table instead.
        code_names = [
            _BUILTIN_NAMES.get(model.OperatorCodes(i).BuiltinCode(),
                               f"UNK{model.OperatorCodes(i).BuiltinCode()}")
            for i in range(model.OperatorCodesLength())
        ]
        for s in range(model.SubgraphsLength()):
            sg = model.Subgraphs(s)
            for i in range(sg.OperatorsLength()):
                names.append(code_names[sg.Operators(i).OpcodeIndex()])
        print(f"\nsubgraphs: {model.SubgraphsLength()}")
    except Exception as exc:  # noqa: BLE001
        print(f"\n[could not read op table from flatbuffer: {exc}]")

    if names:
        print("\noperators (from flatbuffer, i.e. what TFLM will execute):")
        counts: dict[str, int] = {}
        for n in names:
            counts[n] = counts.get(n, 0) + 1
        for n, c in counts.items():
            flag = "ok" if n in TFLM_SUPPORTED else "UNVERIFIED"
            print(f"  {n:<24} x{c}   [{flag}]")

        missing = [n for n in counts if n not in TFLM_SUPPORTED]
        print()
        if missing:
            print(f"WARNING: ops outside the known TFLM kernel set: {missing}")
        else:
            print("All ops have TFLM reference kernels.")

    # Choose the sidecar: an explicit --params wins over whatever file happens
    # to sit next to the .tflite. Without this, auditing the 2-class model
    # silently printed the 3-class class names and quantisation scales.
    sidecar = Path(args.params) if args.params else path.parent / "model_params.json"
    if sidecar.exists():
        params = json.loads(sidecar.read_text())
        print(f"\nsidecar     : {sidecar.name}")
        print(f"class_names : {params['class_names']}")
        print(f"feature_cols: {params['feature_cols']}")
        print(f"layout      : {params['layout']}")
        print(f"input_scale : {params['input_scale']:.6f}  "
              f"zero_point: {params['input_zero_point']}")
        print(f"output_scale: {params['output_scale']:.6f}  "
              f"zero_point: {params['output_zero_point']}")
        print(f"mean        : {[round(v, 4) for v in params['mean']]}")
        print(f"std         : {[round(v, 4) for v in params['std']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
