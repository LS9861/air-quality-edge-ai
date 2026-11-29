# Versioned model inputs

These two files are the only model artefacts that belong in git:

| File | What it is |
|---|---|
| `stage1_cnn_int8.tflite` | The deployed 2-class stage-1 CNN, int8 quantised (~5 KB) |
| `stage1_model_params.json` | Geometry, channel order, normalisation, quantisation and the stage-2 threshold |

They are committed because CI must be able to rebuild the firmware from a clean
checkout. The generated C headers (`firmware/include/aq_model_data.h` and
`aq_norm_params.h`) are **not** committed: they are reproducible build products,
and tracking them would let the model and the firmware drift apart.

## Regenerate the headers

From the repository root:

```powershell
python -m ml.src.training.generate_model_header `
    --tflite firmware/models/stage1_cnn_int8.tflite `
    --out firmware/include/aq_model_data.h

python -m ml.src.training.generate_norm_params `
    --params firmware/models/stage1_model_params.json `
    --out firmware/include/aq_norm_params.h
```

CI does exactly this before `pio run` (see
`.github/actions/build-firmware/action.yml`), so a model change that no longer
matches the firmware fails on the pull request instead of on the board.

## Updating after a retrain

`ml/scripts/export_pipeline.sh` copies the new `.tflite` and sidecar here at the
end of its export step. Commit those two files together with the firmware
changes that use them, then push. The release tag will build from them.

Do not copy `ml/artifacts/` in bulk: that directory is git-ignored for good
reasons (checkpoints, logs, plots) and is not needed to build the firmware.
