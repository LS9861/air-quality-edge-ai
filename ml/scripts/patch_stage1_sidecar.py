"""Add poor_n03_threshold to an existing stage-1 sidecar, in place.

The export already ran; re-running it just to add one JSON key would cost a
full TensorFlow start-up. This patches the sidecar and nothing else.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ml.src.training.two_stage_data import DEFAULT_POOR_THRESHOLD  # noqa: E402

path = Path("ml/artifacts/tflite/stage1_model_params.json")
data = json.loads(path.read_text())
data["poor_n03_threshold"] = float(DEFAULT_POOR_THRESHOLD)
path.write_text(json.dumps(data, indent=2))
print(f"patched {path}: poor_n03_threshold={data['poor_n03_threshold']}")
print(f"classes: {data['class_names']}  input_shape {data['input_shape']}")
