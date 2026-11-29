#!/usr/bin/env python3
"""Pre-flight guards for the Air Quality Edge AI repository.

Run from anywhere:

    python ci/check_repo.py

These checks are deliberately cheap and dependency-free. They catch mistakes
that are expensive later, before CI spends minutes downloading a toolchain:

  1. Exactly one firmware entry point is active.
     PlatformIO compiles every .cpp in firmware/src. If main.cpp and
     raw_data_collection.cpp are both active, the link fails with duplicate
     setup()/loop() - or, worse, picks one and silently flashes the wrong
     firmware. The project switches entry points by renaming to .cpp.disabled,
     so this is an easy mistake to make.

  2. secrets.h and the generated model headers are NOT tracked by git.
     secrets.h contains WiFi/API credentials. The generated headers are
     reproducible build products; tracking them lets them drift from the model.

  3. The versioned model inputs are present and consistent.
     firmware/models/stage1_cnn_int8.tflite is the actual network.
     firmware/models/stage1_model_params.json describes its geometry,
     normalisation and class order. The firmware compiles only if the header
     generated from these two matches what aq_model.cpp expects. Checking the
     sidecar here turns a confusing C++ static_assert failure into a clear
     Python error.

Exit code: 0 when every check passes, 1 otherwise.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

# Path(__file__) is <repo>/ci/check_repo.py, so parents[1] is the repo root.
# Using an absolute root means the script works from any working directory.
ROOT = Path(__file__).resolve().parents[1]
FIRMWARE = ROOT / "firmware"
SRC = FIRMWARE / "src"

MODEL_TFLITE = ROOT / "firmware/models/stage1_cnn_int8.tflite"
MODEL_PARAMS = ROOT / "firmware/models/stage1_model_params.json"

# The exact channel order aq_model.cpp pushes into the CNN. If the sidecar says
# something else, the model runs but every prediction is meaningless - the
# classic silent ML bug. Keep this list in sync with aq_model.h.
EXPECTED_CHANNELS = [
    "pm1_cf1", "pm25_cf1", "pm10_cf1",
    "pm1_atm", "pm25_atm", "pm10_atm",
    "n03", "n05", "n10", "n25", "n50", "n100",
    "mq135_raw", "temp_c", "hum_pct",
]

# The firmware's three possible entry points. Exactly one may end in .cpp.
ENTRY_POINTS = ["main.cpp", "raw_data_collection.cpp", "sensor_test.cpp"]

# GIT is None when this is not a checkout (e.g. a source tarball) or git is not
# installed. The git-based checks then warn instead of failing.
GIT = shutil.which("git") if (ROOT / ".git").exists() else None


class Report:
    """Tiny result collector so every check prints the same way."""

    def __init__(self) -> None:
        self.failures = 0
        self.warnings = 0

    def ok(self, message: str) -> None:
        print(f"[ok]   {message}")

    def warn(self, message: str) -> None:
        print(f"[warn] {message}")
        self.warnings += 1

    def fail(self, message: str) -> None:
        print(f"[fail] {message}")
        self.failures += 1


def git_tracks(relative_path: str) -> bool | None:
    """Return True/False if git tracks the path, or None if git is unavailable.

    `git ls-files --error-unmatch` exits 0 only when the path is in the index.
    stderr is discarded because "did not match any file" is the normal False
    case, not an error worth printing.
    """
    if GIT is None:
        return None
    result = subprocess.run(
        [GIT, "-C", str(ROOT), "ls-files", "--error-unmatch", "--", relative_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def check_platformio_target(report: Report) -> None:
    """The hardware workflow and docs assume this exact board/env."""
    ini = FIRMWARE / "platformio.ini"
    if not ini.is_file():
        report.fail("firmware/platformio.ini is missing")
        return

    text = ini.read_text(encoding="utf-8")
    checks = {
        "env esp32-c3-devkitm-1": "[env:esp32-c3-devkitm-1]" in text,
        "board esp32-c3-devkitm-1": "board = esp32-c3-devkitm-1" in text,
        "framework arduino": "framework = arduino" in text,
        "ESP32 platform pinned": "platform = espressif32@" in text,
    }
    for label, passed in checks.items():
        if passed:
            report.ok(f"platformio.ini: {label}")
        else:
            report.fail(f"platformio.ini: missing/incorrect {label}")


def check_entry_points(report: Report) -> None:
    """Exactly one setup()/loop() implementation must be compiled."""
    active = [name for name in ENTRY_POINTS if (SRC / name).is_file()]

    if len(active) == 1:
        report.ok(f"exactly one firmware entry point is active: {active[0]}")
    elif not active:
        report.fail(
            "no active firmware entry point; rename one of "
            + ", ".join(ENTRY_POINTS)
            + " from *.cpp.disabled to *.cpp"
        )
    else:
        report.fail(
            "multiple firmware entry points are active ("
            + ", ".join(active)
            + "); exactly one must end in .cpp, the others in .cpp.disabled"
        )


def check_secrets(report: Report) -> None:
    """A tracked secrets.h means credentials are in the repository."""
    tracked = git_tracks("firmware/include/secrets.h")
    if tracked is True:
        report.fail(
            "firmware/include/secrets.h is tracked by git - remove it from the "
            "index and rotate the exposed credentials"
        )
    elif tracked is False:
        report.ok("firmware/include/secrets.h is not tracked")
    else:
        report.warn("cannot check secrets.h (git unavailable)")

    example = FIRMWARE / "include/secrets.example.h"
    if not example.is_file():
        report.fail("firmware/include/secrets.example.h is missing")
        return

    text = example.read_text(encoding="utf-8")
    # The example must keep placeholders. If it has been "helpfully" filled in,
    # the real credentials are now staged for commit.
    if "your-network-name" in text and "your-openweathermap-api-key" in text:
        report.ok("secrets.example.h still contains placeholders, not credentials")
    else:
        report.fail(
            "secrets.example.h no longer contains the placeholder values - "
            "check that real WiFi/API credentials were not added"
        )


def check_generated_headers(report: Report) -> None:
    """Generated headers are build products and must stay untracked."""
    for relative in (
        "firmware/include/aq_model_data.h",
        "firmware/include/aq_norm_params.h",
    ):
        tracked = git_tracks(relative)
        if tracked is True:
            report.fail(
                f"{relative} is tracked; regenerate it in CI instead of "
                "committing generated code"
            )
        elif tracked is False:
            report.ok(f"{relative.removeprefix('firmware/include/')} is not tracked")
        else:
            report.warn(f"cannot check whether {relative} is tracked")


def check_model_inputs(report: Report) -> None:
    """Validate the committed model + sidecar before generating C headers."""
    if not MODEL_TFLITE.is_file():
        report.fail(f"missing model: {MODEL_TFLITE.relative_to(ROOT)}")
        return
    if not MODEL_PARAMS.is_file():
        report.fail(f"missing sidecar: {MODEL_PARAMS.relative_to(ROOT)}")
        return

    blob = MODEL_TFLITE.read_bytes()
    if len(blob) < 1024:
        report.fail(f"model is suspiciously small ({len(blob)} bytes)")
    elif blob[4:8] != b"TFL3":
        # A .tflite file is a FlatBuffer whose identifier sits at byte 4.
        # Checking it catches an HTML error page saved as a model, or a Git LFS
        # pointer file, before the C++ compiler sees a 404-byte array.
        report.fail("model does not look like a TFLite FlatBuffer (missing TFL3 magic)")
    else:
        report.ok(f"model is a valid TFLite FlatBuffer ({len(blob):,} bytes)")

    try:
        params = json.loads(MODEL_PARAMS.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        report.fail(f"cannot parse model_params.json: {exc}")
        return

    required = [
        "class_names", "feature_cols", "window_size", "n_channels",
        "mean", "std", "input_shape",
        "input_scale", "input_zero_point",
        "output_scale", "output_zero_point",
        "poor_n03_threshold",
    ]
    missing = [key for key in required if key not in params]
    if missing:
        report.fail(f"model_params.json is missing keys: {missing}")
        return
    report.ok("model_params.json has every key the firmware generator needs")

    # Geometry is what the firmware's static_asserts check. Reporting it here
    # gives a much clearer message than a C++ template error.
    if params["n_channels"] != 15 or len(params["feature_cols"]) != 15:
        report.fail(
            "model expects "
            f"{params['n_channels']} channels, firmware expects 15"
        )
    elif params["feature_cols"] != EXPECTED_CHANNELS:
        report.fail(
            "model channel order differs from aq_model.cpp; predictions would "
            "be silently wrong"
        )
    else:
        report.ok("model has the 15 channels in the order the firmware pushes")

    if params["window_size"] != 50:
        report.fail(f"model window is {params['window_size']}, firmware expects 50")
    else:
        report.ok("model window size is 50 samples")

    if params["class_names"] != ["not_good", "good"]:
        report.fail(
            f"expected stage-1 classes ['not_good', 'good'], got "
            f"{params['class_names']}"
        )
    else:
        report.ok("model is the 2-class stage-1 model (not_good / good)")

    if params.get("input_shape") != [1, 15, 50]:
        report.fail(f"unexpected input_shape {params.get('input_shape')}")
    else:
        report.ok("model input shape is [1, 15, 50]")

    if not isinstance(params["poor_n03_threshold"], (int, float)):
        report.fail("poor_n03_threshold must be a number")
    else:
        report.ok(
            f"stage-2 threshold is present ({params['poor_n03_threshold']} n0.3)"
        )

    # If these files are not tracked, a clean CI checkout will not have them and
    # the build fails at the header-generation step. A warning (not a failure)
    # keeps local runs useful before the first commit.
    for path in (MODEL_TFLITE, MODEL_PARAMS):
        relative = str(path.relative_to(ROOT))
        if git_tracks(relative) is False:
            report.warn(f"{relative} is not tracked by git; remember to add it")


def main() -> int:
    print("Air Quality Edge AI - repository guards")
    print(f"repo root: {ROOT}")
    print()

    if GIT is None:
        print("[warn] git not available; skipping tracked-file checks")
        print()

    report = Report()
    check_platformio_target(report)
    check_entry_points(report)
    check_secrets(report)
    check_generated_headers(report)
    check_model_inputs(report)

    print()
    if report.failures:
        print(
            f"FAILED: {report.failures} check(s) failed, "
            f"{report.warnings} warning(s)."
        )
        return 1

    print(f"PASS: all checks passed ({report.warnings} warning(s)).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
