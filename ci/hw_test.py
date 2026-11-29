#!/usr/bin/env python3
"""Flash (optionally) and smoke-test a real ESP32-C3 over its serial port.

Run locally, from the repository root:

    # Build first, then test the board already connected
    pio run -d firmware
    python ci/hw_test.py --expect-ml

    # Or let this script upload the current build, then test it
    python ci/hw_test.py --flash --expect-ml

It is also the body of .github/workflows/hardware.yml, which runs it on a
self-hosted Windows runner with the board attached.

What "smoke test" means here
----------------------------
A board can boot, print a banner, and still be useless. This script checks the
contract the rest of the project depends on:

  1. the boot banner appears (the firmware actually started),
  2. the 16-column CSV header matches firmware/include/config.h exactly
     (a logger would otherwise write misaligned files),
  3. at least a few CSV rows are complete and numeric (sensors/serial path work),
  4. optionally, the ML line appears (the 50-sample window filled and the CNN ran),
  5. optionally, the PMS5003/DHT22 produced data (the board has sensors attached).

Every assertion is a line the firmware prints; there is no private debug API.
The full serial log is written to a file so a failed CI run can be diagnosed.

Exit code: 0 when every requested assertion passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    import serial
    from serial.tools import list_ports
except ImportError:  # pragma: no cover - only hit on a machine without pyserial
    print("[fail] pyserial is not installed. Run: pip install pyserial")
    raise SystemExit(1)

# Path(__file__) is <repo>/ci/hw_test.py, so parents[1] is the repo root.
ROOT = Path(__file__).resolve().parents[1]
FIRMWARE_DIR = ROOT / "firmware"
CONFIG_H = FIRMWARE_DIR / "include/config.h"
DEFAULT_LOG = ROOT / "artifacts/hw-serial.log"

# VID/PID pairs of the USB-serial bridges used on ESP32 boards. A known pair
# boosts a port's score, so a laptop with a built-in modem port still picks the
# board. Values are decimal because pyserial exposes them as ints.
KNOWN_USB_IDS = {
    (0x303A, 0x1001): "ESP32-C3 USB JTAG/serial",
    (0x303A, 0x0002): "ESP32 USB JTAG/serial",
    (0x1A86, 0x7523): "CH340",
    (0x10C4, 0xEA60): "CP210x",
    (0x0403, 0x6001): "FTDI",
}

# The header is defined once in config.h; parsing it here means the test fails
# if someone edits the firmware schema without updating the logger/docs.
CSV_HEADER_RE = re.compile(r'^\s*#define\s+CSV_HEADER\s+"([^"]+)"', re.MULTILINE)
ML_RE = re.compile(r"# ML ([A-Z]+)")
PMS_DIAG_RE = re.compile(r"# PMS diag frames_ok=(\d+)")


def find_esp_port(explicit: str | None) -> str:
    """Return the serial port to use, or exit with a helpful list."""
    if explicit:
        return explicit

    scored: list[tuple[int, str, str]] = []
    for port in list_ports.comports():
        description = " ".join(
            part for part in (port.description, port.manufacturer, port.product) if part
        )
        haystack = description.lower()

        # Bluetooth serial ports look like COM ports but are never the board.
        if "bluetooth" in haystack or "bth" in port.device.lower():
            continue

        score = 0
        label = description or "unknown device"
        if port.vid is not None and port.pid is not None:
            known = KNOWN_USB_IDS.get((port.vid, port.pid))
            if known:
                score += 100
                label = f"{known} ({description})" if description else known

        if "esp32" in haystack or "jtag" in haystack:
            score += 50
        if "usb" in haystack:
            score += 10

        scored.append((score, port.device, label))

    if not scored:
        print("[fail] no serial ports found.")
        print("       Is the board plugged in? On Windows check Device Manager > Ports.")
        raise SystemExit(1)

    scored.sort(key=lambda item: (-item[0], item[1]))
    best_score, best_port, best_label = scored[0]

    # With one port, use it even if it is not recognised: a bare board with an
    # unusual bridge is still worth trying.
    if len(scored) == 1:
        print(f"[info] using the only serial port: {best_port} ({best_label})")
        return best_port

    # Several ports and none recognised: choosing one would be a coin flip, so
    # list them and let the caller pass --port.
    if best_score == 0:
        print("[fail] several serial ports found and none looks like an ESP32:")
        for _score, device, label in scored:
            print(f"       {device}: {label}")
        print("       Re-run with --port COM<n>.")
        raise SystemExit(1)

    print(f"[info] selected {best_port} ({best_label})")
    return best_port


def open_serial(port: str, baud: int, timeout_s: float = 20.0) -> serial.Serial:
    """Open a port, retrying while Windows re-enumerates the USB device.

    After a reset or an upload the CDC device disappears for a moment and
    `COM3` can briefly report "access denied". Retrying avoids a flaky test.
    """
    deadline = time.monotonic() + timeout_s
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            return serial.Serial(port=port, baudrate=baud, timeout=0.25)
        except (serial.SerialException, OSError) as exc:
            last_error = exc
            time.sleep(0.5)
    raise serial.SerialException(f"could not open {port}: {last_error}")


def pulse_reset(ser: serial.Serial) -> None:
    """Ask the board to reboot so the boot banner is not missed.

    The classic ESP32 auto-reset circuit uses DTR for IO0 and RTS for EN.
    Setting RTS high pulls EN low; releasing it lets the board boot normally.
    DTR is kept low so IO0 stays high during boot - pulling it low as well would
    enter the serial bootloader instead of running the firmware.
    Some USB-CDC boards ignore these lines - the caller tolerates that and
    still looks for the banner.
    """
    try:
        ser.dtr = False
        ser.rts = True
        time.sleep(0.12)
        ser.rts = False
        time.sleep(0.12)
    except (serial.SerialException, OSError):
        # Not every CDC implementation exposes modem control lines. Not fatal:
        # opening the port often resets the board anyway.
        pass


def reset_and_reopen(port: str, baud: int) -> serial.Serial:
    """Pulse reset, close, then reopen after the USB device settles."""
    try:
        ser = open_serial(port, baud, timeout_s=10.0)
        pulse_reset(ser)
        ser.close()
    except (serial.SerialException, OSError):
        # If we cannot even open it now, open_serial below will retry and give
        # the real error message.
        pass

    time.sleep(1.5)
    return open_serial(port, baud)


def read_expected_header() -> str:
    """Read CSV_HEADER from config.h so the test tracks the source of truth."""
    if not CONFIG_H.is_file():
        raise SystemExit(f"[fail] cannot find {CONFIG_H}")
    text = CONFIG_H.read_text(encoding="utf-8")
    match = CSV_HEADER_RE.search(text)
    if not match:
        raise SystemExit("[fail] CSV_HEADER not found in firmware/include/config.h")
    return match.group(1).strip()


def find_pio() -> str:
    """Locate the PlatformIO executable on PATH or in its default venv."""
    pio = shutil.which("pio")
    if pio:
        return pio

    candidates = [
        Path.home() / ".platformio/penv/Scripts/pio.exe",
        Path.home() / ".platformio/penv/bin/pio",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    raise SystemExit(
        "[fail] PlatformIO not found. Install it with `pip install platformio` "
        "or use the pio executable under ~/.platformio/penv."
    )


def flash_firmware(port: str) -> None:
    """Upload the current build. `pio run -t upload` rebuilds only if needed."""
    command = [
        find_pio(), "run",
        "-d", str(FIRMWARE_DIR),
        "-t", "upload",
        "--upload-port", port,
    ]
    print("[info] flashing:", " ".join(command))
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise SystemExit(f"[fail] upload failed with exit code {result.returncode}")
    # esptool resets the board after writing; give USB time to come back.
    time.sleep(2.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ESP32-C3 hardware smoke test")
    parser.add_argument("--port", help="serial port, e.g. COM3 (default: auto-detect)")
    parser.add_argument("--baud", type=int, default=115200, help="USB serial baud")
    parser.add_argument(
        "--flash",
        action="store_true",
        help="upload the current firmware build before testing",
    )
    parser.add_argument(
        "--expect-ml",
        action="store_true",
        help="wait for the '# ML ...' verdict (needs ~100 s to fill the window)",
    )
    parser.add_argument(
        "--require-sensors",
        action="store_true",
        help="fail unless PMS5003 frames and a real DHT22 reading are seen",
    )
    parser.add_argument(
        "--min-rows",
        type=int,
        default=3,
        help="minimum complete CSV rows to accept (default: 3)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=25.0,
        help="seconds to wait for boot/header/rows (default: 25)",
    )
    parser.add_argument(
        "--ml-timeout",
        type=float,
        default=200.0,
        help="seconds to wait for the first ML verdict (default: 200)",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=DEFAULT_LOG,
        help=f"serial log path (default: {DEFAULT_LOG})",
    )
    args = parser.parse_args(argv)

    port = find_esp_port(args.port)
    expected_header = read_expected_header()

    if args.flash:
        flash_firmware(port)

    print(f"[info] opening {port} at {args.baud} baud")
    try:
        ser = reset_and_reopen(port, args.baud)
    except (serial.SerialException, OSError) as exc:
        raise SystemExit(f"[fail] {exc}")

    boot_seen = False
    header_line: str | None = None
    rows = 0
    bad_rows = 0
    ml_lines = 0
    ml_classes: set[str] = set()
    max_frames_ok = 0
    real_temperature_rows = 0
    log_lines: list[str] = []
    pending = b""

    # If an ML verdict is requested, keep reading until it appears. Otherwise
    # stop as soon as the basic contract is satisfied, which keeps local runs
    # quick.
    deadline = time.monotonic() + (args.ml_timeout if args.expect_ml else args.timeout)

    try:
        while time.monotonic() < deadline:
            raw = ser.readline()
            if not raw:
                continue

            # USB CDC delivers bytes, not lines. A read can end in the middle of
            # a CSV row, especially while WiFi/TLS work shares the loop with the
            # 2 s sensor cadence. Keep the fragment and prepend it to the next
            # read; without this, one good row is counted as two malformed ones.
            if not raw.endswith(b"\n"):
                pending += raw
                if len(pending) > 4096:  # runaway fragment, drop rather than grow
                    pending = b""
                continue
            raw = pending + raw
            pending = b""

            # Decode leniently: a browning-out board can emit partial bytes.
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                continue
            log_lines.append(line)
            print(f"  | {line}")

            if "Air Quality Edge AI" in line and "inference" in line:
                boot_seen = True
            elif line.startswith("timestamp_ms,"):
                header_line = line.strip()
            elif line.startswith("# ML "):
                ml_lines += 1
                match = ML_RE.search(line)
                if match:
                    ml_classes.add(match.group(1))
            elif line.startswith("# PMS diag"):
                match = PMS_DIAG_RE.search(line)
                if match:
                    max_frames_ok = max(max_frames_ok, int(match.group(1)))
            elif line.startswith("#"):
                # Other firmware diagnostics (# [ml], # OLED, ...) are not
                # assertions.
                continue
            elif "," not in line:
                # The Arduino core prints its own log lines, e.g.
                # "[  6861][E][WiFiClientSecure.cpp:144] connect(): -1".
                # They have no commas; they are diagnostics, not broken CSV.
                continue
            else:
                fields = line.split(",")
                if len(fields) != 16:
                    bad_rows += 1
                    continue
                try:
                    values = [float(field) for field in fields]
                except ValueError:
                    bad_rows += 1
                    continue

                rows += 1
                # temp_c is column 14 (zero-based) and is -999.0 when the DHT22
                # read failed; anything above -900 is a real measurement.
                if values[14] > -900.0:
                    real_temperature_rows += 1

            # Stop early only when every requested assertion has already passed.
            # The sensor conditions must be part of this test: otherwise a run
            # with --require-sensors can exit after min-rows before the first
            # "# PMS diag" line and fail for the wrong reason.
            basic_ok = boot_seen and header_line == expected_header and rows >= args.min_rows
            ml_ok = ml_lines > 0 or not args.expect_ml
            sensors_ok = (
                not args.require_sensors
                or (max_frames_ok > 0 and real_temperature_rows > 0)
            )
            if basic_ok and ml_ok and sensors_ok:
                break
    except (serial.SerialException, OSError) as exc:
        print(f"[warn] serial read stopped: {exc}")
    finally:
        ser.close()

    # Persist the log before judging, so a failure still leaves evidence.
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    # ------------------------- verdict -------------------------
    failures: list[str] = []

    if boot_seen:
        print("[ok] boot banner seen")
    else:
        failures.append("boot banner not seen (is the inference firmware flashed?)")

    if header_line is None:
        failures.append("CSV header not seen")
    elif header_line == expected_header:
        print("[ok] CSV header matches config.h")
    else:
        failures.append(
            "CSV header does not match config.h\n"
            f"       expected: {expected_header}\n"
            f"       device:   {header_line}"
        )

    if rows >= args.min_rows:
        print(f"[ok] received {rows} complete CSV row(s)")
    else:
        failures.append(f"only {rows} complete CSV row(s), need {args.min_rows}")

    if bad_rows:
        # Malformed rows are reported but are not fatal on their own: a reset in
        # the middle of a line can truncate one. The min-rows check above is the
        # real signal that the stream is healthy.
        print(f"[warn] skipped {bad_rows} malformed line(s)")

    if args.expect_ml:
        if ml_lines:
            print(f"[ok] ML verdict seen ({ml_lines} line(s), class {sorted(ml_classes)})")
        else:
            failures.append(
                f"no ML verdict within {args.ml_timeout:.0f}s "
                "(window is 50 samples x 2 s = 100 s; then inference)"
            )

    if args.require_sensors:
        if max_frames_ok > 0:
            print(f"[ok] PMS5003 frames received (frames_ok={max_frames_ok})")
        else:
            failures.append("no PMS5003 frames; check the UART wiring/power")

        if real_temperature_rows > 0:
            print("[ok] DHT22 produced at least one real temperature reading")
        else:
            failures.append("DHT22 only produced -999.0; check the data pin/power")

    print()
    print(f"serial log: {args.log}")

    if failures:
        print()
        for failure in failures:
            print(f"[fail] {failure}")
        return 1

    print("PASS: hardware smoke test satisfied every requested check.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[info] interrupted")
        raise SystemExit(130)
