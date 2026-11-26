"""Capture a few seconds of serial output from the ESP32-C3.

Releases the port on exit so a later upload is not blocked.
Usage:  python tools/serial_sniff.py [port] [seconds]
"""
import sys
import time

import serial

port = sys.argv[1] if len(sys.argv) > 1 else "COM3"
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0

print(f"# listening on {port} for {seconds:.0f}s ...", flush=True)
try:
    ser = serial.Serial(port, 115200, timeout=1)
except Exception as exc:  # noqa: BLE001
    print(f"# cannot open {port}: {exc}", flush=True)
    sys.exit(1)

end = time.time() + seconds
try:
    while time.time() < end:
        line = ser.readline()
        if not line:
            continue
        try:
            text = line.decode("utf-8", errors="replace").rstrip("\r\n")
        except Exception:  # noqa: BLE001
            continue
        if text:
            print(text, flush=True)
finally:
    ser.close()
    print("# port released", flush=True)
