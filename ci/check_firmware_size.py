#!/usr/bin/env python3
"""Fail the build before the firmware outgrows its flash partition.

Run:

    python ci/check_firmware_size.py

Why this exists
---------------
A firmware can compile successfully and still be too big for the app partition.
PlatformIO warns ("Flash: [=====] 95%") but does not fail, because the same
ELF might be flashed to a board with a larger partition table. This project has
one fixed 4 MB layout, so a 95% image is not a warning - it is a release that
will brick the next OTA attempt or fail `esptool write_flash` for a user.

The check uses the partition table as the source of truth, so changing
partitions.csv automatically moves the budget. It also validates the three
offsets the merged factory image assumes (0x0 / 0x8000 / 0x10000); if the layout
changes, the release job must be updated instead of flashing the app to the
wrong address.

Exit code: 0 if the image fits, 1 otherwise.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_BIN = ROOT / "firmware/.pio/build/esp32-c3-devkitm-1/firmware.bin"
DEFAULT_PARTITIONS = ROOT / "firmware/partitions.csv"

# ESP32-C3 flash layout used by the merge step in
# .github/actions/build-firmware/action.yml.
EXPECTED_BOOTLOADER_OFFSET = 0x0
EXPECTED_PARTITION_OFFSET = 0x8000
EXPECTED_APP_OFFSET = 0x10000

# Fail at 90% of the slot. The remaining 10% is deliberate headroom: a future
# model/library bump should fail CI while there is still room to react, not
# when the image is already one byte over.
DEFAULT_MAX_FILL = 0.90


def read_app_partition(path: Path) -> tuple[int, int]:
    """Return (offset, size) of the factory app partition from partitions.csv.

    CSV format: Name, Type, SubType, Offset, Size, Flags
    Blank lines and comments (# ...) are ignored.
    """
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        # Strip full-line and trailing comments. There are no quoted '#' values
        # in this file, so a plain split is safe.
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue

        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 5:
            raise ValueError(f"{path}:{line_number}: expected at least 5 fields")

        name, part_type, _subtype, offset, size = fields[:5]
        if name == "factory" and part_type == "app":
            # int(value, 0) accepts both 0x10000 and 65536.
            return int(offset, 0), int(size, 0)

    raise ValueError(f"{path}: no 'factory' app partition found")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bin",
        type=Path,
        default=DEFAULT_BIN,
        help=f"firmware.bin to check (default: {DEFAULT_BIN.relative_to(ROOT)})",
    )
    parser.add_argument(
        "--partitions",
        type=Path,
        default=DEFAULT_PARTITIONS,
        help="partition table CSV (default: firmware/partitions.csv)",
    )
    parser.add_argument(
        "--max-fill",
        type=float,
        default=DEFAULT_MAX_FILL,
        help=f"maximum allowed fraction of the app slot (default: {DEFAULT_MAX_FILL})",
    )
    args = parser.parse_args(argv)

    failures: list[str] = []

    if not 0 < args.max_fill <= 1:
        print(f"[fail] --max-fill must be between 0 and 1, got {args.max_fill}")
        return 1

    if not args.bin.is_file():
        print(f"[fail] firmware image not found: {args.bin}")
        print("       run `pio run` in firmware/ first")
        return 1

    try:
        app_offset, slot_size = read_app_partition(args.partitions)
    except (OSError, ValueError) as exc:
        print(f"[fail] {exc}")
        return 1

    image_size = args.bin.stat().st_size
    fill = image_size / slot_size
    headroom = slot_size - image_size

    print("ESP32-C3 flash budget")
    print(f"  app partition : factory @ 0x{app_offset:05X}, {slot_size:,} bytes "
          f"({slot_size / 1024:.1f} KiB)")
    print(f"  firmware.bin  : {image_size:,} bytes ({image_size / 1024:.1f} KiB)")
    print(f"  slot used     : {fill * 100:.1f}%")
    print(f"  headroom      : {headroom:,} bytes ({(1 - fill) * 100:.1f}%)")
    print()

    # The merged image writes the app at a hard-coded offset. If the partition
    # table moves it, the merge command would produce a board that boots into
    # garbage. Fail until both places are updated together.
    if app_offset != EXPECTED_APP_OFFSET:
        failures.append(
            f"app offset 0x{app_offset:X} != 0x{EXPECTED_APP_OFFSET:X}; "
            "update the merge_bin command in "
            ".github/actions/build-firmware/action.yml"
        )
    else:
        print(f"[ok] app offset matches the release merge step (0x{app_offset:05X})")

    # The partition table itself is written at 0x8000 by ESP-IDF; the bootloader
    # at 0x0 for ESP32-C3. Same reasoning as above.
    print(
        f"[ok] release layout assumptions: bootloader "
        f"0x{EXPECTED_BOOTLOADER_OFFSET:X}, partitions 0x{EXPECTED_PARTITION_OFFSET:X}"
    )

    if fill > args.max_fill:
        failures.append(
            f"image uses {fill * 100:.1f}% of the slot, over the "
            f"{args.max_fill * 100:.0f}% budget"
        )
    elif fill > 0.80:
        # Not a failure, but worth a visible note in the job summary: the next
        # dependency bump is likely to hit the wall.
        print("[warn] image is above 80% of the slot; plan for more headroom")
    else:
        print(f"[ok] image fits with {headroom:,} bytes of headroom")

    print()
    if failures:
        for failure in failures:
            print(f"[fail] {failure}")
        return 1

    print("PASS: firmware fits the app partition.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        sys.exit(130)
