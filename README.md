# Air Quality Edge AI

[![CI](https://github.com/LS9861/air-quality-edge-ai/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LS9861/air-quality-edge-ai/actions/workflows/ci.yml)
[![Release](https://github.com/LS9861/air-quality-edge-ai/actions/workflows/release.yml/badge.svg)](https://github.com/LS9861/air-quality-edge-ai/actions/workflows/release.yml)

An ESP32-C3-based environmental monitoring system that streams raw sensor data
and (eventually) runs an on-device ML classifier to detect air quality states:

| State    | Meaning                                   |
|----------|-------------------------------------------|
| `GOOD`     | Clean air (e.g. window open)              |
| `MODERATE` | Stale / indoor air (e.g. window closed)   |
| `POOR`     | Smoke / elevated pollutants (e.g. candle) |

## Hardware

| Component | Interface | ESP32-C3 pin | Notes                                   |
|-----------|-----------|--------------|-----------------------------------------|
| PMS5003   | UART      | RX `GPIO20`, TX `GPIO21` | 9600 baud, 32-byte frames |
| MQ-135    | Analog ADC| `GPIO0` (ADC1_CH0)       | Use a voltage divider (5V -> <=3.3V) |
| DHT22     | Digital   | `GPIO10`                 | Temp / humidity |
| OLED SSD1306 | I2C    | SDA `GPIO8`, SCL `GPIO9` | 128x64, addr `0x3C`, **3.3 V only** |
| Status LEDs | GPIO    | `GPIO4/5/6`              | GOOD / MODERATE / POOR (Phase 6) |

<img width="600" alt="air quality monitor circuit diagram" src="docs/airqualitymonitor_CircuitDiagram.png" />

Board: **ESP32-C3-DevKitM-1** (RISC-V, native USB-CDC).

## Repository layout

```
firmware/            PlatformIO project (C++)
  include/config.h   Pins, sampling params, CSV schema
  src/main.cpp                 Dev firmware: sensors + OLED + WiFi/weather + LEDs
  src/raw_data_collection.cpp  Collect firmware: sensors -> 16-col CSV only (no OLED/WiFi)
  src/sensor_test.cpp          Bring-up harness (DHT22 + OLED + MQ-135 + PMS5003)
  src/sensors.cpp    MQ-135 + DHT22 drivers
  src/pms5003.cpp    PMS5003 UART parser (non-blocking state machine)
  src/display.cpp    SSD1306 OLED rendering + interim AQ status heuristic
  src/net.cpp        WiFi + SNTP (Stuttgart) + OpenWeatherMap (dev firmware only)
  src/i2c_scan.cpp   Boot-time I2C bus scanner (diagnostic)
  include/secrets.example.h  Template for WiFi creds + OWM key (copy to secrets.h)
  partitions.csv     Custom partition table (~3 MB app slot for ML headroom)
  models/            Versioned model inputs; the C headers are regenerated from them

> Only one `setup()`/`loop()` may be active at a time. To switch firmware,
> rename the unwanted main to `*.cpp.disabled` (PlatformIO ignores it) and the
> desired one to `*.cpp`. `.disabled` files are tracked in git.

logger/              Host-side serial -> CSV recorder
  session_logger.py  Named-session recorder (e.g. "good1" -> data/raw/good/good_1_<ts>.csv)
  logger.py          Older menu-based recorder (scene label -> data/raw/<scene>/)
  _bootcapture.py    Reset board + capture boot/serial output (diagnostic)

data/
  raw/{good,moderate,poor}/   Recorded CSVs per scene (contents git-ignored)
  processed/                  Preprocessed feature windows (git-ignored)

ml/                  Training / preprocessing / export pipeline
  notebooks/         Exploration

docs/                Design notes
ci/                  CI helpers (repo guards, flash-size gate, hardware smoke test)
.github/workflows/   CI, release and hardware-in-the-loop workflows
.github/actions/     Shared firmware build recipe used by CI and release
firmware/models/     Versioned model inputs; generated headers are rebuilt from them
```

## Data schema (16 raw columns)

```
timestamp_ms,
pm1_cf1,pm25_cf1,pm10_cf1,
pm1_atm,pm25_atm,pm10_atm,
n03,n05,n10,n25,n50,n100,
mq135_raw,temp_c,hum_pct
```

> **Note:** The PMS5003 used is a clone whose *mass* fields stay zero; the
> *particle count* fields (`n03`..`n100`) carry the real signal. All values are
> recorded raw - the ML stage decides which features to use. DHT read failures
> are written as `-999.0`.

## OLED display

A 0.96" SSD1306 (128x64, I2C at `0x3C`) shows live readings. The module is a
**dual-color** panel: the top 16 px band is yellow, the rest is blue.

The inference firmware uses `display_update_env_ml()`:

```
[yellow]  Temp:23.1C Hum:57%
[blue]    AQ: GOOD 100%
[blue]    Sun 29 Nov 22:14
[blue]    Dust(n0.3):412
[blue]    Gas(MQ):650 Out:2C
```

The second line is the classifier verdict; the confidence appears only after a
full 50-sample window. The date line shows `-- -- --- --:--` until SNTP has
synced. If WiFi/weather is unavailable, the last line keeps the gas reading and
omits `Out:`. Status is abbreviated to keep the line uniform: `GOOD` / `MOD` /
`POOR`.

The older `display_update_env()` layout (`Room Air: ...`, `City: ...`) is still
in `display.cpp` for reference but is no longer called by `main.cpp`.

If only the top one or two lines are visible, the panel is probably a 128x32
module while `config.h` says `OLED_HEIGHT 64`. Set it to 32 and expect fewer
rows; see the comment in `config.h`. If the screen stays blank, the firmware
logs `# OLED init failed` and continues logging normally.

## Network & weather (dev firmware)

The dev firmware (`src/main.cpp`) connects to WiFi and shows a connected
weather-station screen on the OLED (the `display_update_env()` layout above).

- **WiFi** — 2.4 GHz only (ESP32-C3 has no 5 GHz radio), non-blocking. The
  sampling/CSV loop runs regardless of connection state.
- **Time** — SNTP with the `Europe/Berlin` TZ (`CET-1CEST,M3.5.0,M10.5.0/3`),
  auto DST. Stuttgart local time.
- **Weather** — OpenWeatherMap "current weather" for `Stuttgart,DE` (metric),
  fetched every 15 min over HTTPS.
- **Fail-safe** — if WiFi or the API is unavailable, the affected lines show
  `--` (e.g. `-- -- --- --:--`, `--C --`). CSV logging is never affected.

**Setup:** copy the secrets template and fill in your values (git-ignored):

```powershell
cd firmware
copy include\secrets.example.h include\secrets.h
# edit include\secrets.h: WIFI_SSID, WIFI_PASSWORD, OWM_API_KEY
```

The data-collection firmware (`raw_data_collection.cpp`) does **not** include
`net.h` and stays lean (no WiFi / TLS). See the switching note in that file.

## Quick start

### Firmware

```powershell
# The C headers for the model are generated, not committed. Build them from the
# versioned model inputs first (CI does this automatically):
python -m ml.src.training.generate_model_header `
    --tflite firmware/models/stage1_cnn_int8.tflite `
    --out firmware/include/aq_model_data.h
python -m ml.src.training.generate_norm_params `
    --params firmware/models/stage1_model_params.json `
    --out firmware/include/aq_norm_params.h

# Build & flash (PlatformIO)
cd firmware
& "$env:USERPROFILE\.platformio\penv\Scripts\pio.exe" run -t upload
& "$env:USERPROFILE\.platformio\penv\Scripts\pio.exe" device monitor
```

### Data logging

Flash the **data-collection firmware** first (16-column raw schema), then run
the named-session logger. Pass an optional session name; it is auto-detected
along with the COM port, in any order.

```powershell
pip install pyserial

# Name a session -> data/raw/<class>/<name>_<timestamp>.csv
python logger/session_logger.py good1        # -> data/raw/good/good_1_<ts>.csv
python logger/session_logger.py moderate1    # -> data/raw/moderate/moderate_1_<ts>.csv
python logger/session_logger.py poor1        # -> data/raw/poor/poor_1_<ts>.csv

# No argument: prompts for the name, auto-detects the port
python logger/session_logger.py

# Explicit port (same result; order-independent)
python logger/session_logger.py COM3 good1
```

- The **first word must be a class** (`good` / `moderate` / `poor`) — it chooses
  the training folder. The rest is a free label, so you can record many
  sessions per class: `good1`, `good2`, `good3`, `moderate1`, ...
- `good1` / `good 1` / `good-1` / `Good1` all resolve to `good` + `good_1`.
- Press **Ctrl+C** to stop. The header is written immediately and rows are
  flushed as they arrive, so even a short run leaves a valid CSV.
- `#`-prefixed diagnostic lines are skipped; malformed rows are skipped and
  reported (never silently dropped). Fragment-tolerant line reassembly.

> The logger expects the **16-column** schema from `raw_data_collection`. The
> development/bring-up firmware streams different columns and is not meant for
> recording.

## Roadmap

- [x] Sensor bring-up (MQ-135, DHT22, PMS5003) & 16-column raw CSV stream
- [x] OLED (SSD1306) live display + status LEDs
- [x] All-sensor bring-up verification (per-sensor + combined test firmware)
- [x] Named-session logger (`good1`, `moderate1`, ... -> per-class folders)
- [x] Multi-hour logger with per-scene folder labelling
- [ ] Record GOOD / MODERATE / POOR datasets
- [ ] Preprocessing + feature engineering (`ml/`)
- [ ] Train 3-class classifier
- [ ] Export model to ESP32 (TFLite / C array) and drive status LEDs

## CI/CD

| Workflow | Trigger | What it proves |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | push to `main`, pull request | Python tests and repo guards pass; the ESP32-C3 firmware compiles, fits its 3 MB slot, and is uploaded as an artifact |
| [`release.yml`](.github/workflows/release.yml) | push a `v*` tag | The tagged commit produces a GitHub Release with a merged factory image, separate flash images, and `SHA256SUMS.txt` |
| [`hardware.yml`](.github/workflows/hardware.yml) | manual, self-hosted runner | The firmware boots on a real ESP32-C3, prints the exact CSV schema, and (optionally) produces an ML verdict |

The build recipe is shared by CI and release
([`.github/actions/build-firmware/action.yml`](.github/actions/build-firmware/action.yml)),
so a release is built with the same flags that were tested on the pull request.

```powershell
# Release: tag -> build -> GitHub Release
git tag v1.2.3
git push origin v1.2.3

# Hardware smoke test on the board attached to this PC
python ci/hw_test.py --port COM3 --flash --expect-ml --require-sensors
```

Full setup, including the Windows self-hosted runner and COM-port permissions:
[docs/CI_CD.md](docs/CI_CD.md). The generated model headers are not committed;
CI rebuilds them from `firmware/models/` before every compile.

> CI and release builds use the placeholder credentials from
> `secrets.example.h`, so their WiFi/weather features stay offline. Build
> locally with your own `secrets.h` for a networked firmware; never commit it.

## License

See [LICENSE](LICENSE).
