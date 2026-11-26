# Project Checklist — Air Quality Edge AI

Single source of truth for progress and phase discipline.
**Rule: do not mix phases.** Finish data collection before touching
test / train / LED / display. Keep the board undisturbed during recordings.

Legend: `[ ]` todo · `[~]` in progress · `[x]` done

---

## Phase 0 — Hardware & firmware bring-up  ✅

- [x] MQ-135 (analog, voltage divider) — reading stable, responds to breath
- [x] DHT22 — temp/humidity, all reads OK
- [x] PMS5003 — frames parse (`frames_ok` climbing, `bad=0`); counts n03..n100 valid
      (mass fields are 0 on this clone — expected; use counts)
- [x] OLED SSD1306 @ 0x3C — init OK, live display
- [x] All-sensor combined `sensor_test` — all four work together
- [x] 16-column raw CSV schema validated end-to-end

## Phase 1 — Logger tooling  ✅

- [x] `logger/session_logger.py` — named sessions (`good1` -> `data/raw/good/good_1_<ts>.csv`)
- [x] Auto-detect COM port + session name, any order
- [x] Flexible names: `good1` / `good 1` / `moderate-2` / `Good1`
- [x] Robust line reassembly (no dropped rows on fragmentation)
- [x] **Per-batch flush + fsync every 30 s** (power-loss safe)
- [x] **Heartbeat every 5 min** (rows / bytes / rate / last T) + first 3 rows shown
- [x] Auto-reconnect on serial drop

## Phase 2 — DATA COLLECTION  ⏳ (current phase)

> Board runs `raw_data_collection.cpp` (16-col). Do NOT flash anything else.
> One clean scene per run; keep conditions constant for the whole run.

**Target:** ~4–6 h per class, across different times of day.

- [~] `moderate` — recording `moderate_1` (door closed) — in progress
- [ ] `moderate` — more sessions (`moderate_2`, ... at other times)
- [ ] `good` — e.g. `good_1` (window open / fresh air)
- [ ] `poor` — e.g. `poor_1` (candle / elevated pollutants)
- [ ] Roughly balanced total time per class

**Per-session procedure**
1. Warm up 15–30 min if the board was off (MQ-135 baseline).
2. Set the scene; keep it constant for the whole run.
3. `cd logger` then `python session_logger.py moderate1` (or `good1`, `poor1`).
4. Watch the first rows + heartbeats confirm it's alive.
5. Ctrl+C to stop; note it in `data/raw/RECORDING_LOG.md`.

**Do NOT during collection**
- ❌ Flash / upload / `pio run -t upload`
- ❌ Open/replug the USB (drops the serial session)
- ❌ Change firmware mode (file renames) — keep `raw_data_collection.cpp` active

---

## Phase 3 — Data review & ML  ✅ (pipeline done; accuracy data-limited)

- [x] Quick data sanity: 3 recordings per class, no gaps, values in range
- [x] 1D-CNN path (`ml/src/training/`) — replaces the sklearn RandomForest,
      which has no TFLite export path
- [x] Window-leakage addressed: `--split-by-file` holds out WHOLE recordings
- [x] **Three-way split** (`cfg.three_way`) so early stopping never sees test
- [x] Honest measurement: **92.95%** single run, **56.8% +/- 20.5%** over 5 seeds
- [x] Export: float32 (1.79e-07 err) + int8 (**91.67%**, 5.7 KB)
- [x] Op audit: 7 ops, all in the TFLM reference kernel set
- [ ] **Accuracy fix = more recordings (3 -> 5 files/class).** Proven not a
      tuning problem: stride 50/25/10 all give ~56% mean.

## Phase 4 — Deploy / on-device inference  ✅ (code done, not yet flashed)

- [x] `ml/src/training/generate_model_header.py` -> `aq_model_data.h`
- [x] `ml/src/training/generate_norm_params.py` -> `aq_norm_params.h`
- [x] `firmware/src/aq_model.cpp/.h` — TFLM interpreter, 50-sample ring buffer
- [x] Normalisation + int8 quantisation in C++ (matches training exactly)
- [x] Guards: schema check, tensor-size check, arena report, quantise clamping
- [x] Falls back to the threshold heuristic if the model fails to load
- [x] Compile-checked: **999 KB flash (31.8%), 77 KB RAM (23.5%)**
- [ ] Flash + verify on-device predictions match the host

## Phase 5 — Status LED indicator

- [x] `status_led.cpp/.h` — non-blocking `millis()` blinker, single pin GPIO4
      - GOOD = steady ON · MODERATE = ~1 s blink · POOR = fast ~200 ms blink
- [x] Wired into dev `main.cpp`, driven by the CNN verdict
- [x] Compile-check (build only, no upload)
- [ ] Flash + visual test — **only in Phase 5, after data collection**
- [ ] Confirm blink rates for each status on real hardware

## Phase 6 — Dev firmware / display polish (optional, after data)

- [ ] Optional: AQ line one size larger on OLED (`GOOD`/`MOD`/`POOR` at size 2)
- [ ] Verify weather-station layout with WiFi/NTP/OWM
- [ ] Final end-to-end demo

---

## Firmware mode — keep in sync!

The board runs ONE main at a time. Before any upload, check which is `.cpp`:

| Mode | Active file | Use for |
|------|-------------|---------|
| **Collect** (board runs this now) | `raw_data_collection.cpp` | data collection |
| Dev / inference | `main.cpp` (others `.disabled`) | sensors + CNN + OLED + LED + WiFi |
| Bring-up | `sensor_test.cpp` (others `.disabled`) | per-sensor checks |

Switching is a plain rename. Exactly ONE file may end in `.cpp`.

**Inference build RAM/flash:** 999 KB flash (31.8%), 77 KB RAM (23.5%).
**Collection build RAM/flash:** 287 KB flash (9.1%), 15 KB RAM (4.5%).

**Invariant during collection:** `raw_data_collection.cpp` is the active `.cpp`,
`main.cpp` and `sensor_test.cpp` are `.disabled`.

Quick check:
```powershell
Get-ChildItem firmware\src -Name | Where-Object { $_ -match '\.(cpp|disabled)$' }
```

---

## Current state (update as you go)

- **Board firmware:** `raw_data_collection` (16-col) — collecting
- **Data on disk:** 3 recordings per class (9 total), all verified clean
- **ML:** CNN trained + exported + compiled into firmware. 92.95% single run,
  56.8% +/- 20.5% over 5 seeds. **Accuracy needs more recordings, not tuning.**
- **Firmware inference code is complete and compile-checked** but NOT flashed.
- **Nothing flashed or uploaded during this session's collection.**

### To record more data (when you have time)
1. Confirm `raw_data_collection.cpp` is the only active `.cpp`.
2. `cd logger` then `python session_logger.py good4` (or `moderate4`, `poor4`).
3. Park, don't delete, anything questionable (`data/parked/`).
4. Target: **5 files per class** — that is the fix for the seed instability.

### To build the inference firmware
1. Rename `raw_data_collection.cpp` -> `.disabled`, `main.cpp.disabled` -> `.cpp`.
2. Regenerate headers if the model changed:
   `python -m ml.src.training.generate_model_header ...` and
   `python -m ml.src.training.generate_norm_params ...`
3. `pio run -t upload`
