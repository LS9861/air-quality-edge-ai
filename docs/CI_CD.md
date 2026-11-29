# CI/CD for Air Quality Edge AI

The pipeline has three workflows. They are separate because they need three
different kinds of machine:

| Workflow | Trigger | Machine | What it proves |
|---|---|---|---|
| [`ci.yml`](../.github/workflows/ci.yml) | push to `main`, pull request, manual | GitHub-hosted Ubuntu | The Python code and repo guards pass, and the ESP32-C3 image compiles and fits in flash |
| [`release.yml`](../.github/workflows/release.yml) | push a `v*` tag | GitHub-hosted Ubuntu | A tagged commit produces a GitHub Release with flashable binaries and checksums |
| [`hardware.yml`](../.github/workflows/hardware.yml) | manual only | **your** Windows PC with the board attached | The firmware boots on a real ESP32-C3 and streams valid CSV (optionally an ML verdict) |

```
push / PR ──► ci.yml ──┬─► python-tests ──► repo guards + pytest
                       └─► firmware     ──► build + size gate + artifact

tag v1.2.3 ─► release.yml ─► build (same recipe) ─► GitHub Release + SHA256SUMS

Run workflow ─► hardware.yml ─► self-hosted runner ─► flash + serial assertions
```

The inline comments in each file explain every step. This document covers the
things that are not visible from a single file: setup, operation, and why the
pieces are shaped this way.

---

## 1. What is tested, and what is deliberately not

### Python tests in CI

`python -m pytest ml/tests -q` runs the split, truncation-guard and
header-formatting tests. The data-dependent tests (balanced folds, rotation,
mode-safe folds) are **not** collected in CI because `data/raw/**/*.csv` is
git-ignored; a clean checkout has no recordings. `ml/tests/conftest.py` detects
that and excludes exactly those modules, and CI sets `AQ_SKIP_DATA_TESTS=1` to
make the intent explicit.

Run the full suite locally, where the recordings exist:

```powershell
python -m pytest ml/tests -q
```

### Firmware in CI

The build uses the same composite action as the release:

```
.github/actions/build-firmware/action.yml
```

It regenerates the model headers, creates a placeholder `secrets.h`, compiles,
checks the flash budget, builds a merged image and writes `SHA256SUMS.txt`.
Regenerating the headers matters: the committed `.tflite` and sidecar are the
source of truth, and CI proves they still produce a compilable firmware.

### What CI cannot test

- Sensor physics, OLED rendering, WiFi/TLS, or real power consumption.
- The ML model's accuracy on new air. That needs recorded data and a retrain.
- Anything that requires the board. That is what `hardware.yml` is for.

Pretending CI covers those would be worse than saying it does not.

---

## 2. Why `firmware/models/` is committed

`firmware/include/aq_model_data.h` and `aq_norm_params.h` are generated. They
are git-ignored, and CI regenerates them. The inputs that *are* committed are:

- `firmware/models/stage1_cnn_int8.tflite` (~5 KB)
- `firmware/models/stage1_model_params.json` (~2.4 KB)

This keeps one source of truth (the exported model), keeps generated code out of
review diffs, and still lets a fresh clone build. `ml/scripts/export_pipeline.sh`
copies the two files here after a retrain; commit them together with the
firmware change that consumes them.

If you prefer to commit the generated headers instead, you can, but then the
`.tflite` and the C array can disagree without CI noticing. The current layout
was chosen to make that impossible.

### Credentials in CI-built firmware

CI and release builds copy `firmware/include/secrets.example.h` to `secrets.h`,
so the binary contains the placeholder WiFi/API values. WiFi and weather stay
offline (`--` on the OLED); sensors, CSV logging and ML are unaffected.

That is deliberate: a real `secrets.h` compiled into a public release would be
extractable from the binary, and committing it would leak the credentials. If
you want the network features, build locally with your own `secrets.h`:

```powershell
copy firmware\include\secrets.example.h firmware\include\secrets.h
# edit it, then:
pio run -d firmware -t upload --upload-port COM3
```

A future improvement is runtime provisioning (WiFiManager or NVS), which would
let one release image work on any network without embedding credentials.

---

## 3. One-time setup on GitHub

1. Push the repository (Actions is enabled by default on public repositories).
2. Open **Actions** and run **CI** once with the *Run workflow* button.
3. Check that the `firmware` job produced the `firmware-esp32c3-ci` artifact.
4. Optional: protect `main` under **Settings → Branches** and require the two CI
   checks (`Python tests & repo guards`, `Build ESP32-C3 firmware`) before merge.

No repository secrets are needed. The workflows use the automatic
`GITHUB_TOKEN`, and the firmware build only needs placeholder credentials.

### Costs and caching

The PlatformIO toolchain is ~1 GB. The composite action caches `~/.platformio`
keyed on `firmware/platformio.ini`, so the first run is slow and later runs are
about a minute. CI artifacts expire after 14 days; releases are permanent.

---

## 4. One-time setup: hardware runner (Windows)

The hardware workflow runs on a **self-hosted runner**, because GitHub-hosted
runners have no USB port.

### 4.1 Register the runner

1. On GitHub: **Settings → Actions → Runners → New self-hosted runner**.
2. Choose **Windows** / **x64**, then run the downloaded `config.cmd`:

   ```powershell
   .\config.cmd --url https://github.com/LS9861/air-quality-edge-ai `
                --token <TOKEN_FROM_GITHUB> `
                --labels esp32c3
   ```

   GitHub adds `self-hosted`, `Windows` and `X64` automatically. The custom
   `esp32c3` label is what `hardware.yml` targets; without it the job stays
   queued forever.

3. Start it interactively first (easiest while testing):

   ```powershell
   .\run.cmd
   ```

   For an always-on setup, install it as a service:

   ```powershell
   .\svc.cmd install
   .\svc.cmd start
   ```

   **COM port access:** a service running as `LocalSystem` may not see the
   user's COM port or may lack permission. If the job cannot open `COM3`, run
   the runner interactively under your account, or grant the service account
   access to the device.

### 4.2 Tell the workflow which port

The script auto-detects Espressif/CH340/CP210x/FTDI ports. If you have several,
set the port explicitly in the **Run workflow** dialog (`COM3`, `COM7`, ...).

### 4.3 Security

A self-hosted runner executes the code of whatever ref you dispatch. That is why
`hardware.yml` has **only** `workflow_dispatch` - never add `pull_request` to it.
If you want a second pair of eyes, create an Environment named `hardware` under
**Settings → Environments** and add required reviewers; the workflow already
references it.

---

## 5. Everyday operation

### Pull request

Push a branch and open a PR. Two checks appear:

- **Python tests & repo guards**
- **Build ESP32-C3 firmware**

The firmware job's run page shows a *ESP32-C3 firmware size* section with the
current flash usage. Download the `firmware-esp32c3-ci` artifact if you want to
flash exactly what CI built.

### Release

```powershell
git tag v1.2.3
git push origin v1.2.3
```

`release.yml` validates the tag shape, builds, and publishes:

- `air-quality-edge-ai-v1.2.3-esp32c3.bin` - merged image, flash at `0x0`
- `firmware.bin`, `bootloader.bin`, `partitions.bin` - separate images
- `SHA256SUMS.txt`

Tags with a suffix (`v1.2.3-rc1`) are marked as prereleases. Re-running a failed
publish replaces the assets instead of failing because the release exists.

### Hardware smoke test

**Actions → Hardware smoke test (ESP32-C3) → Run workflow**, choose the branch
and options:

| Input | Meaning |
|---|---|
| `port` | `COM3`, or empty to auto-detect |
| `flash` | Upload the build before testing (default `true`) |
| `expect_ml` | Wait for `# ML ...` (needs ~100 s of window + inference) |
| `require_sensors` | Also require PMS5003 frames and a real DHT22 reading |

The job uploads `hw-serial.log` even when it fails, so a board that does not
boot leaves evidence.

Run the same test locally without GitHub:

```powershell
pio run -d firmware
python ci/hw_test.py --port COM3 --flash --expect-ml --require-sensors
```

---

## 6. Flashing a release

### Merged image (recommended)

```powershell
esptool.py --chip esp32c3 write_flash 0x0 air-quality-edge-ai-v1.2.3-esp32c3.bin
```

The merged image contains the bootloader, partition table and application. It is
built for a 4 MB ESP32-C3 with the layout in `firmware/partitions.csv`.

### Separate images

```powershell
esptool.py --chip esp32c3 write_flash `
  0x0      bootloader.bin `
  0x8000   partitions.bin `
  0x10000  firmware.bin
```

### From source

```powershell
pio run -d firmware -t upload --upload-port COM3
```

### Verify the download

```powershell
Get-FileHash .\air-quality-edge-ai-v1.2.3-esp32c3.bin -Algorithm SHA256
Get-Content .\SHA256SUMS.txt
```

The hashes must match. If they do not, do not flash the file.

---

## 7. The hardware test's assertions

`ci/hw_test.py` parses the same serial output a human sees:

| Assertion | Catches |
|---|---|
| Boot banner `Air Quality Edge AI (inference)` | Wrong/blank firmware, boot loop |
| CSV header equals `CSV_HEADER` from `config.h` | Schema drift that would corrupt recordings |
| At least 3 complete, numeric 16-column rows | Dead sensor path, broken serial output |
| `# ML ...` line (optional) | Model failed to load, window never fills |
| PMS `frames_ok > 0` (optional) | UART wiring/power problem |
| A temperature above `-999.0` (optional) | DHT22 wiring/power problem |

It does not assert the *class* is correct - that is a data/ML question, not a
smoke test. Record a labelled session if you want to evaluate accuracy.

---

## 8. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `check_repo.py` fails: "multiple entry points" | Two `setup()` files active | Rename the unused one to `*.cpp.disabled` |
| `check_repo.py` warns model files are untracked | Forgot `git add` | `git add firmware/models` |
| Firmware job: `CSV_HEADER not found` | `config.h` edited | Restore the `#define CSV_HEADER "..."` line |
| Firmware job: static_assert about classes/channels | Sidecar and firmware disagree | Regenerate from the matching stage-1 model; see `firmware/models/README.md` |
| Size gate fails | Model/library grew past 90% | Shrink the model, or enlarge the app slot in `partitions.csv` **and** update the merge offsets |
| Hardware job stuck "Waiting for a runner" | No runner with `esp32c3` label | Register/label the runner, start it |
| `could not open COM3: Access is denied` | Port used by another program (serial monitor, Arduino IDE) or runner service lacks permission | Close the other program; run the runner as your user |
| `no ML verdict` | Window still filling (100 s) or model failed to load | Increase `--ml-timeout`; check the `# [ml]` boot lines |
| Release job: tag invalid | Tag is not `vX.Y.Z` | Delete and re-tag correctly |

---

## 9. Why the pipeline is shaped this way

- **Build once, reuse the recipe.** CI and release call the same composite
  action, so a release cannot differ from the build that was tested.
- **Keep secrets out of CI.** The build only needs `secrets.example.h`; real
  credentials stay on your machine.
- **Fail before flashing, not after.** The size gate and the repo guards catch
  problems that would otherwise appear as a bricked board or a mislabelled CSV.
- **Physical actions are manual.** Flashing hardware is not idempotent and
  depends on a desk, a cable and a board. A human choosing the ref and clicking
  Run is the correct amount of friction.
- **Ship a single merged image.** It removes the most common field error:
  flashing the app at the wrong offset.
