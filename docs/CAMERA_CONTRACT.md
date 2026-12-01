# Camera driver contract

Capture bundle **v2** and driver protocol **v1** for Robot Planner.

Status: draft of 2026-11-24 (task A1 of `docs/CAMERA_DRIVERS_PLAN_A_B.md`). Nothing in the code implements it yet. The strategy behind it is in `docs/CAMERA_DRIVER_STRATEGY.md`.

## 1. Terms

- **Host:** Robot Planner (`robot_planner/drivers.py`, `robot_planner/camera.py`). It starts drivers, sends requests and reads bundles.
- **Driver:** a separate program for one family of cameras. It talks to the camera through the vendor SDK and to the host through the protocol in section 4.
- **Bundle:** one capture, a folder named `<asset_id>.rgbd` with the files of section 2.
- **Driver kit:** the Apache-2.0 package `rp_driver_kit` (folder `driver_kit/`), which implements the driver side of this contract. Drivers may use it. They do not have to.

Rules for every driver, whatever its licence:

1. It runs in its own process and talks to the host only through this protocol.
2. It imports no module of `robot_planner`.
3. It contains and calls no Ultralytics code.

## 2. Capture bundle v2

### 2.1 Files

| File | Required | Content |
|---|---|---|
| `color.png` | yes | Colour image, 8 bit per channel, 3 channels, sRGB, undistorted only by what the camera itself does. Width and height equal `color.width` and `color.height`. |
| `depth_raw.npy` | yes | Depth map, NumPy `.npy` without pickled objects, two-dimensional, the same width and height as `color.png`, **aligned to the colour image pixel for pixel**. |
| `depth_preview.png` | yes | False-colour picture of the depth for people. Invalid pixels are black. The colour scale is the driver's choice. The kit uses TURBO over 0–3000 mm, as the v1 worker did. |
| `report.json` | yes | Metadata, section 2.3. **Written last.** A bundle without `report.json`, or with `"passed": false`, is incomplete and the host discards it. |
| `ir.png` | no | Infrared image aligned to the colour image, 8 or 16 bit grey. |
| `confidence.npy` | no | Per-pixel depth confidence, `uint8` 0–255 or `float32` 0–1, aligned to the colour image. |

Other files may be present (for example the v1 `depth_raw.png`). The host ignores them.

### 2.2 Depth values

- Each value is the **distance along the optical axis (Z)** of the colour camera, not the length of the ray.
- Allowed types:
  - `uint16`: millimetres are `value * depth.scale_mm`, and `0` means no measurement;
  - `float32`: millimetres directly, with `depth.scale_mm = 1.0`; `0` or `NaN` means no measurement.
- Negative values and infinities are not allowed.

### 2.3 `report.json`

Coordinates follow the OpenCV camera convention: x to the right, y down, z forward. Pixel (0, 0) is the centre of the top-left pixel.

```json
{
  "contract": 2,
  "passed": true,
  "timestamp": "2026-11-24T10:15:00.000000+00:00",
  "camera": {
    "vendor": "Orbbec",
    "model": "Gemini 335",
    "serial": "CP1234567890",
    "firmware": "1.4.60",
    "connection": "USB3.2",
    "sdk": "2.1.2",
    "driver": "orbbec-gemini",
    "driver_version": "1.0.0"
  },
  "aligned": true,
  "color": {"width": 1280, "height": 720, "format": "OBFormat.MJPG"},
  "depth": {
    "width": 1280, "height": 720,
    "dtype": "uint16",
    "scale_mm": 1.0,
    "averaged_frames": 10,
    "averaging_min_samples": 5,
    "valid_fraction": 0.93,
    "p05_mm": 402.0, "median_mm": 455.0, "p95_mm": 520.0
  },
  "projection_intrinsic": {"width": 1280, "height": 720, "fx": 690.8, "fy": 690.5, "cx": 644.7, "cy": 364.8},
  "rgb_distortion": {"model": "BROWN_CONRADY_K6", "k1": 0.0, "k2": 0.0, "k3": 0.0, "k4": 0.0, "k5": 0.0, "k6": 0.0, "p1": 0.0, "p2": 0.0},
  "camera_settings": {"requested": {}, "applied": {}, "ranges": {}, "unsupported": []},
  "timing_ms": {"settings": 0.4, "frames": 410.2, "write": 35.0}
}
```

| Field | Required | Meaning |
|---|---|---|
| `contract` | yes | `2`. A report without it is v1 (section 2.5). |
| `passed` | yes | `true` for a complete bundle. |
| `timestamp` | yes | ISO 8601 with time zone, the time the colour frame was taken. |
| `camera.vendor`, `camera.model`, `camera.serial` | yes | Identity of the device. The serial is the one the licence names (section 6). |
| `camera.firmware`, `camera.connection`, `camera.sdk` | no | Diagnostics. |
| `camera.driver`, `camera.driver_version` | yes | Manifest `id` and `version` of the driver that wrote the bundle. |
| `aligned` | yes | Always `true` in v2. A driver that cannot align fails with `ALIGNMENT_FAILED` instead of writing an unaligned bundle. |
| `color.width`, `color.height` | yes | Size of `color.png`. `color.format` (the source format) is optional. |
| `depth.width`, `depth.height`, `depth.dtype`, `depth.scale_mm` | yes | Size, type (`uint16` or `float32`) and scale of `depth_raw.npy`; `0 < scale_mm < 100`. |
| `depth.valid_fraction`, `depth.p05_mm`, `depth.median_mm`, `depth.p95_mm` | yes | Share of valid pixels and percentiles of the valid depth in millimetres. |
| `depth.averaged_frames`, `depth.averaging_min_samples` | no | How many frames went into the saved depth and how many valid samples a pixel needed. |
| `projection_intrinsic` | yes | Pinhole parameters of the colour image, which is also the depth image. `width` and `height` equal the colour size. `fx`, `fy` > 0. |
| `rgb_distortion` | yes | Lens model of the colour image. `model` is `BROWN_CONRADY`, `BROWN_CONRADY_K6` or `NONE`. Coefficients `k1`–`k6`, `p1`, `p2`; missing ones count as 0. This is the rational model that OpenCV uses. |
| `camera_settings` | yes | What was requested and what the device accepted (section 5.3). `{}` members are allowed when the camera has no settings. |
| `timing_ms` | no | `settings`, `frames`, `write`: where the capture time went. |
| `intrinsics` | no | `rgb_intrinsic` and `depth_intrinsic` of the separate sensors, for diagnostics. |
| `extrinsics_depth_to_color` | no | `rotation` (3×3, row-major) and `translation_mm` (3) from the depth sensor to the colour camera, for diagnostics. |
| `depth_noise_mm_at` | no | Expected depth noise in millimetres at distances in millimetres, for example `{"500": 0.8, "1000": 2.5}`. |
| `ir`, `confidence` | no | File names of the optional images, when present. |

The host must not depend on fields that this table does not list.

### 2.4 Consistency checks

The host and the conformance test reject a bundle when any of these fails:

- `passed` is `true`;
- `color.png`, `depth_raw.npy` and `projection_intrinsic` agree in width and height;
- `depth_raw.npy` has the declared `dtype` and at least one valid value. A v1 report without `depth.dtype` counts as `uint16`;
- `0 < depth.scale_mm < 100`, and `scale_mm` is 1.0 for `float32`;
- the depth has no negative values and no infinities. NaN is allowed in `float32` as "no measurement";
- `valid_fraction`, `p05_mm` ≤ `median_mm` ≤ `p95_mm` agree with the saved depth. The tolerance is 0.01 absolute for the fraction (one percentage point) and 1 mm for the percentiles;
- `fx`, `fy` > 0 and `cx`, `cy` lie inside the image;
- every distortion coefficient is a finite number.

Reading a bundle for computation is more lenient than validating it. The host reader needs only the depth, its scale and the intrinsics, so it also reads v1 bundles that would fail a check above, for example a report without statistics.

### 2.5 Version 1 bundles

Bundles written by `robot_planner/camera_worker.py` up to the end of phase B have no `contract` field. The host keeps reading them, interpreting them as follows:

- `uint16` depth with `depth.scale_mm`;
- `aligned` as written;
- the model from `device`, the firmware from `firmware`;
- no serial number;
- `depth.median_frames` and `depth.median_min_samples` correspond to `averaged_frames` and `averaging_min_samples`;
- the Orbbec distortion model name may carry a prefix (`OBCameraDistortionModel.BROWN_CONRADY_K6`); the part after the last dot counts.

The earliest bundles (2026-09, for example under `artifacts/out-evidence-archive/camera-api-validation/`) also lack `projection_intrinsic` and `rgb_distortion`, and their depth is **not aligned** to the colour image: depth 848 × 480 with its own `intrinsics.depth_intrinsic`, colour 1280 × 720. For those:
- the host's report reader (`robot_planner/bundle.py`) presents `intrinsics.depth_intrinsic` under the v2 name `projection_intrinsic`, and a missing `rgb_distortion` as model `NONE`. Callers see only the v2 names, as `rgbd._read_bundle` and `charuco_worker.projection_distortion` already behave;
- whenever `aligned` is `false`, the colour-to-depth size check of section 2.4 does not apply. The depth is checked against `intrinsics.depth_intrinsic` instead, whether or not the report also has `projection_intrinsic`.

The driver kit's validator checks what drivers write, so it may reject such unaligned bundles. The host must still read them.

Checked on a v1 bundle of 2026-10 (`recordings/preview_debug/.../sample-cc3c22f0….rgbd`): colour and depth are both 1280 × 720, depth is `uint16` with `scale_mm` 1.0, `projection_intrinsic` equals the colour size, and `median_min_samples` is 5.

## 3. Driver manifest `driver.json`

```json
{
  "manifest": 1,
  "kind": "camera",
  "id": "orbbec-gemini",
  "name": "Orbbec Gemini 330 series",
  "vendor": "Orbbec",
  "version": "1.0.0",
  "protocol": 1,
  "licence": "proprietary",
  "command": ["{python}", "{dir}/driver.py"],
  "runtime": "runtime/python.exe",
  "models": ["Gemini 335", "Gemini 336"],
  "files": {"driver.py": "<sha256 hex>"}
}
```

| Field | Required | Meaning |
|---|---|---|
| `manifest` | yes | `1`. |
| `kind` | yes | `camera`. Other kinds (`plugin`) come later and share the host. |
| `id` | yes | Lower-case letters, digits and `-`, 3–40 characters, unique among drivers. |
| `name`, `vendor` | yes | For people. |
| `version` | yes | `MAJOR.MINOR.PATCH`. |
| `protocol` | yes | Protocol version the driver speaks. The host refuses an unknown one with `CAMERA_DRIVER_PROTOCOL_UNSUPPORTED`. |
| `licence` | yes | SPDX identifier, or `proprietary`. |
| `command` | yes | Program and arguments. `{dir}` is the driver folder, `{python}` the Python that runs it (below). |
| `runtime` | no | Path of the driver's own Python, relative to the folder. |
| `models` | no | Camera models the driver supports, for people. |
| `files` | no | SHA-256 of files relative to the folder. When present, the host checks them before starting and refuses a mismatch with `CAMERA_DRIVER_INVALID`. |
| `pythonpath` | no | List of folders, relative to the driver folder, that the host puts in front of `PYTHONPATH` when it starts the driver. Meant for development from the source tree (for example `["../../driver_kit"]` so that the driver finds `rp_driver_kit`). An installed driver carries the kit in its own runtime and leaves the list out. |

`{python}` resolves to the first that exists:
1. `runtime` of the manifest;
2. the environment variable `ROBOT_PLANNER_DRIVER_PYTHON`;
3. the Python of the camera runtime (`ROBOT_PLANNER_CAMERA_PYTHON` or `camera-runtime.json`), which is the Python used in development from the source tree.

**Where the host looks**, in this order:
1. `ROBOT_PLANNER_DRIVERS_DIR`, when set;
2. `%ProgramData%\RobotPlanner\drivers`;
3. the `drivers` folder beside the installed application;
4. `drivers/` in the source tree.

Each driver is a subfolder with a `driver.json`. When two folders carry the same `id`, the higher `version` wins; at equal versions, the earlier place in the list wins. The host lists every driver it found, also the ones that lost, with the reason.

## 4. Protocol v1

### 4.1 Transport

- The host starts `command` with the driver folder as the working directory.
- Environment the host sets:
  - `ROBOT_PLANNER_DRIVER_DATA`: a writable folder of this driver, `%ProgramData%\RobotPlanner\driver-data\<id>`;
  - `ROBOT_PLANNER_LICENCE_DIR`: the licence folder of section 6.
- Messages are UTF-8 JSON objects, one per line, `\n` at the end, no line breaks inside.
  - Requests go to the driver's **stdin**.
  - Responses come on its **stdout**.
- **stdout carries only protocol lines.** SDK diagnostics, prints and logs go to stderr. The host writes stderr into `driver-data/<id>/driver.log`. The v1 worker shows how: it duplicates stdout for the protocol and redirects the rest to stderr.
- One request at a time: the host sends the next request only after the response to the previous one, or after giving up on it (section 4.4).
- A response line is at most 1 MiB including the newline. A longer line, or one without a newline, is a protocol error.
- The driver ends when stdin reaches end of file. It must exit within 2 s; otherwise the host kills it.

### 4.2 Messages

Request:

```json
{"id": 7, "op": "capture", "params": {"output": "C:/.../capture-x/frames", "settings": {"color": {"exposure": 120}}, "frames": 10}}
```

Response (success, then failure):

```json
{"id": 7, "ok": true, "result": {"report": "C:/.../capture-x/frames/report.json"}}
{"id": 7, "ok": false, "error": {"code": "CAPTURE_TIMEOUT", "message": "Only 3 frame sets arrived in 20 s", "fatal": false}}
```

- `id` is an integer the host chooses. The driver echoes it.
- `fatal: true` means the driver cannot serve further requests. The host then ends the process and starts a new one for the next request.

### 4.3 Operations

| `op` | Parameters | Result | Notes |
|---|---|---|---|
| `describe` | – | `protocol`, `driver` {`id`, `version`}, `capabilities` (below), `settings_schema` (section 5.2) | Must work without a device and without a licence. |
| `list_devices` | – | `devices`: list of {`serial`, `model`, `firmware`, `connection`, `address` (IP or `null`), `licensed` (`true`, `false` or `null` when not checked)} | Must not open a device for streaming. |
| `open` | `serial` (or `null` for the only connected device), `settings` (or `null`) | `device` {`serial`, `model`, `firmware`, `connection`}, `camera_settings` (section 5.3) | Checks the licence (section 6). Opening an open device is allowed and keeps it open. |
| `capture` | `output` (folder that does not exist yet; its parent exists), `settings` (or `null` = keep), `frames` (or `null` = driver default) | `report`: path of `report.json`, absolute or relative to `output`; it must be `<output>/report.json` | Opens the only device first when none is open. On failure the driver removes `output`. |
| `get_settings` | – | `camera_settings` | Device must be open. |
| `set_settings` | `settings` | `camera_settings` | Device must be open. |
| `close` | – | `{}` | Releases the device. The process keeps running. |

**`capabilities`:**

```json
{
  "acquisition": "streaming",
  "color": true, "depth": true, "ir": false, "confidence": false,
  "averaging": {"supported": true, "default_frames": 10, "max_frames": 30},
  "working_range_mm": {"min": 260, "max": 3000},
  "typical_capture_ms": 450,
  "open_timeout_ms": 8000,
  "capture_timeout_ms": 10000,
  "idle_close_s": 30,
  "depth_noise_mm_at": null
}
```

- `acquisition` is `streaming` (the device sends frames continuously while open) or `snapshot` (one acquisition per request).
- `frames` in `capture` is the number of complete frame sets the driver collects for this capture, and the saved depth averages all of them. `averaging.default_frames` is the value used when `frames` is `null`, and `max_frames` the largest accepted. For the Orbbec Gemini, the default is 10, as the persistent worker on the cell used since 2026-10.
- `working_range_mm` may be `null` for a virtual camera without a physical range, such as the file replay driver.
- `idle_close_s` is how long the host keeps an open device without requests before it sends `close`. `null` means it never closes on its own. Today's Orbbec worker uses 30 s, because a running stream loaded the PC's USB (2026-10-24).
- The host uses `open_timeout_ms` and `capture_timeout_ms` instead of the fixed `SERVE_TIMEOUT = 10` of `camera.py`.

### 4.4 Timeouts on the host side

- `describe`, `list_devices`, `get_settings`, `set_settings`, `close`: 5 s.
- `open`: `open_timeout_ms`.
- `capture`: `capture_timeout_ms`, plus 1 s.

A request that does not answer in time counts as a fatal error. The host kills the process and reports `CAMERA_TIMEOUT`.

### 4.5 Error codes of drivers

| Code | Meaning |
|---|---|
| `REQUEST_INVALID` | Unknown `op`, missing or wrong parameter. |
| `SDK_MISSING` | The vendor SDK could not be loaded. `message` says what is missing. |
| `DEVICE_NOT_FOUND` | No device, or not the one with the given serial. |
| `DEVICE_AMBIGUOUS` | `serial` is `null` and more than one device is connected. |
| `DEVICE_BUSY` | The device is used by another program. |
| `DEVICE_LOST` | The device disappeared while open. |
| `LICENCE_REQUIRED` | No licence for this driver and serial. |
| `LICENCE_INVALID` | A licence was found, but its signature, driver or serial does not match, or it has expired. |
| `SETTINGS_INVALID` | Unknown key, wrong type or value outside the device range. `message` names the setting. |
| `CAPTURE_TIMEOUT` | Frames did not arrive in time. |
| `CAPTURE_FAILED` | Frames arrived but could not be used (format, empty depth). |
| `ALIGNMENT_FAILED` | Depth could not be aligned to the colour image. |
| `OUTPUT_INVALID` | `output` exists already or its parent does not. |
| `INTERNAL` | Anything else. |

The host reports these to the user as `CAMERA_<code>` (for example `CAMERA_LICENCE_REQUIRED`). Its own codes are:
- `CAMERA_DRIVER_NOT_FOUND`: no camera driver installed, or the configured one is missing;
- `CAMERA_DRIVER_INVALID`: bad manifest or file checksum, or no Python for `{python}` exists;
- `CAMERA_DRIVER_AMBIGUOUS`: several camera drivers are installed and none is chosen (`ROBOT_PLANNER_CAMERA_DRIVER`);
- `CAMERA_DRIVER_PROTOCOL_UNSUPPORTED`;
- `CAMERA_DRIVER_PROTOCOL_ERROR`: a line that is not a valid response, or a wrong `id`;
- `CAMERA_DRIVER_EXITED`: the process could not be started, or it ended;
- `CAMERA_TIMEOUT`;
- `CAMERA_BUNDLE_INVALID`: the consistency checks of section 2.4 failed.

## 5. Settings

### 5.1 Common vocabulary

The keys below mean the same for every camera. A driver supports those its device has and reports the rest as `unsupported`. The keys match those stored in camera profiles since 2026-10 (`CAMERA_SETTING_KEYS` in `core.py`), so existing profiles stay valid.

| Channel | Key | Type | Meaning |
|---|---|---|---|
| `color` | `auto_exposure` | bool | automatic exposure of the colour sensor |
| `color` | `exposure` | int | exposure, unit given by the schema |
| `color` | `gain` | int | gain |
| `color` | `auto_white_balance` | bool | automatic white balance |
| `color` | `white_balance` | int | white balance in kelvin |
| `depth` | `auto_exposure` | bool | automatic exposure of the depth sensor |
| `depth` | `exposure` | int | exposure, unit given by the schema |
| `depth` | `gain` | int | gain |
| `depth` | `laser` | bool | projector or laser on |

Settings that do not fit go into the channel **`vendor`**. Its keys are the driver's own and are listed in its schema (for example `vendor.laser_power`, `vendor.depth_preset`).

`settings` in requests is an object of channels, each an object of keys. A missing channel or key leaves the device untouched. A manual value whose automatic mode is on (`exposure` while `auto_exposure` is `true`) is range-checked but not written, as the v1 worker does.

### 5.2 `settings_schema`

```json
{
  "color": {
    "auto_exposure": {"type": "boolean"},
    "exposure": {"type": "integer", "unit": "100 µs", "auto_key": "auto_exposure"}
  },
  "vendor": {
    "depth_preset": {"type": "string", "enum": ["default", "high_accuracy", "high_density"],
                     "title": {"en": "Depth preset", "sk": "Predvoľba hĺbky"}}
  }
}
```

- `type` is `boolean`, `integer`, `number` or `string`.
- Optional members: `enum`, `minimum`, `maximum`, `step`, `unit`, `auto_key`, `title` (by language), `description` (by language).
- The common keys need no `title`, because the host has their texts.
- Ranges that depend on the device come in `camera_settings.ranges` after `open`, and they take precedence over `minimum` and `maximum` in the schema.

### 5.3 `camera_settings` (settings report)

The same shape as the v1 worker writes, so the frontend keeps working:

```json
{
  "requested": {"color": {"exposure": 120}},
  "applied": {"color": {"auto_exposure": false, "exposure": 120, "gain": 16}},
  "ranges": {"color": {"exposure": {"min": 1, "max": 3000, "step": 1, "default": 156}}},
  "unsupported": ["depth.gain"]
}
```

## 6. Licences

A proprietary driver may require a licence bound to the camera serial number. The kit implements the check. The format is shared with the robot model packages, which will use it later.

**File** `<anything>.rpplicense` in the folder given by `ROBOT_PLANNER_LICENCE_DIR` (`%ProgramData%\RobotPlanner\licences`):

```json
{
  "licence": 1,
  "key_id": "rp-2026-1",
  "payload": {
    "product": "driver:orbbec-gemini",
    "serial": "CP1234567890",
    "customer": "Customer s.r.o.",
    "issued": "2026-11-24",
    "expires": null,
    "features": []
  },
  "signature": "<base64 of the Ed25519 signature>"
}
```

- The signature covers the canonical bytes of `payload`: `json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")`.
- The driver contains the public keys by `key_id`, in a file `licence_keys.json` in its folder: `{"rp-2026-1": "<base64 of the 32 raw bytes of the Ed25519 public key>"}`. The seller tool prints this entry when it creates a key pair. The private key never enters the repository.
- **At `open`, the driver** reads every `*.rpplicense` in the folder. Candidates are the files whose `payload.product` is `driver:<id>` and whose `payload.serial` is the device's serial. Files that cannot be parsed, or that name another product or serial, are ignored (and logged to stderr).
  - No candidate: `LICENCE_REQUIRED`.
  - At least one candidate passes the signature and `expires` checks: the device is licensed. One valid file is enough.
  - Candidates exist, but none passes: `LICENCE_INVALID`.
- The host only stores licence files (import in Settings) and shows the `list_devices` result. It never decides about a driver licence itself.

## 7. Conformance test

`python -m rp_driver_kit.conformance <path to driver.json> [--device]` checks a driver:

- without a device:
  - the manifest;
  - `describe`;
  - `REQUEST_INVALID` for an unknown `op`;
  - a clean exit on end of stdin;
  - that stdout carries only protocol lines;
- with `--device` and a connected camera, additionally:
  - `list_devices`, `open`;
  - three `capture` requests with the bundle checks of section 2.4;
  - `get_settings`, `set_settings` with an out-of-range value (`SETTINGS_INVALID`). This check is reported as `SKIP`, not as a failure, when the driver has no integer or number setting with a range in `ranges` or in its schema;
  - `OUTPUT_INVALID` for an existing folder;
  - `close`.

A driver is accepted for Robot Planner when it passes both parts.

## 8. Versioning

- Adding optional fields to the report, to `capabilities`, or new `op` values is compatible and keeps the version numbers.
- Removing or changing the meaning of a field raises `contract` (bundle) or `protocol` (driver protocol).
- The host keeps reading every older bundle version.
