# Robot Planner driver kit

An independent Apache-2.0 camera driver package: JSON-lines protocol v1,
aligned RGB-D bundle v2, depth processing, optional Ed25519 licences and a
standalone conformance runner. Python 3.12+ and numpy are required. The
optional `licence` extra adds cryptography; no vendor SDK is included.

Implement the seven operations in a `Driver` subclass. Return the result
objects defined by the camera contract. A compact adapter looks like this:

```python
# SPDX-License-Identifier: Apache-2.0
from rp_driver_kit import Driver, serve

class CameraDriver(Driver):
    def __init__(self):
        from my_camera_sdk_adapter import Camera
        self.camera = Camera()
    def describe(self):
        return self.camera.description()
    def list_devices(self):
        return {"devices": self.camera.enumerate_without_streaming()}
    def open(self, serial=None, settings=None):
        return self.camera.open_with_licence_check(serial, settings)
    def capture(self, output, settings=None, frames=None):
        return self.camera.capture_aligned_bundle(output, settings, frames)
    def get_settings(self):
        return {"camera_settings": self.camera.settings_report()}
    def set_settings(self, settings):
        return {"camera_settings": self.camera.apply_and_read_settings(settings)}
    def close(self):
        self.camera.close()
        return {}

if __name__ == "__main__":
    serve(CameraDriver)
```

Load SDKs in the factory or constructor: `serve` reserves the protocol pipe
first and sends Python, native fd 1 and child-process diagnostics to stderr.
`describe` must remain usable without hardware or a licence, so defer hardware
access to the operations. `capture` must open the only device if needed.
Raise `DriverError(code, message, fatal=False)` for contract failures; unhandled
exceptions become `INTERNAL`. SDK-specific device state and capture timeouts
belong to the driver; host deadlines belong to the conformance runner/host.
EOF closes the driver; its `close` implementation must finish promptly.

Use `write_bundle` with aligned `uint16` depth and `scale_mm`, or `float32`
millimetres. Supply the actual identity, frame timestamp, pinhole intrinsics,
distortion and settings report. It returns the absolute `report.json` path;
the protocol result is `{"report": path}`. It checks inputs before creating
the output, writes the report last and removes partial output on failure.
`validate_bundle` returns copied, normalized metadata for v1 or v2 bundles.
For averaging use `reduce_depth_median` or `reduce_depth_median_float32` (both
use the lower median); missing float output is NaN. `align_depth_to_color`
uses pinhole reprojection with nearest-pixel rounding and a nearest-Z buffer;
`output_size` is `(width, height)` and translation is in millimetres.

`validate_settings` checks types, enums, ranges and steps; the driver applies
automatic/manual ordering and reports readbacks. `verify_licence` takes a
folder, exact product (`driver:<id>`), serial and a key-id mapping to raw
Ed25519 public bytes or public-key objects. `canonical_payload` supplies the
signing bytes. No private keys are part of this package.

From the repository root, without installing anything (PowerShell):

```powershell
$env:PYTHONPATH = (Resolve-Path driver_kit).Path
.venv\Scripts\python.exe -m rp_driver_kit.conformance driver_kit\tests\fake_driver\driver.json
.venv\Scripts\python.exe -m rp_driver_kit.conformance driver_kit\tests\fake_driver\driver.json --device
.venv\Scripts\python.exe -m unittest discover -s driver_kit\tests -t driver_kit -v
```

Replace the manifest with your own driver's manifest, or the interpreter with
the camera runtime's Python. Conformance defaults `{python}` to the running
interpreter unless the manifest specifies its own relative `runtime`.
With `--device`, it selects the first enumerated device and makes three
captures in a temporary folder. A driver requiring a licence must have its
licence folder supplied via `ROBOT_PLANNER_LICENCE_DIR`.

Under contract section 7, the runner reports `SKIP` for the out-of-range check
when the driver has no integer or number setting bounded by its schema or
device ranges. Under section 6, only licences whose product and serial both
match are candidates: no candidate gives `LICENCE_REQUIRED`; candidates that
all fail signature or expiry checks give `LICENCE_INVALID`; any valid matching file
suffices. Unparseable and unrelated files are ignored. The driver's
`licence_keys.json` maps each key id to base64 of the 32 raw Ed25519 public key
bytes, for example `{"rp-2026-1": "<base64 raw public key>"}`. Decode these values
to bytes before passing them to `verify_licence`.
