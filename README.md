# Robot Planner

**Plan · Teach · Execute.** Picking, vision inspection and paths for existing industrial robots, with a 3D camera, YOLO26 AI detection and industrial-style vision tools.

Robot Planner is a Windows application that runs as a local HTTPS server with a browser interface. It sees the parts with a camera and drives the robot controller you already have over the network. The robot and the controller stay as they are.

![One pick-and-place cycle: capture, recognise, approach, pick, retreat, rotate, place, return home](docs/images/overview.png)

It has been proven on an **ESTUN ER7-910-MI** cell with an **Orbbec Gemini 335** RGB-D camera on the flange (eye-in-hand). Version 0.6.1 and later development.

## Why

A customer owns robots that run programs taught on the pendant. The parts do not always lie in the same place: they come at random, rotated, sometimes upside down, glossy or of different heights. Robot Planner finds a part, picks it and places it precisely onto a holder. No mechanical fixture is needed for each part type.

## Features

- **YOLO26 AI detection.** A YOLO26-OBB model returns the part's centre and rotation, which is the key to placing it in the right orientation. Box proposals come from the depth camera, and the operator only confirms them. Training runs on the cell PC; inference runs with ONNX Runtime on the CPU.
- **Classic depth method.** Each part is taught from camera samples, and its size is measured, not typed in. Each part chooses classic depth or AI vision.
- **Vision tools.** GPM and Blob locators with child tools: edge pair (size in mm), colour sorting, 1-D and 2-D barcodes, and an OK/NG verdict. The robot does not pick NG parts.
- **OPC UA for the PLC.** The built-in OPC UA server lets a PLC start a check by program number and read the result. It is free in the app.
- **Calibration and accuracy.** Hand-eye calibration uses a ChArUco board. Four ArUco markers on the plate correct every capture; a remembered correction also works without markers. Measured on the cell: 0.64 mm hand-eye error, 1.3 mm between the robot model and the controller over 213 poses.
- **Three kinds of tasks.**
  - Pick and place, with a production mode that waits for new parts.
  - Path, with point actions: switch an output, wait, or wait for an input.
  - Vision inspection.
- **Bin picking.** Parts are picked from a pile in a box with a vacuum cup. Seal points are found on a height map.
- **Line laser check.** Measures part height and offset against the suction cup, with a calibration wizard.
- **Camera drivers.** The camera runs in a separate process behind a documented contract (`docs/CAMERA_CONTRACT.md`). The core does not depend on any vendor SDK. Anyone can write a driver with the Apache-2.0 `driver_kit/`. The `file-replay` driver replays recorded captures without hardware.
- **AI assistant over MCP.** Codex or Claude Code connects with a personal token and proposes captures, recognition and runs. A person approves every motion in the app.
- **Digital twin.** A live 3D model is driven by the real axes. MuJoCo checks limits and collisions before a physical run.
- **Interface languages:** English, Slovak, German, Polish.

![Workstation page with the live robot model](docs/images/workstation.png)

![Path taught by clicking points on a capture](docs/images/path.png)

## Safety by design

Software can never bypass the robot's own safety.

- **The controller decides.** Interpolation, override and E-STOP stay on the robot side. The controller runs its own program and executes **named skills** with validated parameters. The PC never streams joint or Cartesian set points.
- **Safety area.** One X/Y/Z box is checked by the PC while planning and by the controller program before every move.
- **Gates before a run.** A physical run unlocks only after these are verified:
  - model and tool;
  - calibration and cell;
  - simulation and skills;
  - fresh controller state.
- **One operator and confirmation.**
  - Whoever changes or starts anything must take control first.
  - A summary is shown before each run, and the operator confirms it.
- **Unknown outcome.** After a lost connection the result is only read back. A motion is never repeated blindly.
- **Audit.** Every command, image, vision check, assistant proposal and result is logged with time and user, in SQLite on the local PC. There is no cloud.

Commissioning on a real cell is work for a qualified robot programmer, with the E-STOP at hand and reduced override.

## What is in this repository and what is not

This repository holds the complete application under the AGPL-3.0. Hardware-specific parts are sold separately with the hardware they belong to:

- **Robot model packages** (`.rpprobot`: URDF, meshes, limits, calibrated kinematics) and the **robot controller programs**. The repository includes the demo robot `synthetic-arm` for simulation.
- **Camera drivers** for specific cameras, for example Orbbec Gemini 335. A driver's licence is bound to the camera's serial number.

Without these parts the application still works fully in simulation, and Vision and AI vision work on images loaded from files.

## Repository layout

| Path | Content |
| --- | --- |
| `robot_planner/` | Server: core, API, robot link, camera client and driver host, vision, calibration, tasks, OPC UA, MCP |
| `frontend/` | React 19, MUI and three.js interface (Vite) |
| `estun_platform/` | Robot state, simulation and the Dora-based MoveAll demo |
| `vision_lab/` | YOLO26-OBB training tool |
| `driver_kit/` | Camera driver kit (Apache-2.0): protocol, capture bundle, depth helpers, conformance test |
| `drivers/file-replay/` | Camera driver that replays recorded captures (Apache-2.0) |
| `packaging/` | Windows installer build (private Python runtime, WinSW service, Inno Setup) |
| `tools/` | Local server runner, locale check, marker sheet, diagnostics |
| `tests/` | `unittest` suite |
| `docs/` | Camera contract, robot model package format, plate markers |

## Development

You need Windows, Python 3.11 or newer (3.14 is used), and Node.js 24 for the frontend.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

The camera, vision and AI workers run in a separate Python 3.12 environment (`requirements-camera-lock.txt`).

To build the frontend, run these from `frontend\`:

```powershell
node node_modules\typescript\bin\tsc -b
node node_modules\vite\bin\vite.js build
```

The server serves `frontend\dist`. `tools\run_local_server.ps1` runs the server from source in place of an installed service.

## Licence

Robot Planner is licensed under the **GNU Affero General Public License v3.0**; see [LICENSE](LICENSE). If you run a modified version for users over a network, you must offer them its source code.

`driver_kit/` and `drivers/file-replay/` are licensed under the Apache License 2.0 (see `driver_kit/LICENSE`), so camera drivers can be written under any licence. Third-party components are listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

Contributions are welcome. Larger contributions may be asked to sign a contributor licence agreement.

ESTUN, Orbbec, Intel RealSense, Ultralytics and YOLO are trademarks of their respective owners. This project is not affiliated with them.
