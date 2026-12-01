# Third-party components

Robot Planner uses the components below. They are installed from their package registries and are not copied into this repository. Exact versions are pinned in `requirements-*.txt` and `frontend/pnpm-lock.yaml`. Each component's own licence text ships with the installed package.

## Server (Python)

| Component | Licence |
| --- | --- |
| FastAPI, Pydantic | MIT |
| Starlette, Uvicorn, websockets | BSD-3-Clause |
| httpx | BSD-3-Clause |
| python-multipart | Apache-2.0 |
| Pillow | MIT-CMU |
| pystray | LGPL-3.0 |
| MuJoCo | Apache-2.0 |
| NumPy | BSD-3-Clause and others |
| dora-rs | MIT |
| Foxglove SDK, MCAP | MIT |
| cryptography | Apache-2.0 or BSD-3-Clause |

## Camera, vision and AI workers (Python)

| Component | Licence |
| --- | --- |
| OpenCV (opencv-python) | Apache-2.0; the bundled FFmpeg is LGPL-2.1 |
| ONNX Runtime | MIT |
| Ultralytics YOLO26 (training in `vision_lab/`, models) | AGPL-3.0 |
| zxing-cpp | Apache-2.0 |
| asyncua (OPC UA) | LGPL-3.0 |
| aiosqlite | MIT |
| PyAV | BSD-3-Clause |
| pygame, pynput (indirect dependencies) | LGPL |

## Interface (JavaScript)

| Component | Licence |
| --- | --- |
| React | MIT |
| MUI (Material UI) | MIT |
| three.js | MIT |
| Vite, TypeScript | MIT, Apache-2.0 |

## Camera vendor SDKs

Camera drivers for specific cameras are not part of this repository. The Orbbec SDK (`pyorbbecsdk`, Apache-2.0) is listed in `requirements-camera-lock.txt`. It is used only by the separately distributed Orbbec driver.
