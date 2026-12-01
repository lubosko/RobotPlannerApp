# AI vision training

`train_obb.py` trains a YOLO26-OBB model from an `AiVisionDataset.v1` collection. It does not change the existing recognition. It runs on its own on the CPU in `.venv-yolo` and installs nothing. Ultralytics is licensed under the AGPL-3.0.

Run it from the project root. The server uses the same arguments when it starts the process in the background:

```powershell
.venv-yolo\Scripts\python.exe vision_lab\train_obb.py --dataset tmp\ai-dataset --output tmp\ai-training-001 --model yolo26n-obb --epochs 100 --imgsz 640 --val-fraction 0.2 --seed 0 --workers 0
```

## How the server runs it

- **Paths:** the server uses absolute paths and a new output folder for every training.
- **Output streams:** the server may capture the process's standard output and errors into its own log.
- **The process prepares its environment itself:**
  - it sets `YOLO_CONFIG_DIR` to `vision_lab/runs/config`;
  - it turns off `sync` before importing Ultralytics;
  - it forbids automatic installation of dependencies.
- **Pretrained weights** are downloaded into the output on first use. If they exist in `tmp/yolo26n-obb.pt` (or the `s` variant), that local copy is used.

## Input data

The data contain `dataset.json`, PNG images in `images/` and text labels in `labels/`:
- **Labels:** each label line holds a class index and eight normalised corner coordinates. An empty file means background.
- **Requirements:**
  - at least two labelled images;
  - contiguous class indices from zero;
  - non-empty training and validation sets.
- **Split:** an explicit split is kept, and the seed splits the remaining images.
- **Images** are not cropped; the output gets copies of the image–label pairs.

## Training settings

- **Defaults:** 100 epochs, early stopping with a patience of 20 epochs, 640 pixels, batch 2, CPU, zero loader workers.
- **Augmentation:**
  - rotation ±180°;
  - horizontal and vertical flips with probability 0.5;
  - `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`, `mosaic=0`.
- **Other values** are the defaults of the installed Ultralytics version.

## Progress and exit codes

The server reads `progress.json`, which is replaced atomically. It holds the state, the completed epoch, the planned number of epochs, metrics, an error and the UTC time.

The states are `starting`, `training`, `exporting`, `done` and `failed`.

| Exit code | Meaning |
| --- | --- |
| 0 | Success |
| 1 | Any other error |
| 2 | Error in the input contract or training parameters; argparse also uses 2 for command-line parsing errors |

## Output

The output contains:
- `data.yaml` and `split.json`;
- data copies in `dataset/`;
- weights and training logs in `train/`;
- `model.onnx`;
- `result.json`.

`result.json` holds:
- the classes, the mount and the input size;
- precision, recall, mAP50 and mAP50-95 from a fresh validation of the best weights;
- training and export times;
- the SHA-256 of the ONNX file and the library versions;
- the names and actual shapes of the outputs.

**Notes on the result:**
- The training time excludes the weight download and the validation that follows.
- The export time includes a check inference with ONNX Runtime on a validation image.
- The export keeps the end-to-end head without NMS.
- A passing infrastructure test does not prove recognition accuracy for parts. That must be measured on real data.

## Verification

This check does not touch the robot:

```powershell
.venv\Scripts\python.exe -m unittest tests.test_vision_lab_train
```

The test creates synthetic rectangles in unique `tmp/t038-*` folders and leaves them for diagnosis. If `.venv-yolo` exists, it also runs one epoch at 64 pixels and checks the ONNX file; otherwise that test is skipped.
