"""CPU training and verified end-to-end ONNX export for AiVisionDataset.v1."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time


class DatasetError(ValueError):
    """Invalid dataset contract or split."""


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temporary, path)


def validate_dataset(root):
    root = Path(root).resolve()
    try:
        data = json.loads((root / 'dataset.json').read_text(encoding='utf-8'))
        if not isinstance(data, dict) or data.get('schema') != 'AiVisionDataset.v1':
            raise DatasetError('Expected schema AiVisionDataset.v1')
        classes = data.get('classes')
        if not isinstance(classes, list) or not classes:
            raise DatasetError('classes must be a nonempty list')
        for index, entry in enumerate(classes):
            if (not isinstance(entry, dict) or type(entry.get('index')) is not int
                    or entry['index'] != index or not all(isinstance(entry.get(k), str)
                    and entry[k].strip() for k in ('object_id', 'name'))):
                raise DatasetError('Classes need contiguous indices, object_id and name')
        if data.get('mount') not in ('eye_in_hand', 'eye_to_hand'):
            raise DatasetError('Invalid camera mount')
        if not isinstance(data.get('items'), list):
            raise DatasetError('items must be a list')
        labelled = 0
        seen = set()
        for item in data['items']:
            if not isinstance(item, dict) or item.get('split') not in (None, 'train', 'val'):
                raise DatasetError('Invalid item or split')
            for key, directory, suffix in [('image', 'images', '.png'), ('label', 'labels', '.txt')]:
                relative = Path(item.get(key, ''))
                path = (root / relative).resolve()
                if (relative.is_absolute() or not path.is_relative_to(root / directory)
                        or path.suffix.lower() != suffix or not path.is_file()):
                    raise DatasetError(f'Invalid or missing {key}: {relative}')
            if item['image'] in seen:
                raise DatasetError('Duplicate image item')
            seen.add(item['image'])
            lines = (root / item['label']).read_text(encoding='utf-8').splitlines()
            nonempty = [line for line in lines if line.strip()]
            labelled += bool(nonempty)
            for line in nonempty:
                try:
                    values = [float(token) for token in line.split()]
                except ValueError as exc:
                    raise DatasetError(f'Non-numeric label: {item["label"]}') from exc
                if (len(values) != 9 or not all(math.isfinite(v) for v in values)
                        or not values[0].is_integer() or not 0 <= values[0] < len(classes)
                        or not all(0 <= v <= 1 for v in values[1:])):
                    raise DatasetError(f'Invalid OBB label: {item["label"]}: {line}')
        if labelled < 2:
            raise DatasetError('At least 2 labelled images are required')
        return data
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise DatasetError(str(exc)) from exc


def split_items(items, fraction, seed):
    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise DatasetError('val-fraction must be between 0 and 1')
    result = {name: [dict(i) for i in items if i.get('split') == name]
              for name in ('train', 'val')}
    pending = [dict(i) for i in items if i.get('split') is None]
    random.Random(seed).shuffle(pending)
    needed = max(0, max(1, round(len(items) * fraction)) - len(result['val']))
    needed = min(needed, max(0, len(pending) - (not result['train'])))
    result['val'].extend(pending[:needed])
    result['train'].extend(pending[needed:])
    if not result['train'] or not result['val']:
        raise DatasetError('Split requires at least one training and one validation image')
    return result


def prepare_data(root, output, data, split):
    # Stage pairs so arbitrary contract label names work with YOLO's sibling lookup.
    for name, items in split.items():
        for directory in ('images', 'labels'):
            (output / 'dataset' / directory / name).mkdir(parents=True, exist_ok=True)
        for index, item in enumerate(items):
            for key, directory, extension in [('image', 'images', 'png'), ('label', 'labels', 'txt')]:
                shutil.copyfile(root / item[key], output / 'dataset' / directory / name / f'{index}.{extension}')
    config = {'path': (output / 'dataset').as_posix(), 'train': 'images/train',
              'val': 'images/val', 'names': [c['name'] for c in data['classes']]}
    # JSON is a YAML subset, avoiding a dependency in contract-only tests.
    atomic_json(output / 'data.yaml', config)
    atomic_json(output / 'split.json', split)
    return output / 'data.yaml'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--model', choices=['yolo26n-obb', 'yolo26s-obb'], default='yolo26n-obb')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--val-fraction', type=float, default=.2)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=0)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    progress = dict(state='starting', epoch=0, epochs=args.epochs, metrics={}, error=None)

    def update(state, **kwargs):
        progress.update(state=state, updated=datetime.now(timezone.utc).isoformat(), **kwargs)
        atomic_json(output / 'progress.json', progress)

    try:
        output.mkdir(parents=True, exist_ok=True)
        if (output / 'result.json').exists() or (output / 'dataset').exists():
            raise DatasetError('Output must be a fresh run directory')
        update('starting')
        if args.epochs < 1 or args.imgsz < 32 or args.imgsz % 32 or args.workers < 0:
            raise DatasetError('epochs >= 1, imgsz a multiple of 32 >= 32, workers >= 0 required')
        root = args.dataset.resolve()
        data = validate_dataset(root)
        split = split_items(data['items'], args.val_fraction, args.seed)
        config = prepare_data(root, output, data, split)
        os.environ['YOLO_CONFIG_DIR'] = str(Path(__file__).resolve().parent / 'runs' / 'config')
        os.environ['YOLO_AUTOINSTALL'] = 'false'
        # Matplotlib (imported by ultralytics) needs a writable cache folder.
        os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / 'runs' / 'config' / 'matplotlib'))
        # Disable reporting on disk before importing any Ultralytics module.
        settings_path = Path(os.environ['YOLO_CONFIG_DIR']) / 'settings.json'
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
        settings['sync'] = False
        atomic_json(settings_path, settings)
        import torch
        import ultralytics
        from ultralytics import YOLO, settings
        settings.update({'sync': False})
        import numpy as np
        import onnxruntime as ort
        from PIL import Image
        # Half the logical processors: the server and the camera keep running.
        torch.set_num_threads(max(4, (os.cpu_count() or 8) // 2))
        weights = output / (args.model + '.pt')
        cached = Path(__file__).resolve().parents[1] / 'tmp' / weights.name
        if cached.is_file():
            shutil.copyfile(cached, weights)
        model = YOLO(str(weights))

        def epoch_end(trainer):
            metrics = {k: float(v) for k, v in trainer.metrics.items() if math.isfinite(float(v))}
            update('training', epoch=trainer.epoch + 1, metrics=metrics)

        model.add_callback('on_fit_epoch_end', epoch_end)
        update('training')
        started = time.perf_counter()
        model.train(data=str(config), device='cpu', epochs=args.epochs, imgsz=args.imgsz,
                    workers=args.workers, seed=args.seed, project=str(output), name='train',
                    exist_ok=False, batch=2, patience=20, degrees=180, flipud=.5, fliplr=.5,
                    hsv_h=.015, hsv_s=.7, hsv_v=.4, mosaic=0, plots=False)
        training_seconds = time.perf_counter() - started
        best = YOLO(str(model.trainer.best))
        validation = best.val(data=str(config), device='cpu', imgsz=args.imgsz,
                              workers=args.workers, plots=False, project=str(output), name='validation')
        metrics = dict(precision=float(validation.box.mp), recall=float(validation.box.mr),
                       mAP50=float(validation.box.map50), **{'mAP50-95': float(validation.box.map)})
        update('exporting', metrics=metrics)
        started = time.perf_counter()
        # nms=False is what selects the NMS-free end-to-end head; the exporter
        # sets it on the model, so the trained weights need not carry it.
        exported = Path(best.export(format='onnx', imgsz=args.imgsz, device='cpu',
                                    nms=False, dynamic=False, simplify=True,
                                    max_det=min(300, 21 * (args.imgsz // 32) ** 2)))
        onnx_path = output / 'model.onnx'
        shutil.copyfile(exported, onnx_path)
        session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
        image = Image.open(root / split['val'][0]['image']).convert('RGB')
        image.thumbnail((args.imgsz, args.imgsz))
        canvas = Image.new('RGB', (args.imgsz, args.imgsz), (114, 114, 114))
        canvas.paste(image, ((args.imgsz-image.width)//2, (args.imgsz-image.height)//2))
        tensor = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255
        values = session.run(None, {session.get_inputs()[0].name: tensor})
        if not values or any(v.size == 0 or not np.isfinite(v).all() for v in values):
            raise RuntimeError('ONNX inference produced empty or nonfinite output')
        # The worker reads only the end-to-end layout: (1, detections, 7).
        if len(values) != 1 or values[0].ndim != 3 or values[0].shape[0] != 1 or values[0].shape[2] != 7:
            raise RuntimeError(f'ONNX output is not the end-to-end OBB layout: {[list(v.shape) for v in values]}')
        result = dict(classes=data['classes'], mount=data['mount'], image_size=args.imgsz,
                      metrics=metrics, training_seconds=training_seconds,
                      export_seconds=time.perf_counter()-started, onnx_path=str(onnx_path),
                      sha256=hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
                      ultralytics_version=ultralytics.__version__, torch_version=torch.__version__,
                      outputs=[dict(name=o.name, shape=list(v.shape)) for o, v in zip(session.get_outputs(), values)])
        atomic_json(output / 'result.json', result)
        update('done')
        return 0
    except Exception as exc:
        try:
            update('failed', error=str(exc))
        except OSError:
            pass
        print(str(exc), file=sys.stderr)
        return 2 if isinstance(exc, DatasetError) else 1


if __name__ == '__main__':
    sys.exit(main())
