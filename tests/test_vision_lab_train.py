import json
from pathlib import Path
import struct
import subprocess
import uuid
import time
import unittest
import zlib

from vision_lab.train_obb import DatasetError, main, split_items, validate_dataset


ROOT = Path(__file__).resolve().parents[1]


def make_dataset(root, count=6):
    (root / 'images').mkdir()
    (root / 'labels').mkdir()
    items = []
    for index in range(count):
        # Standard-library PNG encoder keeps contract tests independent of Pillow.
        def chunk(kind, content):
            return struct.pack('!I', len(content)) + kind + content + struct.pack('!I', zlib.crc32(kind + content))
        pixels = b''.join(b'\0' + bytes(channel for x in range(64) for channel in
                           ((210, 90, 40) if 16 <= x < 48 and 20 <= y < 44 else (30, 30, 30)))
                          for y in range(64))
        png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('!2I5B', 64, 64, 8, 2, 0, 0, 0))
        (root / f'images/{index}.png').write_bytes(png + chunk(b'IDAT', zlib.compress(pixels)) + chunk(b'IEND', b''))
        (root / f'labels/{index}.txt').write_text('0 .25 .3125 .75 .3125 .75 .6875 .25 .6875\n')
        items.append(dict(image=f'images/{index}.png', label=f'labels/{index}.txt', split=None))
    data = dict(schema='AiVisionDataset.v1', classes=[dict(index=0, object_id='part', name='Part')],
                mount='eye_in_hand', items=items)
    (root / 'dataset.json').write_text(json.dumps(data))
    return data


class DatasetTests(unittest.TestCase):
    def setUp(self):
        (ROOT / 'tmp').mkdir(exist_ok=True)
        self.root = ROOT / 'tmp' / ('t038-' + uuid.uuid4().hex)
        self.root.mkdir()
        self.data = make_dataset(self.root)

    def test_valid_and_background(self):
        (self.root / 'labels/0.txt').write_text('')
        self.assertEqual(validate_dataset(self.root)['classes'], self.data['classes'])

    def test_invalid_labels(self):
        for label in ['0 0 0', 'x 0 0 0 0 0 0 0 0', '1 0 0 0 0 0 0 0 0',
                      '0 -1 0 0 0 0 0 0 0', '0 nan 0 0 0 0 0 0 0']:
            with self.subTest(label=label):
                (self.root / 'labels/0.txt').write_text(label)
                with self.assertRaises(DatasetError):
                    validate_dataset(self.root)

    def test_missing_file(self):
        (self.root / 'images/0.png').unlink()
        with self.assertRaises(DatasetError):
            validate_dataset(self.root)

    def test_fewer_than_two_labelled(self):
        for i in range(5):
            (self.root / f'labels/{i}.txt').write_text('')
        with self.assertRaises(DatasetError):
            validate_dataset(self.root)

    def test_split_preserves_explicit_and_is_reproducible(self):
        self.data['items'][0]['split'] = 'val'
        self.data['items'][1]['split'] = 'train'
        result = split_items(self.data['items'], .3, 42)
        self.assertEqual(result, split_items(self.data['items'], .3, 42))
        self.assertIn(self.data['items'][0], result['val'])
        self.assertIn(self.data['items'][1], result['train'])
        self.assertEqual(sum(map(len, result.values())), 6)

    def test_small_split_and_impossible_split(self):
        result = split_items(self.data['items'][:2], .01, 1)
        self.assertEqual([len(result[k]) for k in ('train', 'val')], [1, 1])
        with self.assertRaises(DatasetError):
            split_items([dict(i, split='train') for i in self.data['items']], .2, 0)

    def test_invalid_cli_records_failure(self):
        output = self.root / 'output'
        self.assertEqual(main(['--dataset', str(self.root / 'missing'), '--output', str(output)]), 2)
        self.assertEqual(json.loads((output / 'progress.json').read_text())['state'], 'failed')

    @unittest.skipUnless((ROOT / '.venv-yolo/Scripts/python.exe').exists(), 'Training environment absent')
    def test_smoke_training_and_onnx(self):
        output = self.root / 'output'
        command = [str(ROOT / '.venv-yolo/Scripts/python.exe'), str(ROOT / 'vision_lab/train_obb.py'),
                   '--dataset', str(self.root), '--output', str(output), '--epochs', '1', '--imgsz', '64']
        started = time.perf_counter()
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=240,
                                   encoding='utf-8', errors='replace')
        self.assertEqual(completed.returncode, 0, completed.stdout[-5000:] + completed.stderr[-5000:])
        self.assertEqual(json.loads((output / 'progress.json').read_text())['state'], 'done')
        result = json.loads((output / 'result.json').read_text())
        self.assertTrue(Path(result['onnx_path']).is_file())
        self.assertEqual(len(result['sha256']), 64)
        self.assertEqual(set(result['metrics']), {'precision', 'recall', 'mAP50', 'mAP50-95'})
        self.assertEqual(result['outputs'][0]['shape'][0], 1)
        print('SMOKE_RESULT ' + json.dumps(dict(elapsed=time.perf_counter()-started, **result)))
