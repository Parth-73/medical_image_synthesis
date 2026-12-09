"""Shared file handling for the starter exercises."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {'figshare': 'figshare_128', 'pathmnist': 'pathmnist_64'}


def checksum(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def load_data(name):
    folder = ROOT / 'data' / DATASETS[name]
    manifest_path = folder / 'manifest.json'
    if not manifest_path.exists():
        raise FileNotFoundError('Data are missing. Follow START_HERE.txt to prepare this dataset.')
    manifest = json.loads(manifest_path.read_text())
    image_path = folder / 'images.npy'
    images = np.load(image_path, mmap_mode='r')
    shape = (len(manifest['records']), manifest['resolution'], manifest['resolution'], manifest['channels'])
    if images.dtype != np.uint8 or images.shape != shape:
        raise ValueError(f'Expected uint8 images with shape {shape}; found {images.dtype} {images.shape}')
    return folder, manifest, images
