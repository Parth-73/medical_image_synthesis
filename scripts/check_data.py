"""Check prepared data and save eight real training images for each class."""
import argparse
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw
from common import ROOT, checksum, load_data, save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['figshare', 'pathmnist'], default='figshare')
    a = p.parse_args()
    folder, manifest, images = load_data(a.dataset)
    if checksum(folder / 'images.npy') != manifest['cache_sha256']:
        raise ValueError('Image checksum differs. Do not train; ask for a fresh data copy.')
    counts = Counter(r['split'] for r in manifest['records'])
    if set(counts) != {'train', 'val'}:
        raise ValueError('This handover must contain training and validation records only')
    if [r['index'] for r in manifest['records']] != list(range(len(images))):
        raise ValueError('Image indices are inconsistent')
    patient_counts = {}
    if a.dataset == 'figshare':
        patients = {s: {r['patient_id'] for r in manifest['records'] if r['split'] == s} for s in counts}
        if patients['train'] & patients['val']:
            raise ValueError('Training and validation contain the same patient')
        patient_counts = {s: len(v) for s, v in patients.items()}
    size = manifest['resolution']; classes = manifest['class_names']
    grid = Image.new('RGB', (8*size, len(classes)*(size+25)), 'white')
    draw = ImageDraw.Draw(grid)
    for c, name in enumerate(classes):
        ids = [r['index'] for r in manifest['records'] if r['split'] == 'train' and r['class_id'] == c][:8]
        if len(ids) != 8: raise ValueError(f'Too few training examples for class {c}')
        y = c*(size+25); draw.text((3,y+3), f'{c}: {name}', fill='black')
        for column, index in enumerate(ids):
            array = images[index]
            if array.shape[-1] == 1: array = array[...,0]
            grid.paste(Image.fromarray(array).convert('RGB'), (column*size,y+25))
    output = ROOT/'results'/'data_checks'; output.mkdir(parents=True,exist_ok=True)
    grid.save(output/f'{a.dataset}_real_images.png')
    summary = dict(dataset=a.dataset, shape=list(images.shape), split_counts=dict(counts),
        patient_counts=patient_counts, class_names=classes, manifest_sha256=checksum(folder/'manifest.json'),
        source_project_manifest_sha256=manifest['source_project_manifest_sha256'])
    save_json(output/f'{a.dataset}_summary.json', summary)
    print(summary)
    print('Open:', output/f'{a.dataset}_real_images.png')


if __name__ == '__main__': main()
