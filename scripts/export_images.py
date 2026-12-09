"""Export labelled PNG folders for connecting an external GAN implementation."""
import argparse
from collections import Counter
from pathlib import Path
from PIL import Image
from common import ROOT, load_data, checksum, save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['figshare','pathmnist'], default='figshare')
    p.add_argument('--split', choices=['train','val'], default='train')
    p.add_argument('--limit-per-class', type=int, default=32, help='0 exports every image in this split')
    p.add_argument('--rgb', action='store_true', help='Repeat grayscale into three identical channels')
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    if a.limit_per_class < 0: raise ValueError('The image limit cannot be negative')
    if a.output.exists(): raise FileExistsError('Use a new output directory to avoid mixing exports')
    folder, manifest, images = load_data(a.dataset)
    counts = Counter(); names = manifest['class_names'];a.output.mkdir(parents=True)
    for row in manifest['records']:
        c = row['class_id']
        if row['split'] != a.split: continue
        if a.limit_per_class and counts[c] >= a.limit_per_class: continue
        target = a.output/f'{c:02d}_{names[c]}';target.mkdir(exist_ok=True)
        image = images[row['index']]
        if image.shape[-1] == 1: image = image[...,0]
        im = Image.fromarray(image)
        if a.rgb: im = im.convert('RGB')
        im.save(target/f'{row["index"]:06d}.png');counts[c] += 1
    save_json(a.output/'export_info.json',dict(dataset=a.dataset,split=a.split,counts=dict(counts),
        class_names=names,rgb=a.rgb,manifest_sha256=checksum(folder/'manifest.json')))
    print('Exported:', dict(counts), 'to', a.output)


if __name__ == '__main__': main()
