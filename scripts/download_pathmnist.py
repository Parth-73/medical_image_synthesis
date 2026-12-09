"""Download the official archive and recreate the supplied train/validation split."""
import argparse
import csv
import json
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from common import ROOT, checksum, save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, help='Use an already downloaded pathmnist_64.npz')
    a = p.parse_args()
    info = json.loads((ROOT/'metadata/pathmnist_source.json').read_text())
    folder = ROOT/'data/pathmnist_64'
    if folder.exists(): raise FileExistsError(f'{folder} already exists. Run check_data.py instead.')
    archive = a.archive or ROOT/'downloads/pathmnist_64.npz'
    if not archive.exists():
        if a.archive: raise FileNotFoundError(archive)
        archive.parent.mkdir(parents=True,exist_ok=True)
        temporary = archive.with_suffix('.download')
        print('Downloading about 1 GB. Keep this terminal open.', flush=True)
        with urlopen(info['url'],timeout=120) as response, temporary.open('wb') as f:
            count = 0
            while block := response.read(1024*1024):
                f.write(block);count += len(block)
                if count % (50*1024*1024) == 0: print(f'{count//(1024*1024)} MiB downloaded',flush=True)
        temporary.replace(archive)
    if checksum(archive,'md5') != info['archive_md5']:
        raise ValueError('Archive checksum failed. Download the official archive again.')
    with (ROOT/'metadata/pathmnist_split_map.csv').open(newline='') as f:
        mapping = list(csv.DictReader(f))
    folder.mkdir(parents=True)
    temporary = folder/'images.tmp.npy'
    images = np.lib.format.open_memmap(temporary,mode='w+',dtype=np.uint8,shape=(len(mapping),64,64,3))
    records = []
    with np.load(archive) as source:
        # The official download also contains test images. They are never read or exported here.
        arrays = {s: source[f'{s}_images'] for s in ['train','val']}
        labels = {s: source[f'{s}_labels'].ravel() for s in ['train','val']}
        for i, row in enumerate(mapping):
            s, j, c = row['source_split'], int(row['source_index']), int(row['class_id'])
            if row['split'] not in ['train','val'] or s not in arrays:
                raise ValueError('Unexpected split in the supplied mapping')
            if int(labels[s][j]) != c: raise ValueError('Source labels differ from the shared mapping')
            images[i] = arrays[s][j]
            records.append(dict(index=i,split=row['split'],class_id=c,group_id=c,
                source_split=s,source_index=j,source_project_index=int(row['source_project_index'])))
    images.flush();del images;temporary.replace(folder/'images.npy')
    manifest = dict(info['manifest_template'], records=records, cache_sha256=checksum(folder/'images.npy'))
    save_json(folder/'manifest.json',manifest)
    print('Prepared 89,996 training and 10,004 validation images. Run check_data.py next.')


if __name__ == '__main__': main()
