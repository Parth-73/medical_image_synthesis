"""Train the shared small classifier and evaluate on real validation images."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix
from common import ROOT, load_data, checksum, save_json


class TinyClassifier(nn.Module):
    def __init__(self, classes, channels):
        super().__init__()
        layers = []
        for output_channels in [32,64,128,128]:
            layers.extend([nn.Conv2d(channels,output_channels,3,padding=1),nn.GroupNorm(8,output_channels),
                nn.ReLU(),nn.AvgPool2d(2)])
            channels = output_channels
        self.layers = nn.Sequential(*layers,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(channels,classes))

    def forward(self,x): return self.layers(x)


def tensor_image(array):
    return torch.from_numpy(np.array(array,copy=True)).permute(2,0,1).float()/127.5-1


def prepare_synthetic(folder, manifest, manifest_sha):
    meta = json.loads((folder/'metadata.json').read_text())
    for key in ['method','method_commit','generation_seed','source_manifest_sha256']:
        if key not in meta: raise ValueError(f'Synthetic metadata is missing {key}')
    if meta['source_manifest_sha256'] != manifest_sha:
        raise ValueError('Synthetic images were declared to use a different training manifest')
    images = np.load(folder/'images.npy',mmap_mode='r')
    labels = np.load(folder/'labels.npy',allow_pickle=False)
    expected = (manifest['resolution'],manifest['resolution'],manifest['channels'])
    if images.dtype != np.uint8 or images.shape[1:] != expected:
        raise ValueError(f'Generated images must be uint8 with shape N,{expected}')
    if labels.shape != (len(images),) or labels.dtype.kind not in 'iu':
        raise ValueError('Generated labels must be a one-dimensional integer array')
    if set(labels.tolist()) != set(range(manifest['num_classes'])):
        raise ValueError('Generated labels must contain every expected class and no other class')
    return images,labels,meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['figshare','pathmnist'],default='figshare')
    p.add_argument('--mode',choices=['real','synthetic','mixed'],default='real')
    p.add_argument('--synthetic-dir',type=Path)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--seed',type=int,default=717)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if a.steps <= 0: raise ValueError('Steps must be positive')
    if a.output.exists(): raise FileExistsError('Use a new output directory for every run')
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('PyTorch cannot use the GPU. Run check_environment.py and check the installation.')
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.set_num_threads(4)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    folder,manifest,images=load_data(a.dataset)
    manifest_sha=checksum(folder/'manifest.json')
    if checksum(folder/'images.npy') != manifest['cache_sha256']:raise ValueError('Real data checksum differs')
    classes=manifest['num_classes']; records=manifest['records']
    train=[r for r in records if r['split']=='train'];val=[r for r in records if r['split']=='val']
    # Match the project's 10,000-image cap: 1,111 examples per PathMNIST class = 9,999.
    if len(train)>10000:
        rng=np.random.default_rng(a.seed);selected=[]
        for c in range(classes):
            available=np.array([i for i,r in enumerate(train) if r['class_id']==c])
            selected.extend(rng.choice(available,min(len(available),10000//classes),replace=False).tolist())
        train=[train[i] for i in sorted(selected)]
    real_labels=np.array([r['class_id'] for r in train])
    fake_images=fake_labels=fake_meta=None
    if a.mode!='real':
        if a.synthetic_dir is None:raise ValueError('--synthetic-dir is required for synthetic or mixed training')
        fake_images,fake_labels,fake_meta=prepare_synthetic(a.synthetic_dir,manifest,manifest_sha)
        if a.mode=='mixed' and len(fake_images)!=len(train):
            raise ValueError(f'The 1:1 mixture requires {len(train)} generated images')
    if a.mode=='real': labels=real_labels
    elif a.mode=='synthetic': labels=fake_labels
    else: labels=np.concatenate([real_labels,fake_labels])
    by_class=[torch.tensor(np.where(labels==c)[0]) for c in range(classes)]
    if any(len(ids)==0 for ids in by_class):raise ValueError('A training class is empty')
    def get_training_image(index):
        if a.mode=='synthetic': return tensor_image(fake_images[index])
        if index<len(train): return tensor_image(images[train[index]['index']])
        return tensor_image(fake_images[index-len(train)])
    device=torch.device(a.device);batch_size=24 if a.dataset=='figshare' else 36
    model=TinyClassifier(classes,manifest['channels']).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps)
    a.output.mkdir(parents=True)
    with (a.output/'loss.csv').open('w') as log:
        log.write('step,loss\n')
        for step in range(a.steps):
            indices=torch.cat([ids[torch.randint(len(ids),(batch_size//classes,))] for ids in by_class]).tolist()
            x=torch.stack([get_training_image(i) for i in indices]).to(device)
            y=torch.tensor(labels[indices],dtype=torch.long,device=device)
            if a.dataset=='pathmnist':
                horizontal=torch.rand(len(x),device=device)<.5
                x=torch.where(horizontal[:,None,None,None],x.flip(3),x)
                vertical=torch.rand(len(x),device=device)<.5
                x=torch.where(vertical[:,None,None,None],x.flip(2),x)
                x=torch.rot90(x,int(torch.randint(4,()).item()),(2,3))
            model.train();loss=F.cross_entropy(model(x),y)
            if not torch.isfinite(loss):raise FloatingPointError('The loss became nonfinite')
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();scheduler.step()
            log.write(f'{step+1},{float(loss.detach()):.7f}\n')
            if step==0 or (step+1)%250==0 or step+1==a.steps:
                print(f'Update {step+1}/{a.steps}; loss {float(loss.detach()):.4f}',flush=True)
    model.eval();probabilities=[]
    with torch.no_grad():
        for start in range(0,len(val),64):
            x=torch.stack([tensor_image(images[r['index']]) for r in val[start:start+64]]).to(device)
            probabilities.extend(model(x).softmax(1).cpu().tolist())
    probabilities=np.array(probabilities);truth=np.array([r['class_id'] for r in val]);prediction=probabilities.argmax(1)
    cm=confusion_matrix(truth,prediction,labels=np.arange(classes))
    scores=dict(balanced_accuracy=float(balanced_accuracy_score(truth,prediction)),
        macro_f1=float(f1_score(truth,prediction,labels=np.arange(classes),average='macro',zero_division=0)),
        accuracy=float((truth==prediction).mean()),
        auroc=float(roc_auc_score(truth,probabilities,multi_class='ovr',average='macro')),
        per_class_recall=(cm.diagonal()/cm.sum(1).clip(min=1)).tolist(),confusion_matrix=cm.tolist())
    record=dict(dataset=a.dataset,mode=a.mode,steps=a.steps,seed=a.seed,device=a.device,split='val',
        class_names=manifest['class_names'],real_training_count=len(train),validation_count=len(val),
        synthetic_count=0 if fake_images is None else len(fake_images),manifest_sha256=manifest_sha,
        synthetic_metadata=fake_meta,metrics=scores,versions=dict(torch=torch.__version__,numpy=np.__version__),
        command=__import__('sys').argv,note='Short checks are for debugging. Final test data were not used. Mixed training matches updates, not real-image exposure.')
    save_json(a.output/'result.json',record)
    np.savez_compressed(a.output/'validation_predictions.npz',labels=truth,probabilities=probabilities)
    torch.save(dict(model=model.state_dict(),classes=classes,channels=manifest['channels'],record=record),a.output/'classifier.pt')
    print(json.dumps(scores,indent=2));print('Saved results to',a.output)


if __name__=='__main__':main()
