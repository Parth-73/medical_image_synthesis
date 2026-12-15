"""Memory-limited medical LGM adaptation (NeurIPS 2025).
Direct pixel variant, stochastic balanced minibatches, frozen DINOv2 ViT-S.
Not a verbatim reproduction of upstream pyramid/augmentation protocol.
Never reads test records for training or evaluation.
"""
import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image

import common
from run_classifier import prepare_synthetic

UPSTREAM = "https://github.com/GeorgeCazenavette/linear-gradient-matching"
MODEL = "vit_small_patch14_dinov2.lvd142m"
DATASETS = {"figshare": (128, 1, 3, 2160, 408, "adcgan_figshare_seed17"),
            "pathmnist": (64, 3, 9, 89996, 10004, "adcgan_pathmnist_seed17")}

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def linear_gradient(z, y, weight, bias):
    """Exact gradient of mean CE wrt the fresh head; differentiable in z."""
    residual = (z @ weight.T + bias).softmax(dim=1) - F.one_hot(y, weight.shape[0]).to(z)
    return torch.cat(((residual.T @ z / len(z)).flatten(), residual.mean(0)))

def self_test():
    torch.manual_seed(1)
    z = torch.randn(6, 4, dtype=torch.float64, requires_grad=True)
    y = torch.tensor([0, 1, 2, 0, 1, 2])
    w = torch.randn(3, 4, dtype=z.dtype, requires_grad=True)
    b = torch.randn(3, dtype=z.dtype, requires_grad=True)
    g = torch.autograd.grad(F.cross_entropy(F.linear(z, w, b), y), (w,b), create_graph=True)
    expected = torch.cat([t.flatten() for t in g])
    actual = linear_gradient(z, y, w, b)
    torch.testing.assert_close(actual, expected)
    v = torch.randn_like(actual)
    torch.testing.assert_close(torch.autograd.grad((actual*v).sum(), z, retain_graph=True)[0],
                               torch.autograd.grad((expected*v).sum(), z)[0])
    print("Analytic gradient and gradient-through-gradient checks passed.")

def head(dim, classes, device):
    w = torch.randn(classes, dim, device=device) * .01
    b = torch.zeros(classes, device=device)
    return w, b

def metric_dict(y, p, classes):
    from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix
    pred = p.argmax(1)
    cm = confusion_matrix(y, pred, labels=np.arange(classes))
    return dict(balanced_accuracy=float(balanced_accuracy_score(y,pred)),
                accuracy=float((y==pred).mean()),
                macro_f1=float(f1_score(y,pred,labels=np.arange(classes),average="macro",zero_division=0)),
                auroc=float(roc_auc_score(y,p,multi_class="ovr",average="macro",labels=np.arange(classes))),
                per_class_recall=(cm.diagonal()/cm.sum(1).clip(min=1)).tolist(),
                confusion_matrix=cm.tolist())

def rgb_input(x, size):
    if x.shape[1] == 1:
        x = x.repeat(1,3,1,1)
    x = F.interpolate(x, (size,size), mode="bilinear", align_corners=False, antialias=True)
    mean = x.new_tensor([.485,.456,.406])[None,:,None,None]
    std = x.new_tensor([.229,.224,.225])[None,:,None,None]
    return (x-mean)/std

def to_tensor(x, device):
    return torch.from_numpy(np.array(x,copy=True)).permute(0,3,1,2).to(device=device,dtype=torch.float32)/255.

def weight_hash(model):
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def sample_ids(rng, groups, ipc):
    return np.concatenate([rng.choice(g,ipc,replace=False) for g in groups])

def save_pool(folder, pixels, labels, metadata, class_names):
    folder.mkdir(parents=True,exist_ok=False)
    assert pixels.dtype == np.uint8 and labels.ndim == 1
    np.save(folder/"images.npy",pixels)
    np.save(folder/"labels.npy",labels.astype(np.int64))
    common.save_json(folder/"metadata.json",metadata)
    h,w,ch = pixels.shape[1:]
    n = min(10,int(np.bincount(labels).min()))
    canvas = np.zeros((len(class_names)*h,n*w,3),dtype=np.uint8)
    for c in range(len(class_names)):
        for j,img in enumerate(pixels[labels==c][:n]):
            canvas[c*h:(c+1)*h,j*w:(j+1)*w] = np.repeat(img,3,axis=2) if ch==1 else img
    Image.fromarray(canvas).save(folder/"grid.png")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path)
    p.add_argument("--dataset",choices=DATASETS,default="figshare")
    p.add_argument("--ipc",type=int,choices=[10,50],default=10)
    p.add_argument("--stage",choices=["smoke","full"],default="smoke")
    p.add_argument("--output",type=Path)
    p.add_argument("--seed",type=int,default=17)
    p.add_argument("--eval-seed",type=int,default=717)
    p.add_argument("--feature-size",type=int,default=112,choices=[112,224])
    p.add_argument("--per-class-batch",type=int,default=1,choices=[1,2])
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    self_test()
    if a.self_test: return
    if a.root is None or a.output is None: p.error("--root and --output required")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required")
    import timm
    from sklearn import __version__ as sklearn_version
    root=a.root.resolve(); out=a.output.resolve()
    common.ROOT=root
    device=torch.device("cuda")
    seed_all(a.seed)
    rng=np.random.default_rng(a.seed)
    subset_rng=np.random.default_rng(a.eval_seed)
    size,ch,classes,expected_train,expected_val,gan_name=DATASETS[a.dataset]
    folder,manifest,images=common.load_data(a.dataset)
    manifest_sha=common.checksum(folder/"manifest.json")
    if common.checksum(folder/"images.npy")!=manifest["cache_sha256"]:
        raise ValueError("Real cache checksum mismatch")
    if (manifest["resolution"],manifest["channels"],manifest["num_classes"])!=(size,ch,classes):
        raise ValueError("Unexpected dataset shape or class count")
    train=[r for r in manifest["records"] if r["split"]=="train"]
    val=[r for r in manifest["records"] if r["split"]=="val"]
    if len(train)!=expected_train or len(val)!=expected_val:
        raise ValueError("Unexpected official train/val counts")
    train_idx=np.array([r["index"] for r in train],dtype=np.int64)
    train_y=np.array([r["class_id"] for r in train],dtype=np.int64)
    val_idx=np.array([r["index"] for r in val],dtype=np.int64)
    val_y=np.array([r["class_id"] for r in val],dtype=np.int64)
    if np.intersect1d(train_idx,val_idx).size: raise ValueError("Overlapping splits")
    real_groups=[np.flatnonzero(train_y==c) for c in range(classes)]
    fake,fake_y,fake_meta=prepare_synthetic(root/"generated"/gan_name,manifest,manifest_sha)
    fake_groups=[np.flatnonzero(fake_y==c) for c in range(classes)]
    # Same fixed 9,999 real subset as the starter classifier for random-real
    # controls; LGM itself uses all official training records, like ADC-GAN.
    control_rng=np.random.default_rng(a.eval_seed)
    control_groups=real_groups
    if len(train)>10000:
        control_groups=[control_rng.choice(g,10000//classes,replace=False) for g in real_groups]
    real_sel=sample_ids(subset_rng,control_groups,a.ipc)
    fake_sel=sample_ids(subset_rng,fake_groups,a.ipc)
    labels=np.repeat(np.arange(classes,dtype=np.int64),a.ipc)
    assert np.array_equal(train_y[real_sel],labels) and np.array_equal(fake_y[fake_sel],labels)
    out.mkdir(parents=True,exist_ok=False)
    commit=subprocess.check_output(["git","-C",str(Path(__file__).resolve().parents[1]),"rev-parse","HEAD"],text=True).strip()
    steps=2 if a.stage=="smoke" else 5000
    eval_steps=5 if a.stage=="smoke" else 3000
    print("Loading pretrained DINOv2:",MODEL,flush=True)
    model=timm.create_model(MODEL,pretrained=True,num_classes=0,img_size=a.feature_size)
    model.eval().requires_grad_(False)
    weights_sha=weight_hash(model)
    model=model.to(device)
    dim=model.num_features
    settings=dict(dataset=a.dataset,stage=a.stage,ipc=a.ipc,classes=classes,
                  class_names=manifest["class_names"],distill_steps=steps,eval_steps=eval_steps,
                  seed=a.seed,eval_seed=a.eval_seed,distill_lr=.002,per_class_batch=a.per_class_batch,
                  backbone=MODEL,backbone_state_sha256=weights_sha,feature_size=a.feature_size,
                  representation="direct pixel logits, sigmoid(2*x), native channels",
                  objective="cosine distance between CE weight and bias gradients",
                  augmentation="none",sampling="balanced stochastic minibatches",
                  train_count=len(train),validation_count=len(val),source_manifest_sha256=manifest_sha,
                  upstream=UPSTREAM,implementation_commit=commit,precision="float32",
                  versions=dict(torch=torch.__version__,timm=timm.__version__,numpy=np.__version__,sklearn=sklearn_version),
                  device=torch.cuda.get_device_name(0),command=sys.argv)
    common.save_json(out/"settings.json",settings)
    (out/"packages.txt").write_text(subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True))
    meta=dict(method="LGM medical pixel adaptation",method_commit=commit,generation_seed=a.seed,
              source_manifest_sha256=manifest_sha,settings=settings)
    syn_y=torch.from_numpy(labels).to(device)
    syn_groups=[np.flatnonzero(labels==c) for c in range(classes)]
    bank=nn.Parameter(torch.randn(len(labels),ch,size,size,device=device))
    opt=torch.optim.Adam([bank],lr=.002)
    def features(x):
        return model(rgb_input(x,a.feature_size)).float()
    with (out/"distillation_loss.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["step","cosine_distance"])
        for step in range(1,steps+1):
            r=sample_ids(rng,real_groups,a.per_class_batch)
            s=sample_ids(rng,syn_groups,a.per_class_batch)
            y_real=torch.from_numpy(train_y[r]).to(device)
            y_syn=syn_y[s]
            w,b=head(dim,classes,device)
            with torch.no_grad():
                z_real=features(to_tensor(images[train_idx[r]],device))
                g_real=linear_gradient(z_real,y_real,w,b)
            opt.zero_grad(set_to_none=True)
            z_syn=features(torch.sigmoid(2*bank[s]))
            g_syn=linear_gradient(z_syn,y_syn,w,b)
            loss=1-F.cosine_similarity(g_real,g_syn,dim=0,eps=1e-8)
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite matching loss")
            loss.backward()
            if bank.grad is None or not torch.isfinite(bank.grad).all():
                raise FloatingPointError("Invalid synthetic pixel gradients")
            opt.step()
            writer.writerow([step,float(loss.detach())])
            if step==1 or step%50==0 or step==steps:
                f.flush();print(f"LGM update {step}/{steps}: {loss.item():.6f}",flush=True)
            if step%250==0 or step==steps:
                temp=out/"distill_checkpoint.tmp"
                torch.save(dict(step=step,bank=bank.detach().cpu(),optimizer=opt.state_dict(),
                                settings=settings,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state_all()),temp)
                temp.replace(out/"distill_checkpoint.pt")
    with torch.no_grad():
        distilled=(torch.sigmoid(2*bank)*255).round().to(torch.uint8).permute(0,2,3,1).cpu().numpy()
    del bank,opt,z_syn,g_syn,loss
    torch.cuda.empty_cache()
    pools={"lgm":distilled,"random_real":np.array(images[train_idx[real_sel]],copy=True),
           "adcgan_subset":np.array(fake[fake_sel],copy=True)}
    for name,pixels in pools.items():
        pool_meta=dict(meta,method={"lgm":meta["method"],"random_real":"Random real subset control",
                                    "adcgan_subset":"ADC-GAN subset control"}[name])
        if name=="random_real":
            pool_meta.update(generation_seed=a.eval_seed,source_indices=train_idx[real_sel].tolist())
        if name=="adcgan_subset":
            pool_meta.update(generation_seed=a.eval_seed,source_indices=fake_sel.tolist(),parent_metadata=fake_meta)
        save_pool(out/"pools"/name,pixels,labels,pool_meta,manifest["class_names"])
    @torch.no_grad()
    def embed(array,indices=None):
        n=len(array) if indices is None else len(indices)
        result=[]
        for start in range(0,n,8):
            batch=array[start:start+8] if indices is None else array[indices[start:start+8]]
            result.append(features(to_tensor(batch,device)).cpu())
        return torch.cat(result)
    # Validation is accessed only after distillation. No tuning or early stopping on it.
    if a.stage=="smoke":
        vsel=sample_ids(np.random.default_rng(a.eval_seed),[np.flatnonzero(val_y==c) for c in range(classes)],2)
    else:
        vsel=np.arange(len(val_y))
    zv=embed(images,val_idx[vsel]).to(device)
    truth=val_y[vsel]
    rows=[]
    for name,pixels in pools.items():
        z=embed(pixels).to(device)
        seed_all(a.eval_seed)
        clf=nn.Linear(dim,classes).to(device)
        with torch.no_grad():
            clf.weight.normal_(0,.01);clf.bias.zero_()
        optimizer=torch.optim.Adam(clf.parameters(),lr=.001)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,eval_steps)
        with (out/f"{name}_linear_loss.csv").open("w",newline="") as f:
            writer=csv.writer(f);writer.writerow(["step","loss"])
            for step in range(eval_steps):
                ids=torch.cat([torch.randint(a.ipc,(4,),device=device)+c*a.ipc for c in range(classes)])
                loss=F.cross_entropy(clf(z[ids]),syn_y[ids])
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();scheduler.step()
                writer.writerow([step+1,loss.item()])
        with torch.no_grad(): probs=clf(zv).softmax(1).cpu().numpy()
        scores=metric_dict(truth,probs,classes)
        torch.save(clf.state_dict(),out/f"{name}_linear_head.pt")
        np.savez_compressed(out/f"{name}_linear_predictions.npz",labels=truth,probabilities=probs)
        common.save_json(out/f"{name}_linear_result.json",dict(settings=settings,pool=name,evaluator="frozen DINOv2 linear probe",metrics=scores,validation_count=len(truth)))
        rows.append(dict(pool=name,evaluator="frozen DINOv2 linear probe",**{k:scores[k] for k in ("balanced_accuracy","accuracy","macro_f1","auroc")},validation_count=len(truth)))
        print(name,"linear probe",scores["balanced_accuracy"],flush=True)
    # Reuse the exact existing scratch classifier via its validated pool interface.
    # Random-real is a real subset despite the interface's 'synthetic' mode name.
    del model,zv,z,clf,optimizer,scheduler
    torch.cuda.empty_cache()
    for name in pools:
        scratch=out/f"{name}_scratch"
        command=[sys.executable,str(Path(__file__).resolve().with_name("lgm_scratch_bridge.py")),
                 "--root",str(root),"--dataset",a.dataset,"--mode","synthetic",
                 "--synthetic-dir",str(out/"pools"/name),"--steps",str(eval_steps),
                 "--seed",str(a.eval_seed),"--device","cuda","--output",str(scratch)]
        subprocess.run(command,check=True)
        result=json.loads((scratch/"result.json").read_text())
        scores=result["metrics"]
        rows.append(dict(pool=name,evaluator="scratch CNN",**{k:scores[k] for k in ("balanced_accuracy","accuracy","macro_f1","auroc")},validation_count=result["validation_count"]))
    # Only aggregate numbers/settings are eligible for artifact upload.
    summary=dict(settings=settings,results=rows,status="debug_only" if a.stage=="smoke" else "completed")
    common.save_json(out/"summary.json",summary)
    with (out/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print("Finished:",out,flush=True)

if __name__=="__main__":
    main()
