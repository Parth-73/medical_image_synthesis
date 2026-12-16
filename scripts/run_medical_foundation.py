"""Frozen medical foundation-model comparison, no validation tuning."""
import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from functools import partial
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image

import common
from run_classifier import prepare_synthetic
from run_lgm_medical import DATASETS, metric_dict, sample_ids, seed_all, to_tensor, weight_hash

MRI_CORE_COMMIT = "0f4f452614013873f8bb58a1fd613dbe36b58aba"
MODEL_IDS = {"phikon": "owkin/phikon", "phikon-v2": "owkin/phikon-v2",
             "uni": "hf-hub:MahmoodLab/uni",
             "dinov2": "vit_small_patch14_dinov2.lvd142m",
             "mri-core": "mazurowski-lab/mri_foundation"}

def load_mri_core(root):
    # Official SAM-style encoder, avoiding any untrained segmentation neck.
    src = root / "external" / "MRI-CORE"
    ckpt = root / "model_weights" / "MRI_CORE_vitb.pth"
    if not ckpt.is_file():
        raise FileNotFoundError("Download official MRI-CORE weights to " + str(ckpt))
    if not src.exists():
        subprocess.run(["git","clone","https://github.com/mazurowski-lab/mri_foundation.git",str(src)],check=True)
        subprocess.run(["git","-C",str(src),"checkout","--detach",MRI_CORE_COMMIT],check=True)
    rev=subprocess.check_output(["git","-C",str(src),"rev-parse","HEAD"],text=True).strip()
    if rev!=MRI_CORE_COMMIT:
        raise ValueError("MRI-CORE checkout must match documented commit: "+MRI_CORE_COMMIT)
    if subprocess.check_output(["git","-C",str(src),"status","--porcelain","--untracked-files=no"],text=True).strip():
        raise ValueError("MRI-CORE tracked files modified; use clean pinned checkout")
    sys.path.insert(0,str(src))
    from models.sam.modeling.image_encoder import ImageEncoderViT
    args=SimpleNamespace(if_encoder_adapter=False,encoder_adapter_depths=[])
    encoder=ImageEncoderViT(args=args,img_size=224,patch_size=16,embed_dim=768,
        depth=12,num_heads=12,mlp_ratio=4,qkv_bias=True,norm_layer=partial(nn.LayerNorm,eps=1e-6),
        use_rel_pos=False,window_size=14,global_attn_indexes=(2,5,8,11))
    encoder.neck=nn.Identity()
    sd=torch.load(ckpt,map_location="cpu",weights_only=True)
    for key in ("model","teacher","student","state_dict"):
        if isinstance(sd,dict) and key in sd and isinstance(sd[key],dict): sd=sd[key]
    target=encoder.state_dict()
    mapped={}
    for key,value in sd.items():
        if not isinstance(value,torch.Tensor): continue
        k=key
        for prefix in ("module.","backbone.","image_encoder."):
            if k.startswith(prefix): k=k[len(prefix):]
        parts=k.split(".")
        if len(parts)>3 and parts[0]=="blocks" and parts[1].isdigit() and parts[2].isdigit():
            k=".".join([parts[0],*parts[2:]])
        k=k.replace("mlp.fc1.","mlp.lin1.").replace("mlp.fc2.","mlp.lin2.")
        if k not in target: continue
        if k=="pos_embed":
            if value.ndim==3:
                n=value.shape[1]
                side=math.isqrt(n)
                if side*side!=n:
                    value=value[:,1:];side=math.isqrt(value.shape[1])
                if side*side!=value.shape[1]: raise ValueError("Unsupported MRI-CORE position embedding")
                value=value.reshape(1,side,side,-1)
            if value.ndim!=4: raise ValueError("Unsupported position embedding")
            value=F.interpolate(value.permute(0,3,1,2).float(),(14,14),mode="bilinear",align_corners=False).permute(0,2,3,1)
        if value.shape!=target[k].shape: raise ValueError("MRI-CORE shape mismatch: "+k)
        if k in mapped: raise ValueError("Duplicate MRI-CORE key: "+k)
        mapped[k]=value
    # Never proceed with randomly initialized backbone blocks.
    missing=set(target)-set(mapped)
    if missing: raise ValueError("MRI-CORE backbone keys missing: "+str(sorted(missing)[:20]))
    encoder.load_state_dict(mapped,strict=True)
    del sd,mapped,target
    return encoder, dict(checkpoint_sha256=common.checksum(ckpt),upstream_commit=rev,
                         pooling="mean spatial tokens before segmentation neck",
                         input_size=224,preprocess="resize; grayscale repeated RGB; [0,1]",
                         adaptation="interpolated absolute position embedding; 224px input")

def make_encoder(name,root):
    if name=="mri-core":
        model,details=load_mri_core(root)
        def preprocess(array):
            x=to_tensor(array,"cpu")
            if x.shape[1]==1: x=x.repeat(1,3,1,1)
            return F.interpolate(x,(224,224),mode="bilinear",align_corners=False,antialias=True)
        def forward(x): return model(x).mean((2,3))
    elif name in ("phikon","phikon-v2"):
        from transformers import AutoModel,AutoImageProcessor
        from huggingface_hub import model_info
        mid=MODEL_IDS[name]; revision=model_info(mid).sha
        processor=AutoImageProcessor.from_pretrained(mid,revision=revision,trust_remote_code=False)
        model,load_info=AutoModel.from_pretrained(mid,revision=revision,trust_remote_code=False,
            use_safetensors=True,output_loading_info=True)
        missing=[k for k in load_info["missing_keys"] if not k.startswith("pooler.")]
        if missing or load_info["mismatched_keys"]: raise ValueError("Incomplete pretrained backbone: "+str(missing))
        details=dict(hf_revision=revision,pooling="CLS token",processor=processor.to_dict())
        def preprocess(array):
            rgb=[Image.fromarray(im.squeeze(-1) if im.shape[-1]==1 else im).convert("RGB") for im in array]
            return processor(images=rgb,return_tensors="pt")["pixel_values"]
        def forward(x): return model(pixel_values=x).last_hidden_state[:,0]
    else:
        import timm
        from timm.data import resolve_model_data_config,create_transform
        if name=="dinov2":
            from run_lgm_medical import rgb_input
            model=timm.create_model(MODEL_IDS[name],pretrained=True,num_classes=0,img_size=112)
            details=dict(pooling="model default embedding",preprocess="LGM 112px RGB and ImageNet normalization")
            def preprocess(array): return rgb_input(to_tensor(array,"cpu"),112)
        else:
            # Official UNI loader requires LayerScale and dynamic image size.
            model=timm.create_model(MODEL_IDS[name],pretrained=True,num_classes=0,init_values=1e-5,dynamic_img_size=True)
            cfg=resolve_model_data_config(model)
            transform=create_transform(**cfg,is_training=False)
            details=dict(pooling="model default embedding",preprocess=cfg)
            def preprocess(array):
                return torch.stack([transform(Image.fromarray(im.squeeze(-1) if im.shape[-1]==1 else im).convert("RGB")) for im in array])
        def forward(x): return model(x)
    model.eval().requires_grad_(False)
    details["weights_sha256"]=weight_hash(model)
    model.to("cuda")
    return model,preprocess,forward,details

def select_pool(root,dataset,ipc,manifest_sha):
    # Explicitly require a unique full run; do not pick by score or timestamp.
    matches=[]
    for folder in sorted((root/"results").glob(f"lgm_{dataset}_ipc{ipc}_full_*")):
        f=folder/"summary.json"
        if f.is_file():
            j=json.loads(f.read_text())
            s=j.get("settings",{})
            if j.get("status")=="completed" and s.get("source_manifest_sha256")==manifest_sha and s.get("ipc")==ipc:
                matches.append(folder)
    if len(matches)!=1:
        raise ValueError(f"Expected one completed LGM {dataset} IPC {ipc} run; found {len(matches)}. Resolve duplicates explicitly before comparison.")
    return matches[0]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--dataset",choices=DATASETS,required=True)
    p.add_argument("--model",choices=MODEL_IDS,required=True)
    p.add_argument("--stage",choices=["smoke","full"],default="smoke")
    p.add_argument("--batch",type=int,default=4,choices=[1,2,4,8])
    p.add_argument("--seed",type=int,default=717)
    a=p.parse_args()
    if a.model=="mri-core" and a.dataset!="figshare": p.error("MRI-CORE is the MRI comparator")
    if a.model in ("uni","phikon","phikon-v2") and a.dataset!="pathmnist": p.error("Pathology comparator requires PathMNIST")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    root=a.root.resolve();out=a.output.resolve();common.ROOT=root
    seed_all(a.seed)
    size,ch,classes,train_n,val_n,gan_name=DATASETS[a.dataset]
    folder,manifest,images=common.load_data(a.dataset)
    sha=common.checksum(folder/"manifest.json")
    if common.checksum(folder/"images.npy")!=manifest["cache_sha256"]: raise ValueError("Cache mismatch")
    if (manifest["resolution"],manifest["channels"],manifest["num_classes"])!=(size,ch,classes): raise ValueError("Unexpected data")
    tr=[r for r in manifest["records"] if r["split"]=="train"]
    va=[r for r in manifest["records"] if r["split"]=="val"]
    if len(tr)!=train_n or len(va)!=val_n: raise ValueError("Unexpected split counts")
    if set(r["index"] for r in tr)&set(r["index"] for r in va): raise ValueError("Split overlap")
    if len(tr)>10000:
        rng=np.random.default_rng(a.seed)
        sel=sample_ids(rng,[np.array([i for i,r in enumerate(tr) if r["class_id"]==c]) for c in range(classes)],10000//classes)
        tr=[tr[i] for i in sorted(sel)]
    ti=np.array([r["index"] for r in tr]);ty=np.array([r["class_id"] for r in tr])
    vi=np.array([r["index"] for r in va]);vy=np.array([r["class_id"] for r in va])
    fake,fy,fmeta=prepare_synthetic(root/"generated"/gan_name,manifest,sha)
    if len(fake)!=len(ti): raise ValueError("Expected equal real and GAN pool counts")
    if a.stage=="smoke":
        rng=np.random.default_rng(a.seed)
        s=sample_ids(rng,[np.flatnonzero(ty==c) for c in range(classes)],2);ti,ty=ti[s],ty[s]
        s=sample_ids(rng,[np.flatnonzero(fy==c) for c in range(classes)],2);fake,fy=fake[s],fy[s]
        s=sample_ids(rng,[np.flatnonzero(vy==c) for c in range(classes)],2);vi,vy=vi[s],vy[s]
    out.mkdir(parents=True,exist_ok=False)
    model,prep,forward,details=make_encoder(a.model,root)
    steps=5 if a.stage=="smoke" else 3000
    settings=dict(dataset=a.dataset,model=a.model,model_id=MODEL_IDS[a.model],details=details,
        stage=a.stage,seed=a.seed,steps=steps,batch=a.batch,precision="float32",lr=.001,
        source_manifest_sha256=sha,validation_count=len(vy),external_pretraining_overlap="not ruled out; exploratory",
        command=sys.argv,commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        torch=torch.__version__,gpu=torch.cuda.get_device_name(0))
    common.save_json(out/"settings.json",settings)
    (out/"packages.txt").write_text(subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True))
    @torch.inference_mode()
    def embed(array,indices=None):
        n=len(array) if indices is None else len(indices);result=[]
        for start in range(0,n,a.batch):
            batch=array[start:start+a.batch] if indices is None else array[indices[start:start+a.batch]]
            z=forward(prep(batch).to("cuda")).float()
            if z.ndim!=2 or not torch.isfinite(z).all(): raise ValueError("Invalid embedding")
            result.append(z.cpu())
            if start%max(a.batch,500//a.batch*a.batch)==0: print(f"Embedding {start}/{n}",flush=True)
        return torch.cat(result)
    zr,zs,zv=embed(images,ti),embed(fake),embed(images,vi)
    pools={"real_full":(zr,ty,"real",len(ty),0),"adcgan_full":(zs,fy,"adcgan",0,len(fy)),
           "mixed_full":(torch.cat([zr,zs]),np.r_[ty,fy],"mixed",len(ty),len(fy))}
    if a.stage=="full":
        for ipc in (10,50):
            source=select_pool(root,a.dataset,ipc,sha)
            for name in ("lgm","random_real","adcgan_subset"):
                x,y,_=prepare_synthetic(source/"pools"/name,manifest,sha)
                if len(y)!=ipc*classes or not np.all(np.bincount(y,minlength=classes)==ipc):
                    raise ValueError("Incorrect small pool")
                pools[f"{name}_{ipc}"]=(embed(x),y,str(source.name)+"/pools/"+name,len(y) if name=="random_real" else 0,0 if name=="random_real" else len(y))
    del model,forward,prep,zr,zs
    torch.cuda.empty_cache()
    rows=[]
    for name,(z,y,source,real_n,syn_n) in pools.items():
        seed_all(a.seed)
        z=z.to("cuda"); y=torch.as_tensor(y,dtype=torch.long,device="cuda")
        groups=[torch.nonzero(y==c).flatten() for c in range(classes)]
        clf=nn.Linear(z.shape[1],classes).cuda()
        with torch.no_grad(): clf.weight.normal_(0,.01);clf.bias.zero_()
        opt=torch.optim.Adam(clf.parameters(),lr=.001)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
        with (out/(name+"_loss.csv")).open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["step","loss"])
            for step in range(steps):
                ids=torch.cat([g[torch.randint(len(g),(4,),device="cuda")] for g in groups])
                loss=F.cross_entropy(clf(z[ids]),y[ids])
                if not torch.isfinite(loss): raise FloatingPointError("Nonfinite probe loss")
                opt.zero_grad(set_to_none=True);loss.backward();opt.step();scheduler.step()
                w.writerow([step+1,loss.item()])
        with torch.no_grad(): probs=clf(zv.cuda()).softmax(1).cpu().numpy()
        scores=metric_dict(vy,probs,classes)
        torch.save(clf.state_dict(),out/(name+"_head.pt"))
        np.savez_compressed(out/(name+"_predictions.npz"),labels=vy,probabilities=probs)
        common.save_json(out/(name+"_result.json"),dict(settings=settings,pool=name,source=source,metrics=scores,real_pool=real_n,synthetic_pool=syn_n))
        rows.append(dict(pool=name,source=source,real_pool=real_n,synthetic_pool=syn_n,validation_count=len(vy),**{k:scores[k] for k in ("balanced_accuracy","accuracy","macro_f1","auroc")}))
        print(name,scores["balanced_accuracy"],flush=True)
    common.save_json(out/"summary.json",dict(settings=settings,results=rows,status="completed" if a.stage=="full" else "debug_only"))
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=="__main__":
    main()
