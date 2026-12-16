"""DMGD medical adaptation using pinned upstream DiT/semantic guidance.

Preflight is safe without weights. Sampling is gated on an explicitly
reviewed, manifest-bound medical DiT/VAE bundle; never substitutes ImageNet
labels or the local U-Net LDM for a compatible DiT.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import common
from run_classifier import prepare_synthetic
from run_lgm_medical import DATASETS, seed_all, sample_ids, save_pool, to_tensor

UPSTREAM="https://github.com/solomonWQC/DMGD"
REV="b79f57351cb8d2efdee9dcb3d7eea879e8a3a61a"

def folder_hash(folder):
    h=hashlib.sha256()
    for file in sorted(p for p in folder.rglob("*") if p.is_file()):
        h.update(file.relative_to(folder).as_posix().encode()+b"\0")
        h.update(common.checksum(file).encode()+b"\n")
    return h.hexdigest()

def bundle_review(bundle,manifest_sha,class_names):
    issues=[];meta={}
    f=bundle/"provenance.json"
    if not f.is_file(): return {},["Missing provenance.json; no approved medical conditional DiT bundle."]
    try: meta=json.loads(f.read_text())
    except Exception as e: return {},["Invalid provenance JSON: "+str(e)]
    if meta.get("approved_for_experiment") is not True: issues.append("Supervisor/data-provenance review not approved.")
    if meta.get("train_manifest_sha256")!=manifest_sha: issues.append("Training manifest mismatch.")
    if meta.get("class_names")!=class_names: issues.append("Medical class mapping mismatch.")
    if meta.get("training_split")!="train": issues.append("DiT training must be bound to training split.")
    if meta.get("validation_test_excluded") is not True: issues.append("Validation/test exclusion not attested.")
    if meta.get("external_pretraining_review")!="reviewed_no_known_overlap": issues.append("External pretraining (including VAE) not cleared.")
    for key in ("training_evidence","vae_source","dit_source"):
        if not isinstance(meta.get(key),str) or not meta[key].strip(): issues.append("Missing provenance: "+key)
    if meta.get("upstream_commit")!=REV: issues.append("DiT architecture commit mismatch.")
    if meta.get("architecture") not in ("DiT-S/2","DiT-S/4","DiT-B/2","DiT-B/4","DiT-XL/2"): issues.append("Unsupported DiT architecture.")
    if meta.get("image_size")!=256 or meta.get("latent_channels")!=4 or meta.get("latent_size")!=32: issues.append("Need upstream-compatible 256px RGB / 4x32x32 latents.")
    if meta.get("noise_schedule")!="linear" or meta.get("diffusion_steps")!=1000 or meta.get("learn_sigma") is not True: issues.append("Need original epsilon + learned variance schedule.")
    if meta.get("latent_scale")!=0.18215: issues.append("Need matching VAE/DiT scale 0.18215.")
    if not (bundle/"dit.pt").is_file(): issues.append("Missing dit.pt.")
    elif meta.get("dit_sha256")!=common.checksum(bundle/"dit.pt"): issues.append("DiT SHA mismatch.")
    vae=bundle/"vae"
    if not vae.is_dir() or not (vae/"config.json").is_file() or not list(vae.glob("*.safetensors")): issues.append("Missing local VAE config/safetensors.")
    elif meta.get("vae_sha256")!=folder_hash(vae): issues.append("VAE SHA mismatch.")
    return meta,issues

def ot_cost(current,history,centers,masses):
    # Same hypersphere cost and Sinkhorn marginal scaling as upstream;
    # epsilon-clamped denominators avoid zero division.
    x=torch.cat([*history,current],dim=0).flatten(1)
    C=torch.cdist(F.normalize(x,dim=1),F.normalize(centers,dim=1))
    K=torch.exp(-C/.1)
    a=torch.full((len(x),1),1/len(x),device=x.device)
    b=masses/masses.sum()
    for _ in range(5):
        K=K*(a/K.sum(1,keepdim=True).clamp_min(1e-12))
        K=K*(b/K.sum(0,keepdim=True).clamp_min(1e-12))
    return (K*C).sum()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--dataset",choices=DATASETS,required=True)
    p.add_argument("--stage",choices=["preflight","smoke","full"],default="preflight")
    p.add_argument("--ipc",type=int,choices=[10,50],default=10)
    a=p.parse_args()
    root=a.root.resolve();out=a.output.resolve();common.ROOT=root
    folder,manifest,images=common.load_data(a.dataset)
    sha=common.checksum(folder/"manifest.json")
    size,ch,classes,train_n,val_n,gan_name=DATASETS[a.dataset]
    if (manifest["resolution"],manifest["channels"],manifest["num_classes"])!=(size,ch,classes): raise ValueError("Unexpected data shape")
    train=[r for r in manifest["records"] if r["split"]=="train"]
    val=[r for r in manifest["records"] if r["split"]=="val"]
    if len(train)!=train_n or len(val)!=val_n: raise ValueError("Unexpected data split")
    ti=np.array([r["index"] for r in train]);ty=np.array([r["class_id"] for r in train])
    if set(ti)&set(r["index"] for r in val): raise ValueError("Overlapping splits")
    bundle=root/"model_weights"/"dmgd"/a.dataset
    meta,issues=bundle_review(bundle,sha,manifest["class_names"])
    out.mkdir(parents=True,exist_ok=False)
    preflight=dict(dataset=a.dataset,manifest_sha256=sha,class_names=manifest["class_names"],upstream=UPSTREAM,
        upstream_commit=REV,status="blocked" if issues else "provenance_files_passed",
        blockers=issues,local_bundle=str(bundle),
        note="Preflight validates declarations and file hashes, not the truth of external training provenance or model compatibility.")
    common.save_json(out/"preflight.json",preflight)
    print(json.dumps(preflight,indent=2),flush=True)
    if a.stage=="preflight": return
    if issues: raise RuntimeError("DMGD is blocked until a compatible medical DiT/VAE bundle is reviewed.")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    if common.checksum(folder/"images.npy")!=manifest["cache_sha256"]: raise ValueError("Data checksum mismatch")
    from diffusers import AutoencoderKL
    from sklearn.cluster import MiniBatchKMeans
    src=root/"external"/"DMGD"
    if not src.exists():
        subprocess.run(["git","clone",UPSTREAM+".git",str(src)],check=True)
        subprocess.run(["git","-C",str(src),"checkout","--detach",REV],check=True)
    if subprocess.check_output(["git","-C",str(src),"rev-parse","HEAD"],text=True).strip()!=REV: raise ValueError("Use pinned DMGD revision")
    if subprocess.check_output(["git","-C",str(src),"status","--porcelain","--untracked-files=no"],text=True).strip(): raise ValueError("Use unmodified upstream source")
    sys.path.insert(0,str(src))
    from models import DiT_models
    from diffusion import create_diffusion
    seed_all(17)
    vae=AutoencoderKL.from_pretrained(str(bundle/"vae"),local_files_only=True,use_safetensors=True).cuda().eval().requires_grad_(False)
    model=DiT_models[meta["architecture"]](input_size=32,num_classes=classes).cpu()
    sd=torch.load(bundle/"dit.pt",map_location="cpu",weights_only=True)
    if isinstance(sd,dict) and "ema" in sd: sd=sd["ema"]
    elif isinstance(sd,dict) and "model" in sd: sd=sd["model"]
    model.load_state_dict(sd,strict=True)
    del sd
    model.cuda().eval().requires_grad_(False)
    smoke=a.stage=="smoke"
    count=2 if smoke else a.ipc
    k=2 if smoke else 10
    max_ref=8 if smoke else 1000
    rng=np.random.default_rng(17)
    groups=[np.flatnonzero(ty==c) for c in range(classes)]
    targets={}
    # Bounded reference subset for the laptop. Fit K-means to TRAIN latents only.
    with torch.no_grad():
        for c,g in enumerate(groups):
            ix=rng.choice(g,min(max_ref,len(g)),replace=False);vectors=[]
            for start in range(0,len(ix),4):
                x=to_tensor(images[ti[ix[start:start+4]]],"cuda")
                if ch==1: x=x.repeat(1,3,1,1)
                x=F.interpolate(x,(256,256),mode="bilinear",align_corners=False,antialias=True)*2-1
                z=vae.encode(x).latent_dist.sample()*.18215
                if z.shape[1:]!=(4,32,32): raise ValueError("Incompatible VAE latent shape")
                vectors.append(z.flatten(1).cpu().numpy())
            features=np.concatenate(vectors)
            km=MiniBatchKMeans(n_clusters=k,random_state=17,n_init=3,batch_size=128).fit(features)
            mass=np.bincount(km.labels_,minlength=k)
            keep=mass>0
            targets[c]=(torch.from_numpy(km.cluster_centers_[keep]).cuda(),torch.from_numpy(mass[keep]).float().cuda())
            print("Reference class",c,"n=",len(ix),flush=True)
    settings=dict(method="DMGD medical conditional adaptation",dataset=a.dataset,stage=a.stage,ipc=count,
        source_manifest_sha256=sha,upstream_commit=REV,checkpoint_sha256=meta["dit_sha256"],
        vae_sha256=meta["vae_sha256"],architecture=meta["architecture"],classes=classes,seed=17,
        generation_seed=40717,eval_seed=717,centroids=k,max_reference_per_class=max_ref,
        noise_weight=.06,label_weight=.01,t_upper=900,t_lower=500,guidance_scale=.05,
        cfg_scale=4.,sampling_steps=50,guidance_index_window=[30,45],ot_epsilon=.1,ot_iterations=5,
        adaptation="medical labels and null class; CPU K-means; bounded real references; native-size export",
        command=sys.argv,torch=torch.__version__,gpu=torch.cuda.get_device_name(0))
    common.save_json(out/"settings.json",settings)
    (out/"packages.txt").write_text(subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True))
    diffusion=create_diffusion("50")
    seed_all(40717)
    labels=np.repeat(np.arange(classes,dtype=np.int64),count)
    pixels=np.empty((len(labels),size,size,ch),dtype=np.uint8)
    with (out/"guidance_loss.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["class","sample","reverse_index","ot_cost"])
        for c in range(classes):
            centers,masses=targets[c];history=[]
            for j in range(count):
                z=torch.randn(1,4,32,32,device="cuda")
                z=torch.cat([z,z],dim=0)
                y=torch.tensor([c,classes],device="cuda") # medical null ID, NOT 1000
                other=int(rng.choice([v for v in range(classes) if v!=c]))
                kwargs=dict(y=y,random_label=torch.tensor([other],device="cuda"),cfg_scale=4.,
                    t_upper=900,t_lower=500,noise_weight=.06,label_weight=.01)
                for i in range(diffusion.num_timesteps-1,-1,-1):
                    t=torch.full((2,),i,device="cuda",dtype=torch.long)
                    with torch.no_grad():
                        pred=diffusion.p_mean_variance(model.forward_with_cfg,z,t,clip_denoised=False,model_kwargs=kwargs)
                    mean=pred["mean"]
                    if 30<=i<=45:
                        # Detach the denoiser as upstream does; retain only the
                        # direct x_t -> predicted x_0 path for OT guidance.
                        x=z[:1].detach().requires_grad_(True)
                        x0=diffusion._predict_xstart_from_eps(x,t[:1],pred["eps"][:1])
                        loss=ot_cost(x0,history,centers,masses)
                        grad=-torch.autograd.grad(loss,x)[0]
                        if not torch.isfinite(grad).all(): raise FloatingPointError("Nonfinite DMGD guidance")
                        mean=mean+.05*torch.exp(.5*pred["log_variance"])*grad.detach()
                        w.writerow([c,j,i,loss.item()])
                    with torch.no_grad():
                        z=(mean+(torch.exp(.5*pred["log_variance"])*torch.randn_like(z) if i else 0)).detach()
                        if not torch.isfinite(z).all(): raise FloatingPointError("Nonfinite latent")
                history.append(z[:1].detach())
                with torch.no_grad():
                    im=vae.decode(z[:1]/.18215).sample
                    im=F.interpolate(im,(size,size),mode="bilinear",align_corners=False,antialias=True)
                    if ch==1: im=im.mean(1,keepdim=True)
                    if not torch.isfinite(im).all(): raise FloatingPointError("Nonfinite image")
                    pixels[c*count+j]=((im.clamp(-1,1)+1)*127.5).round().to(torch.uint8).permute(0,2,3,1).cpu().numpy()[0]
                f.flush();print("Generated",c,j+1,"/",count,flush=True)
    commit=subprocess.check_output(["git","-C",str(Path(__file__).resolve().parents[1]),"rev-parse","HEAD"],text=True).strip()
    pool_meta=dict(method=settings["method"],method_commit=commit,generation_seed=40717,source_manifest_sha256=sha,settings=settings)
    fake,fy,_=prepare_synthetic(root/"generated"/gan_name,manifest,sha)
    rng=np.random.default_rng(717)
    control_groups=groups
    if len(train)>10000:
        control_rng=np.random.default_rng(717)
        control_groups=[control_rng.choice(g,10000//classes,replace=False) for g in groups]
    r=sample_ids(rng,control_groups,count);s=sample_ids(rng,[np.flatnonzero(fy==c) for c in range(classes)],count)
    pools={"dmgd":pixels,"random_real":np.array(images[ti[r]],copy=True),"adcgan_subset":np.array(fake[s],copy=True)}
    for name,x in pools.items():
        m=dict(pool_meta,method=name)
        if name=="random_real": m.update(source_indices=ti[r].tolist(),generation_seed=717)
        if name=="adcgan_subset": m.update(source_indices=s.tolist(),generation_seed=717)
        save_pool(out/"pools"/name,x,labels,m,manifest["class_names"])
    del model,vae,targets,history,centers,masses
    torch.cuda.empty_cache()
    rows=[]
    for name in pools:
        target=out/(name+"_scratch")
        cmd=[sys.executable,str(Path(__file__).resolve().with_name("lgm_scratch_bridge.py")),
             "--root",str(root),"--dataset",a.dataset,"--mode","synthetic","--synthetic-dir",str(out/"pools"/name),
             "--steps","5" if smoke else "3000","--seed","717","--device","cuda","--output",str(target)]
        subprocess.run(cmd,check=True)
        scores=json.loads((target/"result.json").read_text())["metrics"]
        rows.append(dict(pool=name,validation_count=val_n,**{key:scores[key] for key in ("balanced_accuracy","accuracy","macro_f1","auroc")}))
    common.save_json(out/"summary.json",dict(settings=settings,results=rows,status="debug_only" if smoke else "completed"))
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=="__main__":
    main()
