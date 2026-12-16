"""Train-only lightweight conditional latent diffusion baseline.

Uses standard Hugging Face Diffusers VAE/U-Net/DDIM components.
This is a separate low-memory adaptation, NOT the Niehues 2024 checkpoint
or a reproduction of their full CompVis training recipe.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import common
from run_lgm_medical import DATASETS, seed_all, save_pool, to_tensor

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--dataset",required=True,choices=DATASETS)
    p.add_argument("--stage",choices=["smoke","full"],default="smoke")
    p.add_argument("--batch",type=int,default=8,choices=[2,4,8,16])
    p.add_argument("--seed",type=int,default=17)
    a=p.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    from diffusers import AutoencoderKL, UNet2DModel, DDPMScheduler, DDIMScheduler
    import diffusers
    root=a.root.resolve();out=a.output.resolve();common.ROOT=root
    seed_all(a.seed)
    rng=np.random.default_rng(a.seed)
    size,ch,classes,train_n,val_n,_=DATASETS[a.dataset]
    folder,manifest,images=common.load_data(a.dataset)
    sha=common.checksum(folder/"manifest.json")
    if common.checksum(folder/"images.npy")!=manifest["cache_sha256"]: raise ValueError("Cache mismatch")
    if (manifest["resolution"],manifest["channels"],manifest["num_classes"])!=(size,ch,classes): raise ValueError("Data shape mismatch")
    train=[r for r in manifest["records"] if r["split"]=="train"]
    val=[r for r in manifest["records"] if r["split"]=="val"]
    if len(train)!=train_n or len(val)!=val_n: raise ValueError("Unexpected split counts")
    ti=np.array([r["index"] for r in train]);ty=np.array([r["class_id"] for r in train])
    if len(set(ti))!=len(ti) or set(ti)&set(r["index"] for r in val): raise ValueError("Invalid split")
    groups=[np.flatnonzero(ty==c) for c in range(classes)]
    if any(len(g)==0 for g in groups): raise ValueError("Missing class")
    out.mkdir(parents=True,exist_ok=False)
    smoke=a.stage=="smoke"
    vae_steps=2 if smoke else 5000
    denoise_steps=2 if smoke else 20000
    sample_steps=2 if smoke else 50
    ipc=2 if smoke else (720 if a.dataset=="figshare" else 1111)
    eval_steps=5 if smoke else 3000
    latent_size=size//4
    commit=subprocess.check_output(["git","-C",str(Path(__file__).resolve().parents[1]),"rev-parse","HEAD"],text=True).strip()
    settings=dict(method="Local conditional LDM adaptation",reference="Niehues et al. 2024 (motivation only; not exact reproduction)",
        dataset=a.dataset,stage=a.stage,classes=classes,class_names=manifest["class_names"],source_manifest_sha256=sha,
        train_count=len(train),validation_count=len(val),seed=a.seed,generation_seed=40717,eval_seed=717,
        vae_steps=vae_steps,denoise_steps=denoise_steps,batch=a.batch,vae_lr=.0002,denoiser_lr=.0002,
        vae_loss="mean L1 + 0.001 mean KL per latent element",latent_channels=4,latent_size=latent_size,
        diffusion_timesteps=1000,beta_schedule="linear",prediction_type="epsilon",sampling="DDIM eta=0",
        sampling_steps=sample_steps,images_per_class=ipc,eval_steps=eval_steps,conditioning="learned class embedding",
        external_pretraining="none (VAE and denoiser trained only on local training split)",
        real_sampling="uniform class then uniform training record with replacement",precision="float32",
        vae_real_presentations=vae_steps*a.batch,denoise_real_presentations=denoise_steps*a.batch,
        commit=commit,command=sys.argv,torch=torch.__version__,diffusers=diffusers.__version__,
        gpu=torch.cuda.get_device_name(0))
    common.save_json(out/"settings.json",settings)
    (out/"packages.txt").write_text(subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True))
    def draw(n):
        ys=rng.integers(0,classes,size=n,dtype=np.int64)
        idx=np.array([rng.choice(groups[c]) for c in ys])
        return to_tensor(images[ti[idx]],"cuda")*2-1,torch.from_numpy(ys).cuda()
    vae=AutoencoderKL(in_channels=ch,out_channels=ch,
        down_block_types=("DownEncoderBlock2D",)*3,up_block_types=("UpDecoderBlock2D",)*3,
        block_out_channels=(32,64,128),layers_per_block=1,latent_channels=4,
        norm_num_groups=8,sample_size=size,mid_block_add_attention=False).cuda()
    opt=torch.optim.AdamW(vae.parameters(),lr=.0002)
    def update(loss,model,optimizer):
        if not torch.isfinite(loss): raise FloatingPointError("Nonfinite training loss")
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        optimizer.step()
    def checkpoint(name,model,optimizer,step):
        temp=out/(name+".tmp")
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=step,
            config=dict(model.config),settings=settings,numpy_rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),temp)
        temp.replace(out/(name+".pt"))
    vae.train()
    with (out/"vae_loss.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["step","loss","l1","kl"])
        for step in range(1,vae_steps+1):
            x,_=draw(a.batch);posterior=vae.encode(x).latent_dist
            z=posterior.sample()
            if z.shape[1:]!=(4,latent_size,latent_size): raise ValueError("Incorrect VAE latent size")
            decoded=vae.decode(z).sample
            l1=F.l1_loss(decoded,x)
            kl=.5*(posterior.mean.square()+posterior.logvar.exp()-1-posterior.logvar).mean()
            loss=l1+.001*kl
            update(loss,vae,opt);w.writerow([step,loss.item(),l1.item(),kl.item()])
            if step==1 or step%100==0 or step==vae_steps:
                f.flush();print("VAE",step,loss.item(),flush=True)
            if step%1000==0 or step==vae_steps: checkpoint("vae_checkpoint",vae,opt,step)
    vae.eval().requires_grad_(False)
    del opt,posterior,z,decoded,l1,kl,loss,x
    torch.cuda.empty_cache()
    # Estimate scaling exclusively from training images, including posterior noise.
    with torch.no_grad():
        stats=[]
        for _ in range(2 if smoke else 32):
            x,_=draw(a.batch);stats.append(vae.encode(x).latent_dist.sample().cpu())
        bank=torch.cat(stats)
        mean=float(bank.mean());std=float(bank.std(unbiased=False))
        if not np.isfinite(std) or std<1e-5: raise ValueError("Degenerate latent scale")
        del bank,stats
        x,y=draw(a.batch)
        rec=vae.decode(vae.encode(x).latent_dist.mode()).sample.clamp(-1,1)
        settings.update(latent_mean=mean,latent_std=std,latent_scale_fit_images=(2 if smoke else 32)*a.batch,
            training_reconstruction_l1=float(F.l1_loss(rec,x)))
        # Save train-only examples locally, in a paired grid.
        from torchvision.utils import save_image
        save_image(torch.cat([x,rec]),out/"train_reconstruction.png",nrow=a.batch,normalize=True,value_range=(-1,1))
    common.save_json(out/"settings.json",settings)
    model=UNet2DModel(sample_size=latent_size,in_channels=4,out_channels=4,
        down_block_types=("DownBlock2D",)*3,up_block_types=("UpBlock2D",)*3,
        block_out_channels=(32,64,128),layers_per_block=2,norm_num_groups=8,
        num_class_embeds=classes).cuda()
    schedule=DDPMScheduler(num_train_timesteps=1000,beta_schedule="linear",prediction_type="epsilon",clip_sample=False)
    opt=torch.optim.AdamW(model.parameters(),lr=.0002)
    model.train()
    with (out/"diffusion_loss.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["step","epsilon_mse"])
        for step in range(1,denoise_steps+1):
            x,y=draw(a.batch)
            with torch.no_grad(): z=(vae.encode(x).latent_dist.sample()-mean)/std
            noise=torch.randn_like(z);t=torch.randint(0,1000,(len(z),),device="cuda")
            noisy=schedule.add_noise(z,noise,t)
            pred=model(noisy,t,class_labels=y).sample
            loss=F.mse_loss(pred,noise);update(loss,model,opt)
            w.writerow([step,loss.item()])
            if step==1 or step%100==0 or step==denoise_steps:
                f.flush();print("Diffusion",step,loss.item(),flush=True)
            if step%1000==0 or step==denoise_steps: checkpoint("denoiser_checkpoint",model,opt,step)
    model.eval().requires_grad_(False)
    seed_all(40717)
    sampler=DDIMScheduler.from_config(schedule.config,clip_sample=False)
    sampler.set_timesteps(sample_steps,device="cuda")
    # Preallocate uint8 output; keep all samples and requested labels.
    labels=np.repeat(np.arange(classes,dtype=np.int64),ipc)
    pixels=np.empty((len(labels),size,size,ch),dtype=np.uint8)
    with torch.inference_mode():
        for start in range(0,len(labels),a.batch):
            end=min(start+a.batch,len(labels));y=torch.from_numpy(labels[start:end]).cuda()
            z=torch.randn(len(y),4,latent_size,latent_size,device="cuda")
            for t in sampler.timesteps:
                pred=model(z,t,class_labels=y).sample
                z=sampler.step(pred,t,z,eta=0.0).prev_sample
            im=vae.decode(z*std+mean).sample
            if not torch.isfinite(im).all(): raise FloatingPointError("Nonfinite generated images")
            pixels[start:end]=((im.clamp(-1,1)+1)*127.5).round().to(torch.uint8).permute(0,2,3,1).cpu().numpy()
            if start%max(a.batch,200//a.batch*a.batch)==0 or end==len(labels):
                print("Generated",end,"/",len(labels),flush=True)
    metadata=dict(method=settings["method"],method_commit=commit,generation_seed=40717,source_manifest_sha256=sha,
        settings=settings,vae_checkpoint_sha256=common.checksum(out/"vae_checkpoint.pt"),
        denoiser_checkpoint_sha256=common.checksum(out/"denoiser_checkpoint.pt"))
    save_pool(out/"generated",pixels,labels,metadata,manifest["class_names"])
    del model,vae,opt,pred,z,im,pixels
    torch.cuda.empty_cache()
    rows=[]
    # Smoke validates the generator + classifier connection. Full uses the
    # original real / synthetic / mixed protocol, with all validation images.
    for mode in (["synthetic"] if smoke else ["real","synthetic","mixed"]):
        target=out/("classifier_"+mode)
        command=[sys.executable,str(Path(__file__).resolve().with_name("lgm_scratch_bridge.py")),
            "--root",str(root),"--dataset",a.dataset,"--mode",mode,"--steps",str(eval_steps),
            "--seed","717","--device","cuda","--output",str(target)]
        if mode!="real": command+=["--synthetic-dir",str(out/"generated")]
        subprocess.run(command,check=True)
        result=json.loads((target/"result.json").read_text())
        scores=result["metrics"]
        rows.append(dict(mode=mode,validation_count=result["validation_count"],
            **{k:scores[k] for k in ("balanced_accuracy","accuracy","macro_f1","auroc")}))
        print(mode,scores["balanced_accuracy"],flush=True)
    common.save_json(out/"summary.json",dict(settings=settings,results=rows,status="debug_only" if smoke else "completed"))
    with (out/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=="__main__":
    main()
