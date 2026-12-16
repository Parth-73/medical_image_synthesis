# Phase 2/3: medical foundation models, latent diffusion and DMGD

All workflows are manual, target the existing Windows medical-gpu runner
and use its shared concurrency group. Project root is
D:\Projects\IIT KGP\medical_image_synthesis. Run one job at a time.
New jobs have NOT been started. The ongoing LGM run should finish first.
Each full experiment uses the original train/val mapping and keeps final test
records unused. Numerical summaries only go to private Actions artifacts;
raw medical images, prediction arrays, model weights, HF credentials and
runner files remain local. After reviewing full results, append them to
master_results.csv; smoke/preflight numbers are not research results.

## A. Foundation models

Workflow: .github/workflows/medical-foundation.yml
Script: scripts/run_medical_foundation.py
Environment: foundation-medical, cloned from adcgan.

Start PathMNIST / phikon / smoke / batch 4; then full after reviewing.
Repeat with phikon-v2 or UNI if desired. UNI requires author-gated Hugging
Face access (https://huggingface.co/MahmoodLab/uni) and local authentication
under the runner's Windows account; never commit a token. Phikon and
Phikon-v2 are pathology-specific; DINOv2 is a general-purpose reference.
A full run compares 9 pools: real, ADC-GAN, equal mixture; LGM, random real
and ADC-GAN at 10 and 50 IPC. The small pools are taken unchanged from
the completed LGM runs. The script requires a unique completed LGM output
per IPC so that selection cannot be based on validation scores. Full
PathMNIST training pool uses the same fixed 9,999 real records as the
original classifier. Frozen embeddings and linear heads only, 3,000
updates, 4 examples/class/update, Adam 0.001, cosine schedule, seed 717.
No validation tuning. Smoke uses 2/class and 5 updates.
Model-specific preprocessing and loaded weight SHA-256 are saved. All four
metrics, recalls, confusion matrices and local predictions are retained.
External pretraining overlap is not ruled out; interpret as exploratory.
Pathology 64px patches are resized to each encoder's expected input;
original microns/pixel and high-resolution detail cannot be recovered.

MRI-CORE is a 2D MRI-specific model: https://github.com/mazurowski-lab/mri_foundation
Author checkpoint link: https://drive.google.com/file/d/1nPkTI3H0vsujlzwY8jxjKwAbOCTJv4yW/view?usp=sharing
Download the official checkpoint locally, rename/copy to
model_weights/MRI_CORE_vitb.pth under the research root. Review pretraining
sources and licence; do not substitute generic SAM or a tumour classifier.
The script clones upstream at 0f4f452614013873f8bb58a1fd613dbe36b58aba
and uses its encoder, resizing positional embeddings to 224px and mean
pooling pre-neck tokens so random segmentation weights are excluded.
Requires every encoder parameter to load; unknown formats fail closed.
This reduced-resolution pooling adaptation is not an author benchmark.
Use figshare / mri-core / smoke / batch 1 or 2 initially.
BrainIAC requires volumetric inputs; BrainDINO authors have not released
the weights in their README; BrainFound's released checkpoint is 3D.
Do not fabricate volumes from individual slices. These are not implemented.

## B. Medical latent diffusion

Requested paper: Niehues et al. 2024,
https://doi.org/10.1016/j.compbiomed.2024.108410
Author code: https://github.com/janniehues/my_LDM
Base: https://github.com/CompVis/latent-diffusion

The author README supplies a dataloader and generation script, not a
standalone training package. Exact reproduction requires the matching
CompVis code revision, first-stage architecture/checkpoint, training
configuration (conditioning, optimizer, schedule and resolution), latent
scaling, and documented medical pretraining sources. The authors' weights
must be checked for PathMNIST val/test overlap before use. No such verified
bundle has been established here. Obtain these details from the supervisor
or authors before claiming replication.

Implemented separately: a locally trained, low-memory class-conditional
latent diffusion pilot using standard Diffusers components (not the
Niehues implementation or a novel model). Review this deviation with the
supervisor before reporting full runs as a method comparison.
Workflow: .github/workflows/medical-ldm.yml
Script: scripts/run_medical_ldm.py
Environment: ldm-medical cloned from adcgan; diffusers 0.35.1.
First run pathmnist / smoke / batch 8 (use 2 or 4 if OOM).
Both VAE and U-Net train from scratch on the designated train split:
native grayscale 128px MRI and RGB 64px pathology; VAE 4 latent channels,
factor 4 downsampling; L1 plus 0.001 KL; 5,000 VAE and 20,000 denoiser
updates; AdamW 2e-4, batch 8; epsilon MSE, 1,000 linear noise steps;
training-only latent scaling, DDIM 50 sampling steps; class embeddings.
Smoke runs two updates per stage and two images/class.
Full generates 720/class MRI or 1,111/class PathMNIST and evaluates
real/synthetic/mixed via unchanged scratch classifier (3,000 updates,
seed 717); saves VAE reconstruction grid, generated grid, checkpoints,
loss logs and results locally. Training seed 17; generation seed 40717.
Proposed budgets are not ADC-GAN-equivalent and not published defaults.
No privacy guarantee is implied. Checkpoint resume is not yet automated.

## C. DMGD

Paper/code: https://github.com/solomonWQC/DMGD
Pinned upstream: b79f57351cb8d2efdee9dcb3d7eea879e8a3a61a
Workflow: .github/workflows/medical-dmgd.yml
Script: scripts/run_medical_dmgd.py
Run preflight for each dataset. A successful preflight workflow may report
"blocked"; this is NOT a successful DMGD experiment.

The released examples use ImageNet DiT class embeddings and a 256px RGB
VAE. Medical labels must have trained medical embeddings; a medical
conditional DiT and compatible VAE are required. The local LDM pilot is
a U-Net at native resolution and is NOT a drop-in DiT checkpoint.
The DMGD adaptation is implemented but cannot execute sampling until
the local model bundle is supplied and reviewed. Training/obtaining
the medical DiT is a separate prerequisite, not part of DMGD sampling.

Bundle layout under model_weights/dmgd/figshare or model_weights/dmgd/pathmnist:
  provenance.json
  dit.pt
  vae/config.json
  vae/<safetensors weights>

Use research_tracking/DMGD_PROVENANCE_TEMPLATE.json as a checklist, not an
approval or a ready-to-run manifest. Replace placeholders only from verified
training records. Bind DiT to the exact train manifest and class names;
verify VAE provenance too. Compute dit_sha256 as SHA-256 of checkpoint
bytes and vae_sha256 using folder_hash() in run_medical_dmgd.py (sorted
relative filenames and hashes). Do not set approval/exclusion booleans
until actually reviewed. Strict checkpoint loading is required.

After review, smoke with IPC 10 generates 2/class and verifies all outputs.
Full runs generate 10 or 50/class using pinned upstream DiT and semantic
conditioning, correct medical null ID, 50 reverse steps and upstream
guidance index window 30–45. OT uses hyperspherical distances and
Sinkhorn; bounded CPU MiniBatchKMeans (up to 1,000 train images/class,
10 centroids), previous generated latent memory, negative OT gradient
with upstream posterior-std scaling; export native RGB or grayscale.
This is a medical low-memory adaptation, not exact ImageNet reproduction.
Scratch CNN compares DMGD against equally sized random real and ADC-GAN
controls; future foundation probes can use the saved pools. No validation
data is used in centroid fitting or sampling. GPU feasibility and
checkpoint compatibility have NOT been tested. DiT-XL may exceed 6GB;
an approved smaller compatible DiT is preferable.

## Execution order
1. Let the current PathMNIST LGM job finish.
2. Foundation Phikon smoke, then full if clean; MRI-CORE after official
   checkpoint is obtained and reviewed.
3. LDM smoke, then discuss the separate pilot and original paper requirements.
4. DMGD preflight; collect missing model evidence before sampling.
5. Record full results, repeat seeds as appropriate, synchronize Excel.

The code and workflows are unexecuted new implementations. Inspect local
grids, runtime warnings and metrics before treating their output as evidence.
