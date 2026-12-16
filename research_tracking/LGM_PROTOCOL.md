# Medical LGM experiments

## Scope and method
Reference: Cazenavette et al., Dataset Distillation for Pre-Trained Self-Supervised Vision Models (NeurIPS 2025).
Official code: https://github.com/GeorgeCazenavette/linear-gradient-matching
Paper: https://arxiv.org/abs/2511.16674

This is a local, low-memory adaptation of the published LGM weight-and-bias
gradient cosine-matching objective, not a verbatim run of the upstream default
pyramid implementation. It uses a fresh random linear head each update and a
frozen DINOv2 ViT-S/14 encoder. The cross-entropy head gradient is calculated
analytically, retaining the gradient through the synthetic features to pixels.
The self-test compares both the head gradient and its vector-Jacobian product
against PyTorch autograd. Pixels are represented by sigmoid(2 * logits), at the
native medical resolution; MRI stays single-channel and is replicated only at
encoder input. Settings differ from upstream defaults: direct pixels, 112px
encoder input, balanced stochastic minibatches (one example per class),
no augmentation during distillation or linear probing, 5,000 distillation
updates, Adam lr 0.002. These are pilot adaptation choices for a 6GB GPU.
The backbone is general-purpose, not a medical foundation model. The SHA-256
of its loaded state and package versions are recorded; first use requires
downloading pretrained timm weights. External pretraining overlap has not
been independently ruled out.

## Data policy
Use only prepared official train and val records. Check manifest and cache
hash, dimensions and counts. No resplitting or access to final test records.
LGM uses the complete training pool; random-real controls use the fixed
starter-classifier training pool (2,160 MRI or 9,999 PathMNIST examples).
ADC-GAN controls sample from the existing labelled generated pool; its
manifest hash must match. Equal image counts, no relabelling, no validation
selection. Full linear probes and scratch CNNs report the same four metrics
and confusion matrices on real validation. Both evaluators use 3,000 updates
and seed 717. Linear probes train on cached unaugmented frozen features;
scratch CNN uses unchanged starter code and its augmentation. The scratch
bridge uses the existing synthetic-dir interface for every small subset,
including the real subset; interpret the pool field, not its mode field,
as the actual data source. Smoke runs are debug-only: 2 LGM steps, 5 evaluator
steps, a tiny balanced validation subset for linear probing, full validation
for scratch CNN. Do not enter smoke numbers in the research ledger.

| Dataset | IPC | Distilled images | Random real | ADC-GAN |
|---|---:|---:|---:|---:|
| figshare | 10 | 30 | 30 | 30 |
| figshare | 50 | 150 | 150 | 150 |
| pathmnist | 10 | 90 | 90 | 90 |
| pathmnist | 50 | 450 | 450 | 450 |

## GitHub Actions
Use the manually dispatched Medical LGM experiments workflow on main.
A Windows self-hosted runner with medical-gpu label must be listening.
The workflow shares the GPU concurrency group with the readiness check.
It clones the existing adcgan Conda environment to lgm-medical if absent;
it never installs packages into adcgan. Start with figshare / 10 / smoke,
review the logs and local images, then select full. Keep the laptop awake
and do not launch another local GPU job at the same time. Repeat for the
other dataset/IPC combinations, checking each result. Full training time
and VRAM fit require measurement on the actual laptop. Checkpoints are
saved every 250 distillation steps; automatic resume is not implemented.
Each run uses a fresh directory under the original local results folder.

## Local commands (Anaconda Prompt, from the GitHub clone)
    git pull --ff-only origin main
    conda create -n lgm-medical --clone adcgan -y
    conda activate lgm-medical
    python scripts/run_lgm_medical.py --self-test
    python scripts/run_lgm_medical.py --root "D:\Projects\IIT KGP\medical_image_synthesis" --dataset figshare --ipc 10 --stage smoke --output "D:\Projects\IIT KGP\medical_image_synthesis\results\lgm_mri10_smoke_local"

Skip the Conda create command if lgm-medical already exists.
For a full run select --stage full and a new output directory.

## Evidence and results
The workflow publishes only summary CSV/JSON and scalar loss history as
private Actions artifacts; all images, predictions and checkpoints stay
local. Per-class recall, confusion matrices, exact commands, settings,
versions, pool arrays and grids are in the local output directory.
Results are not automatically appended to the master ledger; validate
the full runs before recording them. No result is claimed until execution.
This is a single-backbone, single-seed adaptation baseline, not a replication
of the paper's cross-backbone/multi-seed benchmarks. Medical foundation
models, latent diffusion and DMGD remain separate experiments.
