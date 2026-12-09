\# Medical Image Synthesis



\## Research Objective



Evaluation of synthetic medical images for downstream

classification using existing generative methods.



\## Datasets



\- Brain MRI: 128 x 128, 3 classes

\- PathMNIST64: 64 x 64 RGB, 9 classes



\## Implemented Methods



\- ADC-GAN (StudioGAN)

\- Real-image classification

\- Synthetic-image classification

\- Mixed-image classification

\- Exposure-control experiments

\- Nearest-neighbor analysis



\## Experimental Results



| Training Method | MRI Balanced Accuracy | PathMNIST Balanced Accuracy |

|---|---:|---:|

| Real Only | 90.33% | 91.91% |

| Synthetic Only | 77.24% | 60.94% |

| Mixed | 85.77% | 88.19% |

| Exposure Control | 84.86% | 88.81% |



\## Research Progress



\- \[x] MRI ADC-GAN implementation

\- \[x] PathMNIST64 ADC-GAN implementation

\- \[x] Classification experiments

\- \[x] Exposure-control analysis

\- \[x] Nearest-neighbor analysis

\- \[x] Experimental reports

\- \[ ] Linear Gradient Matching

\- \[ ] Medical Latent Diffusion

\- \[ ] DMGD



\## Confidentiality



This repository contains ongoing unpublished research.

Do not distribute its contents without authorization.



Raw datasets and trained model checkpoints are stored separately.

