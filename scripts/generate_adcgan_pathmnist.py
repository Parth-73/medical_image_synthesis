import sys
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# ============================================================
# 1. Experiment configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
STUDIOGAN = ROOT / "external" / "StudioGAN"

sys.path.insert(0, str(STUDIOGAN / "src"))

from config import Configurations
from models.big_resnet import Generator
from utils.ops import quantize_images

CONFIG = (
    STUDIOGAN /
    "src/configs/PathMNIST/ADC-GAN-64-full.yaml"
)

RESULTS = ROOT / "results/adcgan_pathmnist_full_seed17"

CHECKPOINT = next(
    RESULTS.rglob(
        "model=G_ema-current-weights-step=31250.pth"
    )
)

OUTPUT = ROOT / "generated/adcgan_pathmnist_seed17"

SEED = 40717
BATCH_SIZE = 8
IMAGES_PER_CLASS = 1111
IMAGE_SIZE = 64
NUM_CLASSES = 9

CLASS_NAMES = [
    "adipose",
    "background",
    "debris",
    "lymphocytes",
    "mucus",
    "smooth_muscle",
    "normal_colon_mucosa",
    "cancer_associated_stroma",
    "adenocarcinoma_epithelium"
]

# Read manifest hash from the completed real classifier
REFERENCE = (
    ROOT /
    "results/path_real_3000_seed717/result.json"
)

with open(REFERENCE) as f:
    reference = json.load(f)

MANIFEST_HASH = reference["manifest_sha256"]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================================
# 2. Reproducibility
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

if OUTPUT.exists():
    raise FileExistsError(
        f"Output folder already exists: {OUTPUT}"
    )

print("Device:", DEVICE)
print("Checkpoint:", CHECKPOINT)
print("Manifest SHA256:", MANIFEST_HASH)

# ============================================================
# 3. Reconstruct original generator
# ============================================================

cfg = Configurations(str(CONFIG))

MODEL = cfg.MODEL
DATA = cfg.DATA

assert DATA.img_size == IMAGE_SIZE
assert DATA.num_classes == NUM_CLASSES
assert MODEL.z_prior == "gaussian"
assert MODEL.aux_cls_type == "ADC"

generator = Generator(
    z_dim=MODEL.z_dim,
    g_shared_dim=MODEL.g_shared_dim,
    img_size=DATA.img_size,
    g_conv_dim=MODEL.g_conv_dim,
    apply_attn=MODEL.apply_attn,
    attn_g_loc=MODEL.attn_g_loc,
    g_cond_mtd=MODEL.g_cond_mtd,
    num_classes=DATA.num_classes,
    g_init=MODEL.g_init,
    g_depth=MODEL.g_depth,
    mixed_precision=False,
    MODULES=cfg.MODULES,
    MODEL=MODEL
)

# ============================================================
# 4. Load trained EMA weights
# ============================================================

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=True
)

state_dict = {
    k.removeprefix("module."): v
    for k, v in checkpoint["state_dict"].items()
}

generator.load_state_dict(
    state_dict,
    strict=True
)

generator = generator.to(DEVICE)
generator.eval()
generator.requires_grad_(False)

print("EMA generator loaded successfully.")

# ============================================================
# 5. Balanced class-conditional generation
# ============================================================

all_images = []
all_labels = []

with torch.inference_mode():

    for class_id, class_name in enumerate(CLASS_NAMES):

        class_images = []

        print(
            f"\nGenerating class {class_id}: "
            f"{class_name}"
        )

        for start in range(
            0, IMAGES_PER_CLASS, BATCH_SIZE
        ):

            n = min(
                BATCH_SIZE,
                IMAGES_PER_CLASS - start
            )

            z = torch.randn(
                n, MODEL.z_dim, device=DEVICE
            )

            labels = torch.full(
                (n,),
                class_id,
                dtype=torch.long,
                device=DEVICE
            )

            generated = generator(
                z, labels, eval=True
            )

            if not torch.isfinite(generated).all():
                raise RuntimeError(
                    "Non-finite generated pixels detected"
                )

            pixels = quantize_images(generated)

            assert pixels.shape == (
                n, 3, IMAGE_SIZE, IMAGE_SIZE
            )

            # NCHW -> NHWC
            pixels = pixels.transpose(0, 2, 3, 1)

            class_images.append(pixels)

            if (
                (start + n) % 200 == 0
                or start + n == IMAGES_PER_CLASS
            ):
                print(
                    f"  {start+n}/{IMAGES_PER_CLASS}"
                )

        class_images = np.concatenate(
            class_images,
            axis=0
        )

        all_images.append(class_images)

        all_labels.append(
            np.full(
                IMAGES_PER_CLASS,
                class_id,
                dtype=np.int64
            )
        )

images = np.concatenate(all_images, axis=0)
labels = np.concatenate(all_labels, axis=0)

# ============================================================
# 6. Dataset validation
# ============================================================

TOTAL_IMAGES = NUM_CLASSES * IMAGES_PER_CLASS

assert images.shape == (
    TOTAL_IMAGES, IMAGE_SIZE, IMAGE_SIZE, 3
)

assert labels.shape == (TOTAL_IMAGES,)
assert images.dtype == np.uint8
assert labels.dtype == np.int64

assert np.all(
    np.bincount(labels, minlength=NUM_CLASSES)
    == IMAGES_PER_CLASS
)

# ============================================================
# 7. Save images, labels and metadata
# ============================================================

OUTPUT.mkdir(parents=True, exist_ok=False)

np.save(OUTPUT / "images.npy", images)
np.save(OUTPUT / "labels.npy", labels)

commit = subprocess.check_output(
    [
        "git", "-C", str(STUDIOGAN),
        "rev-parse", "HEAD"
    ],
    text=True
).strip()

metadata = {
    "method": "ADC-GAN",
    "dataset": "pathmnist",
    "method_commit": commit,
    "generation_seed": SEED,
    "gan_training_seed": 17,
    "source_manifest_sha256": MANIFEST_HASH,
    "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
    "checkpoint_step": 31250,
    "checkpoint_type": "EMA",
    "training_budget_kimg": 1000,
    "latent_distribution": "gaussian",
    "latent_dimension": MODEL.z_dim,
    "generation_batch_size": BATCH_SIZE,
    "generation_precision": "float32",
    "images_per_class": IMAGES_PER_CLASS,
    "total_images": TOTAL_IMAGES,
    "class_names": CLASS_NAMES,
    "image_size": IMAGE_SIZE,
    "channels": 3,
    "channel_conversion": "None. Original RGB preserved."
}

with open(OUTPUT / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# ============================================================
# 8. Save class-wise image grids
# ============================================================

for class_id, class_name in enumerate(CLASS_NAMES):

    samples = images[labels == class_id][:64]

    grid = np.zeros(
        (8 * IMAGE_SIZE, 8 * IMAGE_SIZE, 3),
        dtype=np.uint8
    )

    for i, image in enumerate(samples):

        row, col = divmod(i, 8)

        grid[
            row * IMAGE_SIZE:(row + 1) * IMAGE_SIZE,
            col * IMAGE_SIZE:(col + 1) * IMAGE_SIZE
        ] = image

    Image.fromarray(grid).save(
        OUTPUT / f"{class_name}_grid.png"
    )

# ============================================================
# 9. Final verification
# ============================================================

print("\n" + "=" * 60)
print("PATHMNIST GENERATION COMPLETED")
print("=" * 60)

print("Image shape:", images.shape)
print("Label shape:", labels.shape)
print("Image dtype:", images.dtype)
print("Pixel range:", images.min(), images.max())
print("Class counts:", np.bincount(labels))
print("Output directory:", OUTPUT)