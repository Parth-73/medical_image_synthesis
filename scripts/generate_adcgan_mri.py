import sys
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# ============================================================
# 1. Paths and experiment configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
STUDIOGAN = ROOT / "external" / "StudioGAN"

sys.path.insert(0, str(STUDIOGAN / "src"))

from config import Configurations
from models.big_resnet import Generator
from utils.ops import quantize_images

CONFIG = (
    STUDIOGAN / "src/configs/MRI/ADC-GAN-128-full.yaml"
)

RESULTS = ROOT / "results/adcgan_mri_200kimg_seed17"

CHECKPOINT = next(
    RESULTS.rglob(
        "model=G_ema-current-weights-step=12500.pth"
    )
)

OUTPUT = ROOT / "generated/adcgan_figshare_seed17"

SEED = 40717
BATCH_SIZE = 8
IMAGES_PER_CLASS = 720

CLASS_NAMES = [
    "meningioma",
    "glioma",
    "pituitary"
]

MANIFEST_HASH = (
    "2170ed08326edb48f436489170e0e63496"
    "d0033d20dc564eab2c992a117b091a"
)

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

# ============================================================
# 3. Reconstruct original generator
# ============================================================

cfg = Configurations(str(CONFIG))

MODEL = cfg.MODEL
DATA = cfg.DATA

assert DATA.img_size == 128
assert DATA.num_classes == 3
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

generator.load_state_dict(state_dict, strict=True)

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

        print(f"\nGenerating class {class_id}: {class_name}")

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

            # Original StudioGAN quantization
            pixels = quantize_images(generated)

            assert pixels.shape == (n, 3, 128, 128)

            # NCHW -> NHWC
            pixels = pixels.transpose(0, 2, 3, 1)

            class_images.append(pixels)

            if (start + n) % 120 == 0:
                print(
                    f"  {start+n}/{IMAGES_PER_CLASS}"
                )

        class_images = np.concatenate(
            class_images, axis=0
        )

        all_images.append(class_images)

        all_labels.append(
            np.full(
                IMAGES_PER_CLASS,
                class_id,
                dtype=np.int64
            )
        )

rgb_images = np.concatenate(all_images, axis=0)
labels = np.concatenate(all_labels, axis=0)

assert rgb_images.shape == (2160, 128, 128, 3)
assert labels.shape == (2160,)
assert rgb_images.dtype == np.uint8

# ============================================================
# 6. RGB channel consistency analysis
# ============================================================

rgb_int = rgb_images.astype(np.int16)

rg_difference = np.abs(
    rgb_int[..., 0] - rgb_int[..., 1]
)

rb_difference = np.abs(
    rgb_int[..., 0] - rgb_int[..., 2]
)

gb_difference = np.abs(
    rgb_int[..., 1] - rgb_int[..., 2]
)

channel_stats = {
    "mean_red_green_difference":
        float(rg_difference.mean()),

    "mean_red_blue_difference":
        float(rb_difference.mean()),

    "mean_green_blue_difference":
        float(gb_difference.mean()),

    "max_channel_difference":
        int(max(
            rg_difference.max(),
            rb_difference.max(),
            gb_difference.max()
        )),

    "all_channels_identical":
        bool(
            np.array_equal(
                rgb_images[..., 0],
                rgb_images[..., 1]
            )
            and np.array_equal(
                rgb_images[..., 0],
                rgb_images[..., 2]
            )
        )
}

print("\nRGB channel consistency:")
print(json.dumps(channel_stats, indent=2))

# ============================================================
# 7. Save original generated RGB images and provenance
# ============================================================

OUTPUT.mkdir(parents=True, exist_ok=False)

np.save(OUTPUT / "images_rgb.npy", rgb_images)
np.save(OUTPUT / "labels.npy", labels)

commit = subprocess.check_output(
    ["git", "-C", str(STUDIOGAN), "rev-parse", "HEAD"],
    text=True
).strip()

metadata = {
    "method": "ADC-GAN",
    "method_commit": commit,
    "generation_seed": SEED,
    "gan_training_seed": 17,
    "source_manifest_sha256": MANIFEST_HASH,
    "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
    "checkpoint_step": 12500,
    "checkpoint_type": "EMA",
    "training_budget_kimg": 200,
    "latent_distribution": "gaussian",
    "latent_dimension": MODEL.z_dim,
    "generation_batch_size": BATCH_SIZE,
    "generation_precision": "float32",
    "images_per_class": IMAGES_PER_CLASS,
    "total_images": len(labels),
    "class_names": CLASS_NAMES,
    "channel_consistency": channel_stats
}

# Only automatically save grayscale evaluation images
# if all generated RGB channels are identical.

if channel_stats["all_channels_identical"]:

    images = rgb_images[..., 0:1]

    np.save(OUTPUT / "images.npy", images)

    metadata["channel_conversion"] = (
        "Extracted channel 0 from identical RGB channels"
    )

else:

    metadata["channel_conversion"] = (
        "Pending supervisor approval. "
        "Original RGB images preserved."
    )

with open(OUTPUT / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# ============================================================
# 8. Save class-wise image grids
# ============================================================

for class_id, class_name in enumerate(CLASS_NAMES):

    samples = rgb_images[labels == class_id][:64]

    grid = np.zeros(
        (8 * 128, 8 * 128, 3),
        dtype=np.uint8
    )

    for i, image in enumerate(samples):

        row, col = divmod(i, 8)

        grid[
            row * 128:(row + 1) * 128,
            col * 128:(col + 1) * 128
        ] = image

    Image.fromarray(grid).save(
        OUTPUT / f"{class_name}_grid.png"
    )

# ============================================================
# 9. Final verification
# ============================================================

print("\n" + "=" * 60)
print("GENERATION COMPLETED")
print("=" * 60)

print("RGB image shape:", rgb_images.shape)
print("Label shape:", labels.shape)
print("Image dtype:", rgb_images.dtype)
print("Pixel range:", rgb_images.min(), rgb_images.max())
print("Class counts:", np.bincount(labels))
print("Output directory:", OUTPUT)

if not channel_stats["all_channels_identical"]:

    print(
        "\nNOTICE: RGB channels differ. "
        "Grayscale evaluation conversion requires approval."
    )