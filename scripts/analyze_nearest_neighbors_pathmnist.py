import json
import csv
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

# ============================================================
# Configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

REAL_DIR = ROOT / "exports/pathmnist_full/train"
SYNTHETIC_DIR = ROOT / "generated/adcgan_pathmnist_seed17"
OUTPUT = ROOT / "results/pathmnist_nearest_neighbor_analysis"

CLASS_NAMES = ["adipose", "background", "debris", "lymphocytes", "mucus", "smooth_muscle", "normal_colon_mucosa", "cancer_associated_stroma", "adenocarcinoma_epithelium"]
CLASS_FOLDERS = [f"{i:02d}_{name}" for i, name in enumerate(CLASS_NAMES)]

SEED = 717
BATCH_SIZE = 256
REAL_CHUNK = 2048
GRID_SAMPLES = 10

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if OUTPUT.exists():
    raise FileExistsError(f"Output already exists: {OUTPUT}")

rng = np.random.default_rng(SEED)

print("Device:", DEVICE)

# ============================================================
# 1. Load generated images
# ============================================================

fake_images = np.load(SYNTHETIC_DIR / "images.npy")
fake_labels = np.load(SYNTHETIC_DIR / "labels.npy")

assert fake_images.shape == (9999, 64, 64, 3)
assert fake_images.dtype == np.uint8
assert fake_labels.shape == (9999,)
assert np.array_equal(
    np.bincount(fake_labels),
    [1111] * 9
)



print("Generated images:", fake_images.shape)
print("Generated class counts:", np.bincount(fake_labels))

# ============================================================
# 2. Load real training images only
# ============================================================

real_images = np.empty((89996, 64, 64, 3), dtype=np.uint8)
real_count = 0
real_labels = []
real_paths = []

for class_id, folder in enumerate(CLASS_FOLDERS):

    files = sorted((REAL_DIR / folder).glob("*.png"))

    for file in files:

        with Image.open(file) as image:
            rgb = np.array(image.convert("RGB"))

        assert rgb.shape == (64, 64, 3)
        real_images[real_count] = rgb
        real_count += 1
        real_labels.append(class_id)
        real_paths.append(str(file.relative_to(ROOT)))

assert real_count == 89996, real_count
real_labels = np.array(real_labels, dtype=np.int64)

assert real_images.shape == (89996, 64, 64, 3)

assert len(np.bincount(real_labels)) == 9 and np.all(np.bincount(real_labels) > 0)

print("Real images:", real_images.shape)
print("Real class counts:", np.bincount(real_labels))

# ============================================================
# 3. Prepare pixel vectors
# ============================================================

# Stream real chunks to the GPU; keep only running minima for each query.
# Disable TF32 to reduce ranking error from reduced precision.
if DEVICE.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = False
num_pixels = 64 * 64 * 3
records = []
with torch.inference_mode():
    for start in range(0, len(fake_images), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(fake_images))
        batch = torch.from_numpy(fake_images[start:end]).to(DEVICE, dtype=torch.float32).reshape(end-start, -1) / 255.0
        fake_norm = batch.square().sum(dim=1, keepdim=True)
        requested_labels = torch.from_numpy(fake_labels[start:end]).to(DEVICE)
        nearest_dist = torch.full((end-start,), float("inf"), device=DEVICE)
        same_dist = nearest_dist.clone()
        nearest_idx = torch.zeros(end-start, dtype=torch.long, device=DEVICE)
        same_idx = nearest_idx.clone()
        for rstart in range(0, len(real_images), REAL_CHUNK):
            rend = min(rstart + REAL_CHUNK, len(real_images))
            real = torch.from_numpy(real_images[rstart:rend]).to(DEVICE, dtype=torch.float32).reshape(rend-rstart, -1) / 255.0
            distances = (fake_norm + real.square().sum(dim=1)[None, :] - 2 * (batch @ real.T)).clamp_min(0) / num_pixels
            d, idx = distances.min(dim=1)
            better = d < nearest_dist
            nearest_idx = torch.where(better, idx + rstart, nearest_idx)
            nearest_dist = torch.minimum(nearest_dist, d)
            rlabels = torch.from_numpy(real_labels[rstart:rend]).to(DEVICE)
            distances.masked_fill_(requested_labels[:, None] != rlabels[None, :], float("inf"))
            d, idx = distances.min(dim=1)
            better = d < same_dist
            same_idx = torch.where(better, idx + rstart, same_idx)
            same_dist = torch.minimum(same_dist, d)
        nearest_idx = nearest_idx.cpu()
        same_idx = same_idx.cpu()

        for j in range(end - start):

            fake_idx = start + j
            real_idx = int(nearest_idx[j].item())
            same_real_idx = int(same_idx[j].item())

            # Recompute exact selected-pair MSE in float64
            fake = fake_images[fake_idx].astype(np.float64)

            real = real_images[real_idx].astype(np.float64)

            same_real = real_images[
                same_real_idx
            ].astype(np.float64)

            mse = float(
                np.mean(((fake - real) / 255.0) ** 2)
            )

            same_mse = float(
                np.mean(((fake - same_real) / 255.0) ** 2)
            )

            records.append({
                "synthetic_index": fake_idx,
                "requested_class": int(fake_labels[fake_idx]),
                "nearest_real_index": real_idx,
                "nearest_real_class": int(real_labels[real_idx]),
                "nearest_real_path": real_paths[real_idx],
                "nearest_mse": mse,
                "same_class_real_index": same_real_idx,
                "same_class_real_path": real_paths[same_real_idx],
                "same_class_mse": same_mse,
                "class_match": int(
                    fake_labels[fake_idx] == real_labels[real_idx]
                ),
                "exact_pixel_match": int(
                    np.array_equal(
                        fake_images[fake_idx],
                        real_images[real_idx]
                    )
                )
            })

        print(f"Analyzed {end}/{len(fake_images)}")

# ============================================================
# 5. Save detailed results
# ============================================================

OUTPUT.mkdir(parents=True, exist_ok=False)

with open(
    OUTPUT / "nearest_neighbors.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(records[0].keys())
    )

    writer.writeheader()
    writer.writerows(records)

# ============================================================
# 6. Calculate summary statistics
# ============================================================

def summarize(rows):

    mse = np.array([
        row["nearest_mse"] for row in rows
    ])

    same_mse = np.array([
        row["same_class_mse"] for row in rows
    ])

    return {
        "sample_count": len(rows),

        "mean_nearest_mse": float(mse.mean()),

        "median_nearest_mse": float(np.median(mse)),

        "minimum_nearest_mse": float(mse.min()),

        "maximum_nearest_mse": float(mse.max()),

        "std_nearest_mse": float(mse.std()),

        "mean_same_class_mse": float(same_mse.mean()),

        "nearest_neighbor_class_agreement": float(
            np.mean([r["class_match"] for r in rows])
        ),

        "exact_pixel_matches": int(
            sum(r["exact_pixel_match"] for r in rows)
        ),

        "unique_nearest_real_images": len({
            r["nearest_real_index"] for r in rows
        })
    }


summary = {
    "method": "Pixel-space nearest-neighbor MSE",
    "dataset": "pathmnist",
    "real_reference_split": "train",
    "real_count": len(real_images),
    "synthetic_count": len(fake_images),
    "seed": SEED,
    "overall": summarize(records),
    "per_class": {}
}

for class_id, class_name in enumerate(CLASS_NAMES):

    rows = [
        r for r in records
        if r["requested_class"] == class_id
    ]

    summary["per_class"][class_name] = summarize(rows)

with open(OUTPUT / "result.json", "w") as file:

    json.dump(summary, file, indent=2)

# ============================================================
# 7. Class-wise visual comparison
#
# Row 1: Generated RGB
# Row 2: Nearest real training RGB image
# Row 3: Nearest same-class real MRI
# ============================================================

def save_grid(selected, class_name, suffix):

    fig, axes = plt.subplots(
        3,
        len(selected),
        figsize=(2 * len(selected), 6),
        squeeze=False
    )

    for col, row in enumerate(selected):

        f = row["synthetic_index"]
        r = row["nearest_real_index"]
        s = row["same_class_real_index"]

        axes[0, col].imshow(
            fake_images[f],
        )

        axes[0, col].set_title(f"Gen #{f}")

        axes[1, col].imshow(
            real_images[r],
        )

        axes[1, col].set_title(
            CLASS_NAMES[real_labels[r]]
            + f"\nMSE={row['nearest_mse']:.4f}",
            fontsize=8
        )

        axes[2, col].imshow(
            real_images[s],
        )

        axes[2, col].set_title(
            f"MSE={row['same_class_mse']:.4f}",
            fontsize=8
        )

        for ax in axes[:, col]:
            ax.axis("off")

    axes[0, 0].set_ylabel("Generated")
    axes[1, 0].set_ylabel("Nearest real")
    axes[2, 0].set_ylabel("Same-class real")

    fig.suptitle(
        f"{class_name.capitalize()} - {suffix} samples"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"{class_name}_{suffix}_neighbors.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


for class_id, class_name in enumerate(CLASS_NAMES):

    rows = [
        r for r in records
        if r["requested_class"] == class_id
    ]

    # Random samples for representative inspection
    random_indices = rng.choice(
        len(rows),
        GRID_SAMPLES,
        replace=False
    )

    selected_random = [
        rows[i] for i in random_indices
    ]

    save_grid(
        selected_random,
        class_name,
        "random"
    )

    # Closest matches for investigating memorization
    selected_closest = sorted(
        rows,
        key=lambda r: r["nearest_mse"]
    )[:GRID_SAMPLES]

    save_grid(
        selected_closest,
        class_name,
        "closest"
    )

# ============================================================
# 8. Distance distribution plot
# ============================================================

plt.figure(figsize=(9, 5))

for class_id, class_name in enumerate(CLASS_NAMES):

    distances = [
        r["nearest_mse"]
        for r in records
        if r["requested_class"] == class_id
    ]

    plt.hist(
        distances,
        bins=40,
        alpha=0.45,
        label=class_name.capitalize()
    )

plt.xlabel("Nearest-neighbor MSE")
plt.ylabel("Number of generated images")
plt.title("Class-wise nearest training image distances")
plt.legend(fontsize=7)
plt.tight_layout()

plt.savefig(
    OUTPUT / "nearest_neighbor_distribution.png",
    dpi=200
)

plt.close()

# ============================================================
# 9. Final output
# ============================================================

print("\n" + "=" * 60)
print("NEAREST-NEIGHBOR ANALYSIS COMPLETED")
print("=" * 60)

print(json.dumps(summary, indent=2))
print("\nResults saved to:", OUTPUT)