from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "research_evidence.zip"

INCLUDE_DIRS = [
    "results",
    "scripts",
    "metadata",
    "templates",
    "generated",
    "external/StudioGAN/src/configs/MRI"
]

INCLUDE_FILES = [
    "external/StudioGAN/src/loader.py",
    "external/StudioGAN/src/worker.py",
    "external/StudioGAN/src/data_util.py",
    "external/StudioGAN/src/models/big_resnet.py",
    "external/StudioGAN/src/utils/ckpt.py",
    "external/StudioGAN/src/utils/ops.py",
    "external/StudioGAN/src/utils/sample.py",
    "external/StudioGAN/src/config.py",
    "studiogan_commit.txt",
    "studiogan_compatibility.patch",
    "environment_check.txt",
    "requirements.txt",
    "DATA_SOURCES.txt",
    "START_HERE.txt",
    "GENERATED_IMAGES.txt",
    "ADC_GAN_NEXT.txt",
    "METHODS_AND_LINKS.txt",
    "SHA256SUMS.txt",
    "Todo.docx"
]

ALLOWED_EXTENSIONS = {
    ".json",
    ".csv",
    ".txt",
    ".log",
    ".yaml",
    ".yml",
    ".py",
    ".png",
    ".jpg",
    ".jpeg",
    ".npz",
    ".patch",
    ".md",
    ".docx"
}

EXCLUDED_FOLDERS = {
    "wandb",
    "__pycache__",
    ".git",
    "checkpoints",
    "samples",
    "moments"
}

MAX_FILE_SIZE = 20 * 1024 * 1024

files = set()

for directory in INCLUDE_DIRS:

    folder = ROOT / directory

    if not folder.exists():
        continue

    for file in folder.rglob("*"):

        if not file.is_file():
            continue

        relative = file.relative_to(ROOT)

        if any(
            part in EXCLUDED_FOLDERS
            for part in relative.parts
        ):
            continue

        if file.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue

        if file.stat().st_size > MAX_FILE_SIZE:
            print("Skipped large file:", relative)
            continue

        files.add(file)

for filename in INCLUDE_FILES:

    file = ROOT / filename

    if file.is_file():
        files.add(file)

# Include additional root-level documentation.
for file in ROOT.iterdir():

    if file.is_file() and file.suffix.lower() in {
        ".txt", ".md", ".patch", ".docx"
    }:
        files.add(file)

with zipfile.ZipFile(
    OUTPUT,
    "w",
    compression=zipfile.ZIP_DEFLATED,
    compresslevel=6
) as archive:

    for file in sorted(files):

        relative = file.relative_to(ROOT)

        archive.write(file, relative)

        print("Added:", relative)

print("\nPackaging completed.")
print("Total files:", len(files))
print("ZIP location:", OUTPUT)
print(
    "ZIP size:",
    round(OUTPUT.stat().st_size / 1024**2, 2),
    "MB"
)