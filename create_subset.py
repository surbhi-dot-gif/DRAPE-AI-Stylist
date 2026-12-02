
from pathlib import Path
import pandas as pd
import zipfile

PROJECT_DIR = Path(__file__).resolve().parent

IMAGE_ZIP = PROJECT_DIR / "img.zip"
METADATA_FILE = PROJECT_DIR / "processed" / "image_metadata.csv"
OUTPUT_ZIP = PROJECT_DIR / "images_subset.zip"

metadata = pd.read_csv(METADATA_FILE)
image_paths = metadata["image_path"].dropna().unique().tolist()

print(f"Images required: {len(image_paths)}")

missing = []

with zipfile.ZipFile(IMAGE_ZIP, "r") as source:
    with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_STORED) as target:

        available = set(source.namelist())

        for i, image_path in enumerate(image_paths, 1):
            if image_path not in available:
                missing.append(image_path)
                continue

            target.writestr(image_path, source.read(image_path))

            if i % 200 == 0:
                print(f"Processed {i}/{len(image_paths)}")

print("\nSubset creation completed!")
print("Images added:", len(image_paths) - len(missing))
print("Missing images:", len(missing))
print("Output:", OUTPUT_ZIP)
print("Size (MB):", round(OUTPUT_ZIP.stat().st_size / (1024 * 1024), 2))