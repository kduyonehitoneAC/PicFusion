"""Resize input images without writing into the source directory."""
import argparse
from pathlib import Path

from PIL import Image, ImageOps
from tqdm import tqdm

ORIGINAL_IMAGE_DIR = "./raw"
PROCESSED_IMAGE_DIR = "./train_data"
TARGET_WIDTH, TARGET_HEIGHT = 600, 360


def image_inputs(input_dir, output_dir):
    source, target = Path(input_dir), Path(output_dir)
    if source.resolve() == target.resolve():
        raise ValueError("Use different input and output directories")
    if not source.is_dir():
        raise ValueError(f"Missing input directory: {source}")
    paths = sorted(p for p in source.iterdir()
                   if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise ValueError(f"No JPG or PNG images in {source}")
    target.mkdir(parents=True, exist_ok=True)
    return paths


def preprocess_and_save_images(input_dir, output_dir, size):
    paths = image_inputs(input_dir, output_dir)
    for path in tqdm(paths, desc="Resizing"):
        with Image.open(path) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            resized = rgb.resize(size, Image.Resampling.LANCZOS)
            name = path.name if path.suffix in (".jpg", ".png") else path.name + ".png"
            resized.save(Path(output_dir) / name)
    return len(paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=ORIGINAL_IMAGE_DIR)
    parser.add_argument("--output", default=PROCESSED_IMAGE_DIR)
    args = parser.parse_args()
    try:
        preprocess_and_save_images(args.input, args.output, (TARGET_WIDTH, TARGET_HEIGHT))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
