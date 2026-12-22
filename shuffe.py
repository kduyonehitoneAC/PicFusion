"""Create reproducible puzzle variants from a directory of images."""
import argparse
import random
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from process_img import image_inputs

INPUT_DIR, OUTPUT_DIR = "./train_data", "./shuffled"
ROWS, COLS = 3, 5
NUM_SHUFFLES = 10


def create_shuffled_versions(image_path, num_versions=NUM_SHUFFLES, *, output_dir=None, rng=None):
    path = Path(image_path)
    target = Path(output_dir or OUTPUT_DIR)
    if target.resolve() == path.parent.resolve() or num_versions < 1:
        raise ValueError("Use a separate output directory and a positive count")
    with Image.open(path) as source:
        image = source.convert("RGB")
    if image.width % COLS or image.height % ROWS:
        raise ValueError(f"{path}: resize first (width divisible by 5, height by 3)")
    w, h = image.width // COLS, image.height // ROWS
    positions = [(c * w, r * h) for r in range(ROWS) for c in range(COLS)]
    pieces = [image.crop((x, y, x + w, y + h)) for x, y in positions]
    target.mkdir(parents=True, exist_ok=True)
    image.save(target / f"{path.stem}_original.jpg")
    generator = rng or random.Random()
    for i in range(1, num_versions + 1):
        generator.shuffle(pieces)
        result = Image.new("RGB", image.size)
        for piece, pos in zip(pieces, positions):
            result.paste(piece, pos)
        result.save(target / f"{path.stem}_shuffle_{i:04d}.jpg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=INPUT_DIR)
    parser.add_argument("--output", default=OUTPUT_DIR)
    parser.add_argument("--count", type=int, default=NUM_SHUFFLES)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    try:
        paths = image_inputs(args.input, args.output)
        if len({p.stem.casefold() for p in paths}) != len(paths):
            raise ValueError("Give images distinct stems to avoid output collisions")
        for path in tqdm(paths, desc="Shuffling"):
            create_shuffled_versions(path, args.count, output_dir=args.output, rng=rng)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
