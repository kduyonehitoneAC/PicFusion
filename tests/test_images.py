import random
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from process_img import preprocess_and_save_images
from shuffe import create_shuffled_versions


class ImageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "raw"
        self.source.mkdir()
        self.path = self.source / "sample.png"
        image = Image.new("RGB", (100, 60))
        for i in range(15):
            x, y = i % 5 * 20, i // 5 * 20
            image.paste((i * 16, 20, 80), (x, y, x + 20, y + 20))
        image.save(self.path)

    def test_resize_preserves_source(self):
        before = self.path.read_bytes()
        target = self.root / "train"
        preprocess_and_save_images(self.source, target, (600, 360))
        self.assertEqual(before, self.path.read_bytes())
        with Image.open(target / self.path.name) as image:
            self.assertEqual(image.size, (600, 360))

    def test_in_place_writes_rejected(self):
        with self.assertRaises(ValueError):
            preprocess_and_save_images(self.source, self.source, (600, 360))
        with self.assertRaises(ValueError):
            create_shuffled_versions(self.path, output_dir=self.source)

    def test_seed_replays_all_variants(self):
        batches = []
        for name in ("a", "b"):
            target = self.root / name
            create_shuffled_versions(self.path, 2, output_dir=target, rng=random.Random(42))
            batches.append({p.name: p.read_bytes() for p in target.iterdir()})
        self.assertEqual(batches[0], batches[1])
        self.assertEqual(len(set(batches[0].values())), 3)

    def test_invalid_grid(self):
        Image.new("RGB", (101, 60)).save(self.path)
        with self.assertRaises(ValueError):
            create_shuffled_versions(self.path, output_dir=self.root / "out")
