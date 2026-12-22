"""QA of the dataset split and the parity photos (requirements R1 to R3)."""
import hashlib
import json
import re
import unittest

import pandas as pd
from PIL import Image

from qa_common import CLASSES, ROOT, SPLITS, claude_md, read_json, split

# Image counts per class from the Kaggle file list, as stated in CLAUDE.md section 3.
DATASET_COUNTS = {"battery": 756, "biological": 699, "cardboard": 1411, "clothes": 1892, "glass": 1736,
                  "metal": 930, "paper": 1336, "plastic": 1597, "shoes": 1449, "trash": 453}
SPLIT_COUNTS = {"train": 8578, "val": 1840, "test": 1841}  # CLAUDE.md section 3, "Data Split"


class Splits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = {name: split(name) for name in SPLITS}

    def test_t01_split_sizes_match_documentation(self):
        """The three splits hold 8578, 1840 and 1841 images, 12259 in all, as CLAUDE.md promises."""
        sizes = {name: len(table) for name, table in self.tables.items()}
        self.assertEqual(sizes, SPLIT_COUNTS)
        self.assertEqual(sum(sizes.values()), 12259)

    def test_t02_every_dataset_image_is_used_once(self):
        """Per class, the splits together hold every image of the dataset: nothing lost, nothing added."""
        everything = pd.concat(self.tables.values(), ignore_index=True)
        self.assertEqual(everything["label"].value_counts().to_dict(), DATASET_COUNTS)
        self.assertTrue(everything["path"].is_unique, "an image is in two splits")

    def test_t03_no_group_crosses_splits(self):
        """Near-duplicate groups stay in one split, otherwise copies leak from train into test."""
        seen = {}
        for name, table in self.tables.items():
            for group in set(table["group_id"]):
                self.assertNotIn(group, seen, f"group {group} is in {seen.get(group)} and {name}")
                seen[group] = name

    def test_t04_class_shares_are_stratified(self):
        """Every class is split close to 70/15/15 (within 3 points), so no split misses a class."""
        target = {"train": 0.70, "val": 0.15, "test": 0.15}
        for label in CLASSES:
            counts = {name: int((t["label"] == label).sum()) for name, t in self.tables.items()}
            total = sum(counts.values())
            for name, share in target.items():
                self.assertLessEqual(abs(counts[name] / total - share), 0.03, f"{label} in {name}: {counts}")

    def test_t05_labels_ids_and_folders_agree(self):
        """label_id is the alphabetical index of the label and the path starts with that class folder."""
        for name, table in self.tables.items():
            for path, label, label_id in table[["path", "label", "label_id"]].itertuples(index=False):
                self.assertEqual(CLASSES[label_id], label, f"{name}: {path}")
                self.assertTrue(path.startswith(f"{label}/"), f"{name}: {path}")
                self.assertNotRegex(path, r"standardized", "only the 'original' folder may be used")

    def test_t06_split_fingerprints_match_training(self):
        """The split files are byte for byte the ones notebook 02 was trained on (SPLIT_SHA256)."""
        notebook = json.loads((ROOT / "notebooks" / "02_train_compare.ipynb").read_text(encoding="utf-8"))
        source = "".join("".join(c["source"]) for c in notebook["cells"])
        expected = dict(re.findall(r'"(\w+\.csv)": "([0-9a-f]{64})"', source))
        actual = {f"{n}.csv": hashlib.sha256((ROOT / "splits" / f"{n}.csv").read_bytes()).hexdigest() for n in SPLITS}
        self.assertEqual(actual, expected)
        self.assertEqual(read_json(ROOT / "results" / "01_data" / "report.json")["split_sha256"], expected)

    def test_t07_trash_test_count_matches_documentation(self):
        """CLAUDE.md warns that trash has only 69 test images; check the number it bases that on."""
        self.assertEqual(int((self.tables["test"]["label"] == "trash").sum()), 69)
        self.assertIn("only 69 `trash` images", claude_md())

    def test_t08_excluded_list_matches_report(self):
        """excluded.csv and the stage 1 report agree that no image was dropped."""
        lines = (ROOT / "results" / "01_data" / "excluded.csv").read_text(encoding="utf-8").strip().splitlines()
        report = read_json(ROOT / "results" / "01_data" / "report.json")
        self.assertEqual(len(lines) - 1, sum(report["excluded"].values()))
        self.assertEqual(report["images_kept"], 12259)


class ParityPhotos(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = ROOT / "parity"
        if not (folder / "expected.json").exists():
            raise unittest.SkipTest("parity/ is missing (it comes from stage4_outputs.zip)")
        cls.expected = read_json(folder / "expected.json")

    def test_t09_parity_photos_come_from_validation_only(self):
        """The 200 parity photos must be validation photos; test photos here would leak the test set."""
        val, test, train = (set(split(n)["path"]) for n in ("val", "test", "train"))
        paths = [e["path"] for e in self.expected]
        self.assertEqual(len(paths), 200)
        self.assertEqual(len(set(paths)), 200)
        self.assertTrue(set(paths) <= val)
        self.assertFalse(set(paths) & (test | train))

    def test_t10_parity_set_is_balanced_and_readable(self):
        """20 photos per class, each a readable image whose label matches the split file."""
        val = split("val").set_index("path")["label"]
        per_class = {}
        for e in self.expected:
            self.assertEqual(val[e["path"]], e["label"])
            self.assertEqual(len(e["logits"]), 10)
            with Image.open(ROOT / "parity" / "images" / e["path"]) as image:
                image.verify()
            per_class[e["label"]] = per_class.get(e["label"], 0) + 1
        self.assertEqual(per_class, {label: 20 for label in CLASSES})


class Repository(unittest.TestCase):
    def test_t11_project_root_is_found(self):
        """Smoke: the QA tests find the project files they read."""
        for path in ("CLAUDE.md", "splits/train.csv", "model/model-metadata.json", "model/model.onnx"):
            self.assertTrue((ROOT / path).exists(), path)


if __name__ == "__main__":
    unittest.main()
