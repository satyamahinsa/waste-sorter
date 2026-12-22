"""Runs the three notebooks top to bottom on small generated data (R11). Slow: about 10 to 15 minutes on a CPU.

The notebooks read their folders from WASTE_* environment variables, so nothing is written to the project.
Notebook 01 gets a fake dataset with planted problems; notebooks 02 and 04 run in quick-test mode on fake images
named after the real split files, because notebook 02 refuses splits whose fingerprints differ.
"""
import colorsys
import json
import os
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient
from PIL import Image

from qa_common import CLASSES, ROOT, read_json

NOTEBOOKS = ROOT / "notebooks"


def run_notebook(name: str, env: dict[str, str]) -> None:
    """Execute a copy of a notebook with extra environment variables. Raises on the first failing cell."""
    # The python3 kernel starts whatever "python" is first on PATH; make that this interpreter.
    env = {**env, "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}
    previous = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    try:
        notebook = nbformat.read(NOTEBOOKS / name, as_version=4)
        NotebookClient(notebook, timeout=1800, kernel_name="python3").execute()
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def save_colored(path: Path, hue: float, noise: float, rng: np.random.Generator) -> None:
    """A small JPEG in one hue with noise, at a random size, like a cheap stand-in for a photo."""
    path.parent.mkdir(parents=True, exist_ok=True)
    color = np.array(colorsys.hsv_to_rgb(hue, 0.8, 0.8)) * 255
    pixels = np.clip(color + rng.normal(0, noise, (8, 10, 3)), 0, 255).astype("uint8")
    size = (int(rng.integers(90, 300)), int(rng.integers(90, 300)))
    Image.fromarray(pixels).resize(size, Image.BICUBIC).save(path, quality=90)


class Notebooks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = Path(tempfile.mkdtemp(prefix="waste_qa_"))
        cls.failures = {}
        cls.refusal = "notebook 02 did not finish"
        cls.out = {n: cls.work / f"out{n}" for n in ("01", "02", "04")}
        cls.run_01()
        cls.run_02_and_04()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.work, ignore_errors=True)

    # ---------- notebook 01: a fake dataset of 100 images per class with known problems
    @classmethod
    def run_01(cls):
        rng = np.random.default_rng(7)
        original = cls.work / "in01" / "datasets" / "garbage" / "original"
        for label in CLASSES:
            for k in range(1, 101):
                pixels = rng.integers(0, 256, (7, 7, 3), dtype=np.uint8)
                size = (int(rng.integers(120, 300)), int(rng.integers(120, 300)))
                path = original / label / f"{label}_{k}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(pixels).resize(size, Image.BICUBIC).save(path, quality=90)
        broken = original / "glass" / "glass_10.jpg"
        broken.write_bytes(broken.read_bytes()[:600])  # cut off mid-file
        (original / "metal" / "metal_5.jpg").write_bytes(b"not an image")
        shutil.copy(original / "paper" / "paper_1.jpg", original / "paper" / "paper_2.jpg")  # same label copy
        shutil.copy(original / "trash" / "trash_1.jpg", original / "plastic" / "plastic_1.jpg")  # label conflict
        with Image.open(original / "cardboard" / "cardboard_5.jpg") as image:  # near-duplicate: smaller, recompressed
            image.resize((image.width * 9 // 10, image.height * 9 // 10)).save(
                original / "cardboard" / "cardboard_6.jpg", quality=70)
        try:
            run_notebook("01_explore_and_split.ipynb",
                         {"WASTE_INPUT_ROOT": str(cls.work / "in01"), "WASTE_OUTPUT_DIR": str(cls.out["01"])})
        except Exception as error:  # reported by the test methods
            cls.failures["01"] = error

    # ---------- notebooks 02 and 04: quick test on fake images named after the real splits
    @classmethod
    def run_02_and_04(cls):
        root = cls.work / "in"
        original = root / "datasets" / "garbage" / "original"
        rng = np.random.default_rng(0)
        for name in ("train", "val"):
            table = pd.read_csv(ROOT / "splits" / f"{name}.csv").groupby("label").head(12)
            for path, label_id in zip(table["path"], table["label_id"]):
                save_colored(original / path, label_id / 10, 40, rng)
        shutil.copytree(ROOT / "splits", root / "datasets" / "stage1" / "splits")
        try:
            run_notebook("02_train_compare.ipynb", {"WASTE_QUICK_TEST": "1", "WASTE_INPUT_ROOT": str(root),
                                                    "WASTE_OUTPUT_DIR": str(cls.out["02"])})
        except Exception as error:
            cls.failures["02"] = error
            return

        rng = np.random.default_rng(1)
        test = pd.read_csv(ROOT / "splits" / "test.csv").groupby("label").head(12)
        for path, label_id in zip(test["path"], test["label_id"]):
            save_colored(original / path, label_id / 10, 40, rng)
        outside = cls.work / "outside"
        for thing in ("dog", "church"):
            for k in range(10):
                save_colored(outside / thing / f"{k}.jpg", rng.random(), 120, rng)
        training = root / "notebooks" / "training"
        shutil.copytree(cls.out["02"], training, ignore=shutil.ignore_patterns("*.zip"))
        env = {"WASTE_QUICK_TEST": "1", "WASTE_INPUT_ROOT": str(root), "WASTE_OUTSIDE_DIR": str(outside)}
        # On random images the quick decision can go either way, so both branches are set here, in the copy only:
        # first notebook 04 must refuse when distillation is asked for, then it must export when it is not.
        cls.set_distillation(training, True)
        try:
            run_notebook("04_evaluate_export.ipynb", {**env, "WASTE_OUTPUT_DIR": str(cls.work / "refused")})
            cls.refusal = None
        except Exception as error:
            cls.refusal = error
        cls.set_distillation(training, False)
        try:
            run_notebook("04_evaluate_export.ipynb", {**env, "WASTE_OUTPUT_DIR": str(cls.out["04"])})
        except Exception as error:
            cls.failures["04"] = error

    @staticmethod
    def set_distillation(training: Path, needed: bool) -> None:
        """Set the decision's distillation flag in the copied notebook 02 report, with the choice notebook 02 would make."""
        report_file = training / "results" / "02_training" / "report.json"
        report = json.loads(report_file.read_text(encoding="utf-8"))
        decision = report["decision"]
        decision["distillation_needed"] = needed
        if needed:
            decision["choice"] = decision["best_run_of_choice"] = None
        else:  # the 1-point rule of notebook 02, then that model's best run
            experiments = pd.read_csv(training / "results" / "experiments.csv")
            choice = "mobilenetv3_large" if decision["efficientnet_minus_mobilenet"] <= 1.0 else "efficientnet_b0"
            runs = experiments[experiments["model"] == choice]
            decision["choice"], decision["best_run_of_choice"] = choice, runs.loc[runs["val_macro_f1"].idxmax(), "run"]
        report_file.write_text(json.dumps(report), encoding="utf-8")

    def assertRan(self, notebook: str):
        if notebook in self.failures:
            self.fail(f"notebook {notebook} stopped: {str(self.failures[notebook])[-1500:]}")

    def test_t33_notebook_01_runs_and_finds_the_planted_problems(self):
        """Notebook 01 runs top to bottom, drops the broken files and copies, and passes its own split checks."""
        self.assertRan("01")
        excluded = pd.read_csv(self.out["01"] / "results" / "01_data" / "excluded.csv")
        reasons = excluded.groupby("reason")["path"].apply(sorted).to_dict()
        self.assertEqual(reasons, {
            "corrupt": ["glass/glass_10.jpg", "metal/metal_5.jpg"],
            "identical_copy": ["paper/paper_2.jpg"],
            "identical_pixels_different_label": ["plastic/plastic_1.jpg", "trash/trash_1.jpg"],
        })
        splits = pd.concat([pd.read_csv(self.out["01"] / "splits" / f"{n}.csv").assign(split=n)
                            for n in ("train", "val", "test")])
        self.assertEqual(len(splits), 1000 - 5)
        pair = splits[splits["path"].isin(["cardboard/cardboard_5.jpg", "cardboard/cardboard_6.jpg"])]
        self.assertEqual(len(pair), 2)
        self.assertEqual(pair["group_id"].nunique(), 1, "the near-duplicate pair was not grouped")
        self.assertEqual(pair["split"].nunique(), 1, "the near-duplicate pair was split up")
        self.assertTrue((self.out["01"] / "stage1_outputs.zip").exists())

    def test_t34_notebook_02_trains_compares_and_decides(self):
        """Notebook 02 runs all quick-test runs, writes the comparison, and records a decision."""
        self.assertRan("02")
        report = read_json(self.out["02"] / "results" / "02_training" / "report.json")
        self.assertTrue(report["all_runs_finished"])
        self.assertIsNotNone(report["decision"])
        experiments = pd.read_csv(self.out["02"] / "results" / "experiments.csv")
        self.assertEqual(sorted(experiments["run"]), sorted(
            ["mobilenetv3_large_seed42", "mobilenetv3_large_seed43", "efficientnet_b0_seed42",
             "efficientnet_b0_seed43", "convnext_tiny_seed42"]))
        self.assertTrue((self.out["02"] / "stage2_outputs.zip").exists())

    def test_t35_notebook_04_exports_files_the_website_can_read(self):
        """Notebook 04 runs, its ONNX check passes, and it writes the three website files and the parity set."""
        self.assertRan("04")
        model = self.out["04"] / "model"
        metadata, evaluation = read_json(model / "model-metadata.json"), read_json(model / "evaluation.json")
        self.assertEqual(metadata["labels"], CLASSES)
        self.assertTrue(0 < metadata["threshold"] < 1)
        self.assertEqual(sum(c["photos"] for c in evaluation["per_class"]), evaluation["photos"])
        self.assertTrue((model / "model.onnx").exists())
        with zipfile.ZipFile(self.out["04"] / "stage4_outputs.zip") as bundle:
            names = bundle.namelist()
        self.assertIn("parity/expected.json", names)
        self.assertIn("model/model-metadata.json", names)

    def test_t56_notebook_04_refuses_when_distillation_is_needed(self):
        """The decision rule comes first: notebook 04 must stop if notebook 02 asks for distillation."""
        self.assertRan("02")
        self.assertIsNotNone(self.refusal, "notebook 04 exported a model although distillation was asked for")
        self.assertIn("asks for distillation first", str(self.refusal))


if __name__ == "__main__":
    unittest.main()
