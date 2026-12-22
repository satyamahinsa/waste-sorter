"""QA of the exported model, its metadata, the evaluation numbers, and the model choice (requirements R4 to R8)."""
import hashlib
import statistics
import time
import unittest

import numpy as np
import pandas as pd

from qa_common import CLASSES, ROOT, SITE_MODEL_DIR, claude_md, read_json, split

MB = 1024 * 1024


class ModelFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metadata = read_json(ROOT / "model" / "model-metadata.json")
        cls.evaluation = read_json(ROOT / "model" / "evaluation.json")
        cls.report = read_json(ROOT / "results" / "04_final" / "report.json")

    def test_t12_metadata_holds_the_documented_preprocessing(self):
        """Labels, input size, mean and std must be exactly what training used, or the browser predicts wrong."""
        m = self.metadata
        self.assertEqual(m["labels"], CLASSES)
        self.assertEqual(m["labels"], sorted(m["labels"]))
        self.assertEqual(m["input_size"], 224)
        self.assertEqual(m["mean"], [0.485, 0.456, 0.406])
        self.assertEqual(m["std"], [0.229, 0.224, 0.225])
        self.assertEqual(m["name"], "MobileNetV3-Large")

    def test_t13_calibration_values_are_sane_and_consistent(self):
        """Temperature above 0, threshold between 0 and 1 in whole percents, and both equal to the stage 4 report."""
        m = self.metadata
        self.assertGreater(m["temperature"], 0)
        self.assertTrue(0 < m["threshold"] < 1)
        self.assertAlmostEqual(m["threshold"] * 100, round(m["threshold"] * 100), places=9)
        self.assertEqual((m["temperature"], m["threshold"]), (self.report["temperature"], self.report["threshold"]))
        self.assertLessEqual(self.report["final"]["right_answers_sent_to_unsure"], 0.06,
                             "the threshold rule allows about 5% of right answers in Unsure")

    def test_t14_model_is_fingerprinted_and_the_site_serves_the_same_files(self):
        """The model's SHA-256 matches the metadata, it fits under 25 MiB, and the site has the same three files."""
        model = (ROOT / "model" / "model.onnx").read_bytes()
        self.assertEqual(hashlib.sha256(model).hexdigest(), self.metadata["sha256"])
        self.assertLess(len(model), 25 * MB, "Cloudflare refuses static files over 25 MiB")
        if not SITE_MODEL_DIR.exists():
            self.skipTest("portfolio site not found; set SITE_DIR to compare its copies")
        for name in ("model-metadata.json", "evaluation.json"):
            # Compared as JSON, because git on Windows may check the files out with other line endings.
            self.assertEqual(read_json(ROOT / "model" / name), read_json(SITE_MODEL_DIR / name), name)
        self.assertEqual((SITE_MODEL_DIR / "model.onnx").read_bytes(), model)

    def test_t15_evaluation_matches_the_test_split(self):
        """Per-class photo counts in evaluation.json are the real test split counts, in label order."""
        e, test = self.evaluation, split("test")
        self.assertEqual([c["label"] for c in e["per_class"]], CLASSES)
        self.assertEqual(e["photos"], len(test))
        counts = test["label"].value_counts()
        for c in e["per_class"]:
            self.assertEqual(c["photos"], counts[c["label"]], c["label"])

    def test_t16_evaluation_metrics_are_internally_consistent(self):
        """F1 is the harmonic mean of precision and recall, macro-F1 is their average, accuracy is correct/photos."""
        e = self.evaluation
        for c in e["per_class"]:
            p, r = c["precision"], c["recall"]
            self.assertAlmostEqual(c["f1"], 2 * p * r / (p + r), delta=2e-4, msg=c["label"])
            self.assertNotEqual(c["confused_with"], c["label"])
            self.assertLessEqual(c["confused_photos"], c["photos"])
            # recall = right / photos, so recall * photos must be a whole number
            self.assertAlmostEqual(r * c["photos"], round(r * c["photos"]), delta=0.01, msg=c["label"])
        self.assertAlmostEqual(e["macro_f1"], statistics.mean(c["f1"] for c in e["per_class"]), delta=2e-4)
        right = sum(round(c["recall"] * c["photos"]) for c in e["per_class"])
        self.assertEqual(right, e["correct"])
        self.assertAlmostEqual(self.report["final"]["accuracy"], e["correct"] / e["photos"], places=9)
        self.assertIsNone(e["field"], "no field test was run yet, so the page must not show one")


class Decision(unittest.TestCase):
    """The model choice, recomputed from experiments.csv with the rule in CLAUDE.md section 4."""

    @classmethod
    def setUpClass(cls):
        cls.experiments = pd.read_csv(ROOT / "results" / "experiments.csv")
        cls.decision = read_json(ROOT / "results" / "02_training" / "report.json")["decision"]
        cls.average = (100 * cls.experiments.groupby("model")["val_macro_f1"].mean()).to_dict()

    def test_t17_runs_and_seeds_are_complete(self):
        """MobileNetV3 and EfficientNet-B0 ran with seeds 42, 43 and 44, ConvNeXt-Tiny with seed 42."""
        seeds = self.experiments.groupby("model")["seed"].apply(sorted).to_dict()
        self.assertEqual(seeds, {"mobilenetv3_large": [42, 43, 44], "efficientnet_b0": [42, 43, 44],
                                 "convnext_tiny": [42]})

    def test_t18_decision_rule_is_applied_correctly(self):
        """No distillation (gap under 3 points) and MobileNetV3 chosen (gap at most 1 point), seed 43 being its best."""
        teacher_gap = self.average["convnext_tiny"] - self.average["efficientnet_b0"]
        small_gap = self.average["efficientnet_b0"] - self.average["mobilenetv3_large"]
        self.assertAlmostEqual(teacher_gap, self.decision["convnext_minus_efficientnet"], delta=0.006)
        self.assertAlmostEqual(small_gap, self.decision["efficientnet_minus_mobilenet"], delta=0.006)
        self.assertEqual(self.decision["distillation_needed"], teacher_gap > 3.0)
        self.assertEqual(self.decision["choice"], "mobilenetv3_large" if small_gap <= 1.0 else "efficientnet_b0")
        mobile = self.experiments[self.experiments["model"] == "mobilenetv3_large"]
        self.assertEqual(mobile.loc[mobile["val_macro_f1"].idxmax(), "run"], self.decision["best_run_of_choice"])

    def test_t19_comparison_table_matches_the_runs(self):
        """comparison.csv (shown in CLAUDE.md) is the mean and spread of the runs in experiments.csv."""
        table = pd.read_csv(ROOT / "results" / "02_training" / "comparison.csv").set_index("model")
        titles = {"mobilenetv3_large": "MobileNetV3-Large", "efficientnet_b0": "EfficientNet-B0",
                  "convnext_tiny": "ConvNeXt-Tiny"}
        for key, title in titles.items():
            runs = self.experiments[self.experiments["model"] == key]
            self.assertAlmostEqual(table.loc[title, "macro-F1"], 100 * runs["val_macro_f1"].mean(), delta=0.006)
            if len(runs) > 1:
                self.assertAlmostEqual(table.loc[title, "std"], 100 * runs["val_macro_f1"].std(), delta=0.006)


class Documentation(unittest.TestCase):
    """CLAUDE.md must report the measured numbers, never invented ones (rule in section 13)."""

    @classmethod
    def setUpClass(cls):
        cls.text = claude_md()
        cls.final = read_json(ROOT / "results" / "04_final" / "report.json")["final"]

    def assertWritten(self, number: str):
        self.assertIn(number, self.text, f"CLAUDE.md does not mention {number}")

    def test_t20_validation_and_test_scores_in_docs_match_results(self):
        """Every validation and test macro-F1 in the results table of CLAUDE.md equals the result files."""
        table = pd.read_csv(ROOT / "results" / "04_final" / "test_comparison.csv")
        for row in table.itertuples():
            self.assertWritten(f"{row.val_macro_f1:.2f}%")
            self.assertWritten(f"{row.test_macro_f1:.2f}%")
        onnx = pd.read_csv(ROOT / "results" / "04_final" / "onnx.csv")
        for size in onnx["ONNX size (MB)"]:
            self.assertWritten(f"{size:.1f} MB")

    def test_t21_final_result_numbers_in_docs_match_report(self):
        """Macro-F1, its interval, accuracy, ECE, Unsure shares and the outside-photo share match report.json."""
        f = self.final
        for number in (f"Macro-F1 | {100 * f['macro_f1']:.2f}%",
                       f"{100 * f['macro_f1_95'][0]:.2f}% to {100 * f['macro_f1_95'][1]:.2f}%",
                       f"{100 * f['accuracy']:.2f}% ({f['correct']:,} correct)",
                       f"{f['ece_before']:.3f} and {f['ece_after']:.3f}",
                       f"{100 * f['accuracy_when_sure']:.2f}%",
                       f"{100 * f['right_answers_sent_to_unsure']:.1f}% of the right answers",
                       f"{100 * f['wrong_answers_sent_to_unsure']:.1f}% of the wrong answers",
                       f"{100 * f['outside_photos_sent_to_unsure']:.1f}% of 1,000 Imagenette photos"):
            self.assertWritten(number)


class OnnxModel(unittest.TestCase):
    """The website's model file, run with ONNX Runtime on this machine."""

    @classmethod
    def setUpClass(cls):
        try:
            import onnxruntime as ort
            import torch
            from torchvision.transforms import v2
        except ImportError as error:
            raise unittest.SkipTest(f"needs onnxruntime and torchvision: {error}")
        cls.metadata = read_json(ROOT / "model" / "model-metadata.json")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        cls.session = ort.InferenceSession(str(ROOT / "model" / "model.onnx"), options,
                                           providers=["CPUExecutionProvider"])
        m = cls.metadata
        # The evaluation preprocessing of notebooks 02 and 04, written out again here as the reference.
        cls.transform = v2.Compose([
            v2.Resize(m["input_size"], interpolation=v2.InterpolationMode.BILINEAR, antialias=True),
            v2.CenterCrop(m["input_size"]),
            v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(m["mean"], m["std"]),
        ])

    def run_model(self, batch: np.ndarray) -> np.ndarray:
        return self.session.run(None, {"image": batch.astype(np.float32)})[0]

    def test_t22_model_has_the_expected_inputs_and_outputs(self):
        """Input 'image' [batch, 3, 224, 224] and output 'logits' with 10 values, as the browser expects."""
        (inp,), (out,) = self.session.get_inputs(), self.session.get_outputs()
        self.assertEqual(inp.name, "image")
        self.assertEqual(inp.shape[1:], [3, 224, 224])
        self.assertIsInstance(inp.shape[0], str, "the batch size must be dynamic")
        self.assertEqual(out.name, "logits")
        self.assertEqual(self.run_model(np.zeros((1, 3, 224, 224))).shape, (1, 10))

    def test_t23_batch_size_does_not_change_answers(self):
        """One photo alone and the same photo inside a batch of four give the same logits."""
        rng = np.random.default_rng(0)
        batch = rng.normal(0, 1, (4, 3, 224, 224))
        together = self.run_model(batch)
        alone = np.concatenate([self.run_model(batch[i:i + 1]) for i in range(4)])
        np.testing.assert_allclose(together, alone, atol=1e-4)

    def test_t24_odd_inputs_give_finite_answers(self):
        """All-black, all-white, and extreme values must not produce NaN or infinity."""
        mean, std = (np.array(self.metadata[k]).reshape(1, 3, 1, 1) for k in ("mean", "std"))
        black, white = (np.zeros((1, 3, 224, 224)) - mean) / std, (np.ones((1, 3, 224, 224)) - mean) / std
        for batch in (black, white, np.full((1, 3, 224, 224), 1e4)):
            self.assertTrue(np.isfinite(self.run_model(batch)).all())

    def parity(self) -> list[dict]:
        """The 200 parity photos with Kaggle's logits. They are private to the owner, so clones skip these tests."""
        if not (ROOT / "parity" / "expected.json").exists():
            self.skipTest("parity/ is missing (it comes from stage4_outputs.zip)")
        return read_json(ROOT / "parity" / "expected.json")

    def parity_logits(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """(path, logits on this machine, logits from Kaggle) for the 200 parity photos, computed once."""
        if not hasattr(type(self), "_parity"):
            from PIL import Image, ImageOps
            rows = []
            for e in self.parity():
                with Image.open(ROOT / "parity" / "images" / e["path"]) as image:
                    tensor = self.transform(ImageOps.exif_transpose(image).convert("RGB")).numpy()[None]
                rows.append((e["path"], self.run_model(tensor)[0], np.array(e["logits"])))
            type(self)._parity = rows
        return type(self)._parity

    def test_t25_python_gives_the_same_top_class_as_kaggle(self):
        """Preprocessing plus ONNX on this machine picks the same class as Kaggle on all 200 parity photos."""
        same = sum(int(here.argmax() == there.argmax()) for _, here, there in self.parity_logits())
        self.assertEqual(same, 200)

    def test_t55_reference_logits_reproduce_exactly(self):
        """The parity reference should not depend on the machine: every photo's logits within 1e-3 of Kaggle's."""
        off = [(path, float(np.abs(here - there).max())) for path, here, there in self.parity_logits()]
        off = sorted(((p, round(d, 4)) for p, d in off if d >= 1e-3), key=lambda row: -row[1])
        self.assertEqual(off, [])

    def test_t26_temperature_keeps_the_order_and_sums_to_one(self):
        """Calibration only softens confidence: the winner stays the same and probabilities add up to 1."""
        expected = self.parity()
        t = self.metadata["temperature"]
        for e in expected:
            z = np.array(e["logits"], dtype=np.float64)
            plain, soft = (np.exp((z / k) - (z / k).max()) for k in (1, t))
            plain, soft = plain / plain.sum(), soft / soft.sum()
            self.assertEqual(plain.argmax(), soft.argmax())
            self.assertAlmostEqual(soft.sum(), 1, places=12)
            self.assertLessEqual(soft.max(), plain.max() + 1e-12)

    def test_t27_one_photo_takes_under_100_ms_on_one_thread(self):
        """Performance: the browser runs one WASM thread; native ONNX on one thread should be well under 100 ms."""
        photo = np.zeros((1, 3, 224, 224), dtype=np.float32)
        for _ in range(5):
            self.run_model(photo)
        times = []
        for _ in range(30):
            started = time.perf_counter()
            self.run_model(photo)
            times.append(1000 * (time.perf_counter() - started))
        self.assertLess(statistics.median(times), 100, f"median {statistics.median(times):.1f} ms")


if __name__ == "__main__":
    unittest.main()
