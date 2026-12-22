"""Basic security and privacy QA: secrets, ignored files, file sizes, unsafe loading, and network calls (R9, R10)."""
import json
import re
import subprocess
import unittest
from pathlib import Path

from qa_common import ROOT, SITE

SECRET_NAMES = re.compile(r"(^|/)(kaggle\.json|\.env(\..*)?|id_rsa|.*\.pem|credentials\.json)$")
# Kaggle keys are 32 hex characters; the others are common token prefixes.
SECRET_TEXT = re.compile(r'"key"\s*:\s*"[0-9a-f]{32}"|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9]{20,}'
                         r"|KAGGLE_KEY\s*=\s*\S+")


def files_git_would_commit() -> list[Path]:
    """Tracked files plus untracked files that are not ignored."""
    output = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout
    return [ROOT / name for name in output.split("\0") if name]


class Security(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = files_git_would_commit()

    def test_t28_no_secrets_would_be_committed(self):
        """No secret file and no token-like text in anything git would commit (checked by name, then by pattern)."""
        names = [p.relative_to(ROOT).as_posix() for p in self.files]
        self.assertEqual([n for n in names if SECRET_NAMES.search(n)], [])
        found = []
        for path in self.files:
            if path.suffix.lower() in {".jpg", ".png", ".onnx", ".zip"} or path.stat().st_size > 5_000_000:
                continue
            if SECRET_TEXT.search(path.read_text(encoding="utf-8", errors="ignore")):
                found.append(path.relative_to(ROOT).as_posix())
        self.assertEqual(found, [])

    def test_t29_private_and_large_files_are_ignored(self):
        """kaggle.json, .env, the dataset, parity photos, checkpoints and working reports stay out of git."""
        must_ignore = ["kaggle.json", ".env", "data/x.jpg", "field_test/a.jpg", "parity/expected.json",
                       "runs/m/best.pt", "other.onnx", "stage4_outputs.zip", "qa/report.md", "code-review/report.md",
                       ".tidy/plan.json", ".claude/launch.json"]
        result = subprocess.run(["git", "check-ignore", "--no-index", "--verbose", "--non-matching", *must_ignore],
                                cwd=ROOT, capture_output=True, text=True)
        not_ignored = [line.split("\t")[-1] for line in result.stdout.splitlines() if line.startswith("::")]
        self.assertEqual(not_ignored, [])

    def test_t30_no_file_exceeds_github_limit(self):
        """GitHub refuses files over 100 MB; also keep the whole commit small (under 50 MB)."""
        sizes = {p.relative_to(ROOT).as_posix(): p.stat().st_size for p in self.files}
        self.assertEqual([n for n, s in sizes.items() if s > 100 * 1024 * 1024], [])
        self.assertLess(sum(sizes.values()), 50 * 1024 * 1024, f"{sum(sizes.values()) / 1e6:.1f} MB")

    def test_t31_notebooks_load_weights_safely(self):
        """torch.load must use weights_only=True, and the notebooks must not use eval, exec or pickle."""
        for notebook in sorted((ROOT / "notebooks").glob("*.ipynb")):
            cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
            code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
            for call in re.findall(r"torch\.load\([^)]*\)", code):
                self.assertIn("weights_only=True", call, f"{notebook.name}: {call}")
            # Built-in eval/exec only; model.eval() is PyTorch switching to evaluation mode.
            self.assertIsNone(re.search(r"(?<![\w.])(eval|exec)\(|pickle\.loads?\(", code), notebook.name)

    def test_t32_page_code_sends_nothing_out(self):
        """The page may only fetch its own model: no other fetch, beacon, socket, XHR or analytics call."""
        folder = SITE / "src" / "components" / "waste-sorter"
        if not folder.exists():
            self.skipTest("portfolio site not found")
        calls = []
        for path in folder.rglob("*.ts*"):
            text = path.read_text(encoding="utf-8")
            for match in re.finditer(r"fetch\(([^)]*)\)|XMLHttpRequest|sendBeacon|new WebSocket|gtag\(|analytics",
                                     text):
                calls.append((path.name, match.group(0)))
        self.assertEqual(calls, [("worker.ts", "fetch(modelUrl)")])


if __name__ == "__main__":
    unittest.main()
