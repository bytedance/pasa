import json
import string
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path


class EnsembleRankingTest(unittest.TestCase):
    def test_recall_uses_best_score_in_either_folder_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # utils opens these files on import, even for offline metrics.
            database = root / "data" / "paper_database"
            database.mkdir(parents=True)
            (database / "id2paper.json").write_text("{}")
            with zipfile.ZipFile(database / "cs_paper_2nd.zip", "w"):
                pass
            for name, score in (("low", 0.1), ("high", 0.9)):
                folder = root / name
                folder.mkdir()
                papers = [
                    {"title": letter, "select_score": 0.4, "child": {}}
                    for letter in string.ascii_lowercase[:20]
                ]
                papers.append({"title": "Gold", "select_score": score, "child": {}})
                tree = {"extra": {"answer": ["Gold"]}, "child": {"search": papers}}
                (folder / "query.json").write_text(json.dumps(tree))

            for first, second in (("low", "high"), ("high", "low")):
                with self.subTest(first=first):
                    output = subprocess.check_output(
                        [sys.executable, str(Path(__file__).with_name("metrics.py").resolve()),
                         "--output_folder", first, "--output_folder_ensemble", second],
                        cwd=root, text=True,
                    )
                    recall_at_20 = float(output.splitlines()[0].split("&")[-1])
                    self.assertEqual(recall_at_20, 1.0)
