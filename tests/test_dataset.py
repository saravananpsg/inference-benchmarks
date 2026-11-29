import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import load_squad_dataset, load_squad_requests

FIXTURE = Path(__file__).parent / "fixtures" / "sample_squad.jsonl"

class DatasetTests(unittest.TestCase):
    def test_load_dataset(self):
        dataset = load_squad_dataset(FIXTURE)
        self.assertEqual(len(dataset), 3)
        self.assertEqual(dataset[0]["answers"], ["Tokyo"])

    def test_missing_dataset_fails(self):
        with self.assertRaises(FileNotFoundError):
            load_squad_dataset("/nonexistent/dataset.jsonl")

    def test_invalid_dataset_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.jsonl"
            path.write_text('{"id": "x", "question": "Hi"}\n')
            with self.assertRaises(ValueError):
                load_squad_dataset(path)

    def test_profiles_use_squad_only(self):
        ds = load_squad_dataset(FIXTURE)
        short = load_squad_requests(ds, "short_qa", 3, 42)
        doc = load_squad_requests(ds, "document_qa", 3, 42, document_distractors=2)
        self.assertIn("capital is Tokyo", short[0]["prompt"])
        self.assertIn("capital is Tokyo", doc[0]["prompt"])
        self.assertIn("Additional document", doc[0]["prompt"])
        self.assertEqual(short[0]["reference_answers"], ["Tokyo"])
        self.assertEqual(doc, load_squad_requests(ds, "document_qa", 3, 42, document_distractors=2))

    def test_document_requires_enough_examples(self):
        ds = load_squad_dataset(FIXTURE)
        with self.assertRaises(ValueError):
            load_squad_requests(ds, "document_qa", 5, 42, document_distractors=3)

if __name__ == "__main__": unittest.main()
