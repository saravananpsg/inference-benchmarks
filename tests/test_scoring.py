import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import squad_scores, percentile

class TestScoring(unittest.TestCase):
    def test_exact_match_normalization(self):
        self.assertEqual(squad_scores('The Tokyo.', ['Tokyo']), (1.0, 1.0))
    def test_reference_aliases(self):
        self.assertEqual(squad_scores('New York City', ['NYC', 'New York City']), (1.0, 1.0))
    def test_percentile(self):
        self.assertEqual(percentile([1,2,3], 50), 2)

if __name__ == '__main__': unittest.main()
