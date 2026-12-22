import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import analysis

class MiniLabTests(unittest.TestCase):
    def test_classification_runs(self):
        result = analysis.run_classification()
        self.assertIn(result["selected_model"], ["Logistic Regression", "KNN (k=5)", "SVM (RBF)"])
        self.assertGreaterEqual(result["test_accuracy"], 0)
        self.assertLessEqual(result["test_accuracy"], 1)

    def test_regression_runs(self):
        result = analysis.run_regression()
        self.assertIn(result["selected_model"], [
            "Dummy Regressor", "Linear Regression", "Polynomial Regression (degree=2)"
        ])
        self.assertGreaterEqual(result["test_rmse"], 0)
        self.assertTrue(-1 <= result["test_r2"] <= 1)

if __name__ == "__main__":
    unittest.main()
