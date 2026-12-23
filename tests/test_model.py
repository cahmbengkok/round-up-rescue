import os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "model"))
import train as T


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = T.synthetic_rows(n=800)

    def test_synthetic_schema_and_label(self):
        r = self.rows[0]
        for k in ["Type", "Age", "AdoptionSpeed", "RescuerID"]:
            self.assertIn(k, r)
        self.assertTrue(all(0 <= x["AdoptionSpeed"] <= 4 for x in self.rows))

    def test_featurize_length(self):
        self.assertEqual(len(T.featurize(self.rows[0])), len(T.FEATURES))

    def test_group_kfold_no_rescuer_leak(self):
        folds = T.group_kfold(self.rows)
        seen = {}
        for r, f in zip(self.rows, folds):
            self.assertEqual(seen.setdefault(r["RescuerID"], f), f)

    def test_model_beats_chance(self):
        m, _ = T.evaluate(self.rows, list(range(len(T.FEATURES))))
        self.assertGreater(m["auc"], 0.55)
        self.assertLess(m["logloss"], 0.75)

    def test_auc_perfect_and_chance(self):
        y = np.array([0., 0, 1, 1])
        self.assertEqual(T.auc(y, np.array([.1, .2, .8, .9])), 1.0)
        self.assertAlmostEqual(T.auc(y, np.array([.5, .5, .5, .5])), 0.5)

    def test_predict_range(self):
        X = np.array([T.featurize(r) for r in self.rows[:50]])
        y = np.array([1. if r["AdoptionSpeed"] >= 3 else 0. for r in self.rows[:50]])
        p = T.predict(T.fit_logreg(X, y), X)
        self.assertTrue(np.all((p >= 0) & (p <= 1)))


if __name__ == "__main__":
    unittest.main()
