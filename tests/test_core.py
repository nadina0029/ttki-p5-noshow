import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from synthetic import make_synthetic  # noqa: E402
from src.evaluation import (calibration_intercept_slope, precision_recall_at_k,  # noqa: E402
                            PlattCalibrator, IsotonicCalibrator, top_k_mask)
from src.experiment import run_experiment  # noqa: E402
from src.preprocessing import (audit_summary, chronological_split, clean,  # noqa: E402
                               load_raw, make_features)


def _load(df):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "x.csv")
        df.to_csv(path, index=False)
        return load_raw(path)


class TestPreprocessing(unittest.TestCase):
    def setUp(self):
        self.raw = _load(make_synthetic())

    def test_target_and_lead(self):
        self.assertTrue(set(self.raw["y"].unique()) <= {0, 1})
        self.assertIn("lead_days", self.raw.columns)

    def test_audit_detects_injected_errors(self):
        a = dict(zip(*audit_summary(self.raw).T.values))
        self.assertEqual(a["umur_negatif"], "1")
        self.assertEqual(a["lead_days_negatif"], "1")
        self.assertEqual(a["duplikat_baris_penuh"], "1")

    def test_clean_removes_errors(self):
        out, log = clean(self.raw)
        self.assertEqual(log["umur_negatif_dibuang"], 1)
        self.assertEqual(log["tanggal_janji_sebelum_daftar_dibuang"], 1)
        self.assertEqual(log["duplikat_penuh_dibuang"], 1)
        self.assertEqual(log["baris_akhir"], len(out))
        self.assertTrue((out["age"] >= 0).all() and (out["lead_days"] >= 0).all())

    def test_features_exclude_ids(self):
        X = make_features(clean(self.raw)[0])
        self.assertNotIn("patient_id", X.columns)
        self.assertNotIn("appointment_id", X.columns)

    def test_chronological_split_no_overlap(self):
        df, _ = clean(self.raw)
        tr, va, te = chronological_split(df)
        self.assertEqual(len(tr) + len(va) + len(te), len(df))
        self.assertLess(tr["appointment_day"].max(), va["appointment_day"].min())
        self.assertLess(va["appointment_day"].max(), te["appointment_day"].min())


class TestEvaluation(unittest.TestCase):
    def test_precision_recall_at_k_manual(self):
        y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
        s = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.3, 0.05, 0.04, 0.03, 0.02])
        prec, rec, k, _ = precision_recall_at_k(y, s, frac=0.30)
        self.assertEqual(k, 3)
        self.assertAlmostEqual(prec, 2 / 3)
        self.assertAlmostEqual(rec, 2 / 3)
        self.assertEqual(int(top_k_mask(s, 0.3).sum()), 3)

    def test_calibration_of_calibrated_scores(self):
        rng = np.random.default_rng(1)
        p = rng.uniform(0.05, 0.95, 40000)
        y = (rng.random(40000) < p).astype(int)
        citl, slope = calibration_intercept_slope(y, p)
        self.assertLess(abs(citl), 0.1)
        self.assertLess(abs(slope - 1), 0.1)

    def test_platt_preserves_ranking(self):
        rng = np.random.default_rng(2)
        p = rng.uniform(0.01, 0.99, 5000)
        y = (rng.random(5000) < p ** 2).astype(int)
        q = PlattCalibrator().fit(p, y).predict(p)
        self.assertTrue(np.array_equal(np.argsort(p, kind="mergesort"), np.argsort(q, kind="mergesort")))
        prec_p, rec_p, _, _ = precision_recall_at_k(y, p)
        prec_q, rec_q, _, _ = precision_recall_at_k(y, q)
        self.assertEqual((prec_p, rec_p), (prec_q, rec_q))

    def test_isotonic_outputs_probabilities(self):
        rng = np.random.default_rng(3)
        p = rng.uniform(0, 1, 2000)
        y = (rng.random(2000) < p).astype(int)
        q = IsotonicCalibrator().fit(p, y).predict(p)
        self.assertTrue(((q >= 0) & (q <= 1)).all())


class TestExperiment(unittest.TestCase):
    def setUp(self):
        self.df, _ = clean(_load(make_synthetic()))

    def test_no_test_rows_by_default(self):
        metrics, info, _ = run_experiment(self.df)
        self.assertEqual(set(metrics["split"]), {"validation"})
        self.assertEqual(list(info["split"]), ["train", "validation", "test"])
        self.assertFalse(metrics["pr_auc"].isna().any())

    def test_final_test_adds_test_rows(self):
        metrics, _, _ = run_experiment(self.df, final_test=True)
        self.assertEqual(set(metrics["split"]), {"validation", "test"})
        test_rows = metrics[metrics["split"] == "test"]
        self.assertFalse(test_rows["tuned_on_eval_split"].any())

    def test_platt_does_not_change_precision_at_10(self):
        metrics, _, _ = run_experiment(self.df)
        for model in ("logreg", "rf"):
            m = metrics[(metrics["model"] == model) & (metrics["split"] == "validation")].set_index("scenario")
            self.assertAlmostEqual(m.loc["baseline_thr0.5", "precision_at_10"],
                                   m.loc["B_platt", "precision_at_10"])


if __name__ == "__main__":
    unittest.main()
