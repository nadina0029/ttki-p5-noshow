"""Menjalankan baseline dan Skenario A, B, C dengan protokol train / validation / test."""
from __future__ import annotations

import pandas as pd

from .evaluation import (IsotonicCalibrator, PlattCalibrator, summarize,
                         tune_threshold)
from .preprocessing import (SEED, build_pipeline, chronological_split,
                            make_features)

DATASET = "kaggle_noshowappointments"
MODELS = ("logreg", "rf")


def run_experiment(df: pd.DataFrame, *, seed: int = SEED, fractions=(0.6, 0.2, 0.2),
                   budget: float = 0.10, final_test: bool = False):
    """Return (metrics, split_info, preds).

    - Model dilatih pada train.
    - Threshold (Skenario A) dan kalibrator (Skenario B) dipelajari pada validation.
    - Test hanya dievaluasi bila final_test=True (lakukan SEKALI, setelah desain dibekukan).
    - Baris validation untuk Skenario A dan B bersifat in-sample terhadap threshold/kalibrator
      (kolom `tuned_on_eval_split`), jadi optimistis; hanya baris test yang menjadi hasil akhir.
    """
    train, valid, test = chronological_split(df, fractions=fractions)
    splits = {"train": train, "validation": valid, "test": test}
    split_info = pd.DataFrame({
        "split": list(splits),
        "n": [len(d) for d in splits.values()],
        "tanggal_awal": [d["appointment_day"].min() for d in splits.values()],
        "tanggal_akhir": [d["appointment_day"].max() for d in splits.values()],
        "proporsi_no_show": [float(d["y"].mean()) for d in splits.values()],
    })

    eval_names = ["validation"] + (["test"] if final_test else [])
    X = {name: make_features(splits[name]) for name in ["train"] + eval_names}
    y = {name: splits[name]["y"].to_numpy() for name in ["train"] + eval_names}

    rows, preds = [], {}
    for model in MODELS:
        pipe = build_pipeline(model, seed).fit(X["train"], y["train"])
        p_valid = pipe.predict_proba(X["validation"])[:, 1]
        platt = PlattCalibrator().fit(p_valid, y["validation"])
        iso = IsotonicCalibrator().fit(p_valid, y["validation"])
        thr_tuned, _ = tune_threshold(y["validation"], p_valid)

        for name in eval_names:
            p = p_valid if name == "validation" else pipe.predict_proba(X[name])[:, 1]
            p_platt, p_iso = platt.predict(p), iso.predict(p)
            preds[(model, name)] = {"y": y[name], "raw": p, "platt": p_platt, "isotonic": p_iso}
            scenarios = [
                ("baseline_thr0.5", p, 0.5, False),
                ("A_tuned_threshold", p, thr_tuned, name == "validation"),
                ("B_platt", p_platt, 0.5, name == "validation"),
                ("B_isotonic", p_iso, 0.5, name == "validation"),
                ("C_top_budget", p, None, False),
            ]
            for scen, score, thr, tuned in scenarios:
                row = {"dataset": DATASET, "model": model, "scenario": scen, "split": name,
                       "budget": budget, "seed": seed, "tuned_on_eval_split": tuned}
                row.update(summarize(y[name], score, threshold=thr, frac=budget))
                rows.append(row)
    return pd.DataFrame(rows), split_info, preds
