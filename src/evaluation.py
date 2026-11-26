"""Metrik evaluasi: ranking (precision/recall@k), kalibrasi, dan threshold."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def _logit(p, eps: float = 1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


# ---------- ranking / kapasitas ----------
def top_k_mask(score, frac: float = 0.10):
    """Tandai ceil(frac * n) skor tertinggi. Skor seri dipecah stabil menurut urutan data."""
    s = np.asarray(score, float)
    k = int(np.ceil(frac * len(s)))
    order = np.argsort(-s, kind="mergesort")
    mask = np.zeros(len(s), dtype=bool)
    mask[order[:k]] = True
    return mask


def precision_recall_at_k(y, score, frac: float = 0.10):
    """Return (precision@k, recall@k, k, jumlah skor seri pada batas potong)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, float)
    mask = top_k_mask(s, frac)
    k = int(mask.sum())
    tp = int(y[mask].sum())
    cutoff = np.sort(s)[::-1][k - 1]
    return tp / k, tp / max(int(y.sum()), 1), k, int((s == cutoff).sum())


# ---------- kalibrasi ----------
def calibration_intercept_slope(y, p):
    """Calibration-in-the-large (slope dikunci 1) dan calibration slope
    (koefisien regresi logistik pada logit(p))."""
    y = np.asarray(y).astype(float)
    lp = _logit(p)
    if y.min() == y.max() or np.std(lp) < 1e-9:
        return float("nan"), float("nan")

    def nll(a):
        z = a + lp
        return float(np.sum(np.logaddexp(0.0, z) - y * z))

    citl = float(minimize_scalar(nll, bounds=(-10, 10), method="bounded").x)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lp.reshape(-1, 1), y.astype(int))
    return citl, float(lr.coef_[0, 0])


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    y = np.asarray(y).astype(float)
    p = np.asarray(p, float)
    idx = np.clip(np.digitize(p, np.linspace(0, 1, n_bins + 1)[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.sum() / len(y) * abs(y[m].mean() - p[m].mean())
    return float(ece)


class PlattCalibrator:
    """Platt scaling: regresi logistik pada logit skor. Monotonik naik, urutan skor tidak berubah."""

    def fit(self, p, y):
        self.lr_ = LogisticRegression(C=1e6, max_iter=1000).fit(
            _logit(p).reshape(-1, 1), np.asarray(y).astype(int))
        return self

    def predict(self, p):
        return self.lr_.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


class IsotonicCalibrator:
    """Isotonic regression: monotonik tidak-menurun, dapat menghasilkan banyak skor seri."""

    def fit(self, p, y):
        self.iso_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
            np.asarray(p, float), np.asarray(y).astype(int))
        return self

    def predict(self, p):
        return self.iso_.predict(np.asarray(p, float))


# ---------- threshold ----------
def tune_threshold(y, score, n_grid: int = 199):
    """Pilih threshold yang memaksimalkan F1 pada data validasi (kriteria tetap sebelum melihat test)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, float)
    best_t, best_f1 = 0.5, -1.0
    for t in np.unique(np.quantile(s, np.linspace(0.005, 0.995, n_grid))):
        pred = s >= t
        tp = int((pred & (y == 1)).sum())
        prec = tp / max(int(pred.sum()), 1)
        rec = tp / max(int(y.sum()), 1)
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, best_f1


# ---------- ringkasan ----------
def summarize(y, score, threshold=None, frac: float = 0.10) -> dict:
    y = np.asarray(y).astype(int)
    s = np.asarray(score, float)
    pct = int(round(frac * 100))
    prec_k, rec_k, _, ties = precision_recall_at_k(y, s, frac)
    citl, slope = calibration_intercept_slope(y, s)
    out = {
        "n": len(y),
        "positive_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "brier": float(brier_score_loss(y, np.clip(s, 0, 1))),
        "ece": expected_calibration_error(y, s),
        "cal_in_the_large": citl,
        "cal_slope": slope,
        f"precision_at_{pct}": prec_k,
        f"recall_at_{pct}": rec_k,
        f"n_tied_at_cutoff_{pct}": ties,
        "threshold": float("nan") if threshold is None else float(threshold),
        "flagged_rate": float("nan"),
        "precision": float("nan"),
        "recall": float("nan"),
        "f1": float("nan"),
    }
    if threshold is not None:
        pred = s >= threshold
        tp = int((pred & (y == 1)).sum())
        prec = tp / max(int(pred.sum()), 1)
        rec = tp / max(int(y.sum()), 1)
        out.update({
            "flagged_rate": float(pred.mean()),
            "precision": prec,
            "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0,
        })
    return out


def plot_calibration(preds: dict, path=None, n_bins: int = 10, title: str = ""):
    """preds: {'y': array, 'raw': array, 'platt': array, 'isotonic': array}."""
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="kalibrasi sempurna")
    for key, label in [("raw", "mentah"), ("platt", "Platt"), ("isotonic", "isotonic")]:
        frac_pos, mean_pred = calibration_curve(preds["y"], preds[key], n_bins=n_bins, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=label)
    ax.set_xlabel("probabilitas prediksi")
    ax.set_ylabel("proporsi no-show teramati")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig
