"""Pemuatan, audit, pembersihan, fitur, dan split kronologis
untuk dataset Kaggle "Medical Appointment No Shows".

Semua transformasi yang dipelajari dari data (scaler, encoder) berada di dalam
Pipeline scikit-learn sehingga hanya di-fit pada data train.
"""
from __future__ import annotations

import re

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42

# Nama kolom Kaggle berbeda antar versi (mis. "Hipertension" vs "Hypertension").
_RENAME = {
    "patientid": "patient_id",
    "appointmentid": "appointment_id",
    "gender": "gender",
    "scheduledday": "scheduled_day",
    "appointmentday": "appointment_day",
    "age": "age",
    "neighbourhood": "neighbourhood",
    "neighborhood": "neighbourhood",
    "scholarship": "scholarship",
    "hipertension": "hypertension",
    "hypertension": "hypertension",
    "diabetes": "diabetes",
    "alcoholism": "alcoholism",
    "handcap": "handicap",
    "handicap": "handicap",
    "smsreceived": "sms_received",
    "noshow": "no_show",
}
REQUIRED = [
    "patient_id", "appointment_id", "gender", "scheduled_day", "appointment_day",
    "age", "neighbourhood", "scholarship", "hypertension", "diabetes",
    "alcoholism", "handicap", "sms_received", "no_show",
]

NUMERIC = [
    "age", "lead_days", "appt_dow", "sched_hour", "is_female", "scholarship",
    "hypertension", "diabetes", "alcoholism", "handicap", "sms_received",
]
CATEGORICAL = ["neighbourhood"]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    for col in df.columns:
        key = re.sub(r"[^a-z0-9]", "", str(col).lower())
        mapping[col] = _RENAME.get(key, key)
    return df.rename(columns=mapping)


def _to_binary_target(series: pd.Series) -> pd.Series:
    mapped = series.astype(str).str.strip().str.lower().map(
        {"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0}
    )
    if mapped.isna().any():
        bad = sorted(series[mapped.isna()].astype(str).unique())[:5]
        raise ValueError(f"Nilai target tidak dikenali: {bad}")
    return mapped.astype(int)


def load_raw(path) -> pd.DataFrame:
    """Baca CSV mentah, samakan nama kolom, parse tanggal, buat target y dan lead_days.

    y = 1 berarti pasien TIDAK hadir (no-show) = kelas positif.
    """
    df = normalize_columns(pd.read_csv(path))
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib tidak ada di CSV: {sorted(missing)}")
    for col in ("scheduled_day", "appointment_day"):
        df[col] = pd.to_datetime(df[col], utc=True).dt.tz_convert(None)
    df["y"] = _to_binary_target(df["no_show"])
    df["lead_days"] = (
        df["appointment_day"].dt.normalize() - df["scheduled_day"].dt.normalize()
    ).dt.days
    return df


def audit_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan audit (tidak mengubah data)."""
    non_id = [c for c in REQUIRED if c not in ("patient_id", "appointment_id")]
    per_patient = df.groupby("patient_id").size()
    items = {
        "jumlah_baris": len(df),
        "jumlah_kolom_asli": len(REQUIRED),
        "total_nilai_kosong": int(df[REQUIRED].isna().sum().sum()),
        "duplikat_baris_penuh": int(df.duplicated(subset=REQUIRED).sum()),
        "duplikat_tanpa_kolom_id": int(df.duplicated(subset=non_id).sum()),
        "appointment_id_duplikat": int(df["appointment_id"].duplicated().sum()),
        "pasien_unik": int(df["patient_id"].nunique()),
        "pasien_dengan_lebih_dari_1_janji": int((per_patient > 1).sum()),
        "umur_negatif": int((df["age"] < 0).sum()),
        "umur_di_atas_100": int((df["age"] > 100).sum()),
        "lead_days_negatif": int((df["lead_days"] < 0).sum()),
        "tanggal_daftar_awal": df["scheduled_day"].min(),
        "tanggal_daftar_akhir": df["scheduled_day"].max(),
        "tanggal_janji_awal": df["appointment_day"].min(),
        "tanggal_janji_akhir": df["appointment_day"].max(),
        "jumlah_hari_janji_berbeda": int(df["appointment_day"].dt.normalize().nunique()),
        "jumlah_no_show": int(df["y"].sum()),
        "proporsi_no_show": float(df["y"].mean()),
    }
    return pd.DataFrame({"item": list(items.keys()), "nilai": [str(v) for v in items.values()]})


def clean(df: pd.DataFrame):
    """Aturan pembersihan (catat setiap keputusan di README/notebook):

    1. buang umur negatif;
    2. buang janji temu yang tanggalnya mendahului tanggal pendaftaran;
    3. buang duplikat baris penuh (termasuk kolom ID).
    Umur 0 dan umur > 100 dipertahankan (hanya dilaporkan di audit).
    """
    log = {"baris_awal": len(df)}
    out = df
    m = out["age"] < 0
    log["umur_negatif_dibuang"] = int(m.sum())
    out = out[~m]
    m = out["lead_days"] < 0
    log["tanggal_janji_sebelum_daftar_dibuang"] = int(m.sum())
    out = out[~m]
    m = out.duplicated(subset=REQUIRED)
    log["duplikat_penuh_dibuang"] = int(m.sum())
    out = out[~m]
    log["baris_akhir"] = len(out)
    return out.reset_index(drop=True), log


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Fitur yang sudah diketahui saat janji temu dibuat. ID pasien/janji TIDAK dipakai."""
    X = pd.DataFrame(index=df.index)
    X["age"] = df["age"].astype(float)
    X["lead_days"] = df["lead_days"].astype(float)
    X["appt_dow"] = df["appointment_day"].dt.dayofweek.astype(float)
    X["sched_hour"] = df["scheduled_day"].dt.hour.astype(float)
    X["is_female"] = (df["gender"].astype(str).str.upper().str.strip() == "F").astype(float)
    for col in ["scholarship", "hypertension", "diabetes", "alcoholism", "handicap", "sms_received"]:
        X[col] = df[col].astype(float)
    X["neighbourhood"] = df["neighbourhood"].astype(str)
    return X[NUMERIC + CATEGORICAL]


def chronological_split(df: pd.DataFrame, time_col: str = "appointment_day",
                        fractions=(0.6, 0.2, 0.2)):
    """Split berdasarkan urutan tanggal janji temu; satu hari tidak pernah terbelah.

    Mengembalikan (train, valid, test). `valid` dipakai untuk memilih threshold dan
    melatih kalibrator; `test` hanya dipakai sekali setelah desain dibekukan.
    """
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions harus berjumlah 1")
    day = df[time_col].dt.normalize()
    counts = day.value_counts().sort_index()
    cum = counts.cumsum() / counts.sum()
    b1 = cum[cum >= fractions[0] - 1e-12].index[0]
    b2 = cum[cum >= fractions[0] + fractions[1] - 1e-12].index[0]
    train = df[day <= b1]
    valid = df[(day > b1) & (day <= b2)]
    test = df[day > b2]
    if min(len(train), len(valid), len(test)) == 0:
        raise ValueError("Salah satu bagian split kosong; rentang tanggal terlalu sempit "
                         "atau fractions tidak cocok. Periksa hasil audit.")
    return train, valid, test


def build_pipeline(model: str, seed: int = SEED) -> Pipeline:
    """Baseline tanpa class weighting. Hiperparameter ditetapkan sebelum melihat test."""
    cat = ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
    if model == "logreg":
        pre = ColumnTransformer([("num", StandardScaler(), NUMERIC), cat])
        clf = LogisticRegression(max_iter=1000, random_state=seed)
    elif model == "rf":
        pre = ColumnTransformer([("num", "passthrough", NUMERIC), cat])
        clf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
    else:
        raise ValueError("model harus 'logreg' atau 'rf'")
    return Pipeline([("pre", pre), ("clf", clf)])
