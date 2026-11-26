"""Data SINTETIS hanya untuk menguji kode (smoke test). JANGAN dipakai untuk hasil paper."""
import numpy as np
import pandas as pd


def make_synthetic(n=6000, seed=0, inject_errors=True):
    rng = np.random.default_rng(seed)
    base = pd.Timestamp("2016-04-01")
    sched = base + pd.to_timedelta(rng.integers(0, 60, n), unit="D") + pd.to_timedelta(rng.integers(7, 18, n), unit="h")
    lead = rng.integers(0, 30, n)
    appt = (sched.normalize() + pd.to_timedelta(lead, unit="D"))
    age = rng.integers(0, 95, n)
    sms = (lead > 2).astype(int)
    logit = -1.8 + 0.04 * lead - 0.01 * age + 0.2 * sms
    p = 1 / (1 + np.exp(-logit))
    noshow = rng.random(n) < p
    df = pd.DataFrame({
        "PatientId": rng.integers(1_000, 3_000, n).astype(float),
        "AppointmentID": np.arange(5_000_000, 5_000_000 + n),
        "Gender": rng.choice(["F", "M"], n),
        "ScheduledDay": sched.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "AppointmentDay": appt.strftime("%Y-%m-%dT00:00:00Z"),
        "Age": age,
        "Neighbourhood": rng.choice(["A", "B", "C", "D", "E"], n),
        "Scholarship": rng.integers(0, 2, n),
        "Hipertension": rng.integers(0, 2, n),
        "Diabetes": rng.integers(0, 2, n),
        "Alcoholism": rng.integers(0, 2, n),
        "Handcap": rng.integers(0, 3, n),
        "SMS_received": sms,
        "No-show": np.where(noshow, "Yes", "No"),
    })
    if inject_errors:
        df.loc[0, "Age"] = -1
        df.loc[1, "AppointmentDay"] = "2016-03-01T00:00:00Z"  # sebelum tanggal daftar
        df = pd.concat([df, df.iloc[[5]]], ignore_index=True)  # duplikat baris penuh
    return df
