"""Load the two public datasets used in the worked example.

Both come from OpenML (www.openml.org), downloaded Dec 25, 2026:
  - "sick" (OpenML id 38): UCI thyroid disease records, Garavan Institute and
    J. Ross Quinlan, 1987. 3,772 records, 231 labelled sick. Licence: Public.
    md5 ee5cb4b7f41a5f44b0cd234f675ab492
  - "mammography" (OpenML id 310): Woods et al. 1993 microcalcification data,
    11,183 regions, 260 positive. Licence: Public.
    md5 5feded5bcc067a737ec94f50ad42e93a

Nothing here comes from any company.
"""
import hashlib
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def _read_arff(path):
    names, rows, in_data = [], [], False
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            low = s.lower()
            if low.startswith("@attribute"):
                parts = s.split(None, 2)
                names.append(parts[1].strip("'\""))
            elif low.startswith("@data"):
                in_data = True
            elif in_data:
                rows.append([v.strip().strip("'\"") for v in s.split(",")])
    df = pd.DataFrame(rows, columns=names)
    return df.replace("?", np.nan)


def md5(path):
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def load_sick():
    path = os.path.join(DATA, "sick.arff")
    df = _read_arff(path)
    y = (df["Class"] == "sick").astype(int).to_numpy()
    df = df.drop(columns=["Class", "TBG", "TBG_measured"])  # TBG is never measured
    num = ["age", "TSH", "T3", "TT4", "T4U", "FTI"]
    X = pd.DataFrame(index=df.index)
    for c in df.columns:
        if c in num:
            X[c] = pd.to_numeric(df[c], errors="coerce")
        elif c == "sex":
            X[c] = df[c].map({"F": 1.0, "M": 0.0})
        elif c == "referral_source":
            for v in sorted(df[c].dropna().unique()):
                X[f"ref_{v}"] = (df[c] == v).astype(float)
        else:
            X[c] = df[c].map({"t": 1.0, "f": 0.0})
    X.loc[X["age"] > 110, "age"] = np.nan  # one record has age 455
    groups = {
        "female": (X["sex"] == 1).to_numpy(),
        "male": (X["sex"] == 0).to_numpy(),
        "age_ge_60": (X["age"] >= 60).to_numpy(),
        "age_lt_60": (X["age"] < 60).to_numpy(),
    }
    meta = dict(name="sick", md5=md5(path), unit_feature="TSH",
                swap_features=("T3", "TT4"), has_missing=True,
                planted_group="age_ge_60")
    return X.astype(float), y, groups, meta


def load_mammography():
    path = os.path.join(DATA, "mammography.arff")
    df = _read_arff(path)
    y = (df["class"].astype(str).str.strip() == "1").astype(int).to_numpy()
    X = df.drop(columns=["class"]).apply(pd.to_numeric, errors="coerce")
    # No demographics in this set. Strata are defined on the first feature
    # (the region-area measure in Woods et al.), split at its 70th percentile,
    # standing in for a clinically defined stratum named in a change plan.
    cut = np.nanquantile(X["attr1"], 0.7)
    groups = {
        "large_region": (X["attr1"] >= cut).to_numpy(),
        "small_region": (X["attr1"] < cut).to_numpy(),
    }
    meta = dict(name="mammography", md5=md5(path), unit_feature="attr1",
                swap_features=("attr2", "attr3"), has_missing=False,
                planted_group="large_region")
    return X.astype(float), y, groups, meta


def load_diabetes():
    """UCI "Diabetes 130-US hospitals for years 1999-2008" (Strack et al.
    2014; UCI doi 10.24432/C5230J, CC BY 4.0), OpenML 4541, 101,766
    encounters. Outcome: readmitted within 30 days. Returns patient ids too,
    so splits can keep each patient's encounters in one set."""
    path = os.path.join(DATA, "diabetes130.arff")
    df = _read_arff(path)
    y = (df["readmitted"] == "<30").astype(int).to_numpy()
    pid = df["patient_nbr"].astype(float).astype(int).to_numpy()
    df = df.drop(columns=["readmitted", "encounter_id", "patient_nbr"])
    num = ["admission_type_id", "discharge_disposition_id", "admission_source_id",
           "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
    X = pd.DataFrame(index=df.index)
    for c in df.columns:
        if c in num:
            X[c] = pd.to_numeric(df[c], errors="coerce")
        elif c == "age":
            X[c] = df[c].str.extract(r"\[(\d+)-")[0].astype(float) + 5
        else:
            # categories coded by frequency rank (most common = 0); missing stays NaN
            codes = {v: i for i, v in enumerate(df[c].value_counts().index)}
            X[c] = df[c].map(codes).astype(float)
    groups = {
        "female": (df["gender"] == "Female").to_numpy(),
        "male": (df["gender"] == "Male").to_numpy(),
        "age_ge_70": (X["age"] >= 70).to_numpy(),
        "age_lt_70": (X["age"] < 70).to_numpy(),
        "african_american": (df["race"] == "AfricanAmerican").to_numpy(),
        "caucasian": (df["race"] == "Caucasian").to_numpy(),
    }
    meta = dict(name="diabetes130", md5=md5(path), unit_feature="num_medications",
                swap_features=("num_lab_procedures", "num_medications"), has_missing=True,
                planted_group="african_american", patient_id=pid)
    return X.astype(float), y, groups, meta


LOADERS = {"sick": load_sick, "mammography": load_mammography, "diabetes": load_diabetes}
