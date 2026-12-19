import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(p for p in _Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # central path configuration: guide_code/paths.py
from pathlib import Path
import math
import os
import re

import json
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset, DataLoader, Subset


def to_float(value, default=0.0):
    """Convert values to float; missing or invalid values become default."""
    if value is None or pd.isna(value):
        return default
    value = str(value).strip()
    if value == "":
        return default
    try:
        out = float(value)
    except ValueError:
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def clean_feature_name(name):
    """Make FreeSurfer names safe as flat feature names."""
    name = str(name).strip()
    name = re.sub(r"[^A-Za-z0-9]+", "_", name)
    return name.strip("_")


def parse_aseg_stats(path):
    """Parse one FreeSurfer stats/aseg.stats file into a flat numeric feature dict."""
    path = Path(path)
    features = {}
    table_headers = None

    with path.open("r", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("# Measure"):
                parts = [part.strip() for part in line.replace("# Measure", "", 1).split(",")]
                if len(parts) >= 4:
                    measure_name = clean_feature_name(parts[1] or parts[0])
                    measure_value = to_float(parts[3], default=None)
                    if measure_name and measure_value is not None:
                        features[f"Measure_{measure_name}"] = measure_value
                continue

            if line.startswith("# ColHeaders"):
                table_headers = line.split()[2:]
                continue

            if line.startswith("#") or table_headers is None:
                continue

            values = line.split()
            if len(values) != len(table_headers):
                continue

            row = dict(zip(table_headers, values))
            structure_name = clean_feature_name(row.get("StructName", ""))
            if not structure_name:
                continue

            for col_name, col_value in row.items():
                if col_name in {"Index", "SegId", "StructName"}:
                    continue
                key = f"{structure_name}_{clean_feature_name(col_name)}"
                features[key] = to_float(col_value)

    return features


def load_sample_table(pet_csv, clinical_csv, mapping_csv):
    """Load and merge PET, clinical, and mapping CSV files by Image Data ID."""
    pet_df = pd.read_csv(pet_csv)
    clinical_df = pd.read_csv(clinical_csv)
    mapping_df = pd.read_csv(mapping_csv)

    pet_df = pet_df.rename(columns={"pet_id": "Image Data ID"})
    sample_df = (
        pet_df.merge(clinical_df, on="Image Data ID", how="inner", suffixes=("_pet", "_clinical"))
        .merge(mapping_df, on="Image Data ID", how="inner")
    )

    pet_feature_cols = [col for col in pet_df.columns if col != "Image Data ID"]
    clinical_feature_cols = [
        col
        for col in clinical_df.columns
        if col not in {"Image Data ID", "subject", "visit"}
    ]

    return sample_df, pet_feature_cols, clinical_feature_cols


def parse_graph_mri(path):
    """Load an AIBL MRI pickle (NetworkX graph) into a flat numeric feature dict.

    Each graph has 109 nodes; each node carries a 'feature' array of length 110.
    Nodes are sorted by node ID to guarantee a consistent feature order across
    samples.  Column names follow the pattern  '{region_name}_{feat_idx:03d}'.
    """
    import pickle
    with open(path, "rb") as f:
        G = pickle.load(f)
    features = {}
    for node_id in sorted(G.nodes()):
        attrs = G.nodes[node_id]
        region = clean_feature_name(attrs.get("name", f"node{node_id}"))
        feat_arr = attrs.get("feature", [])
        for i, v in enumerate(feat_arr):
            features[f"{region}_{i:03d}"] = to_float(v)
    return features


def _parse_aibl_mri(path):
    """AIBL MRI file -> feature dict: aseg.stats (default) or the older graph pkl."""
    return parse_aseg_stats(path) if str(path).endswith("aseg.stats") else parse_graph_mri(path)


def load_aibl_sample_table(data_dir):
    """Load AIBL data from a single package directory.

    Same structure as load_adni_sample_table() except:
    - PET CSV uses 'Image Data ID' directly (no renaming needed)
    - MRI files are .pkl (NetworkX graphs), handled by AIBLMultimodalDataset

    Returns:
        sample_df, pet_feature_cols, clinical_feature_cols
    """
    data_dir = Path(data_dir)
    pet_df      = pd.read_csv(data_dir / "pet_features_clean.csv")
    clinical_df = pd.read_csv(data_dir / "clinical_features_clean.csv")
    mapping_df  = pd.read_csv(data_dir / "image_data_id_subject_visit_mapping_clean.csv")

    sample_df = (
        pet_df
        .merge(clinical_df, on="Image Data ID", how="inner", suffixes=("_pet", "_clinical"))
        .merge(mapping_df,  on="Image Data ID", how="inner")
    )

    # MRI source. Default: FreeSurfer 7.4.1 aseg.stats, the same 335 features as ADNI, read from
    # mri_aseg/freesurfer/<MRI Image Data ID>/stats/aseg.stats. AIBL_MRI_SOURCE=pkl restores the
    # earlier input (pyradiomics region features from mri_pkl/, 12,320 dims) to reproduce old runs.
    mri_source = os.environ.get("AIBL_MRI_SOURCE", "aseg").lower()
    if mri_source == "aseg":
        aseg_root = data_dir / "mri_aseg" / "freesurfer"
        sample_df["File Path"] = sample_df["Image Data ID"].apply(
            lambda i: str(aseg_root / str(i) / "stats" / "aseg.stats"))
    elif "File Path" in sample_df.columns:
        sample_df["File Path"] = sample_df["File Path"].apply(
            lambda p: str(data_dir / p) if not Path(str(p)).is_absolute() else p
        )

    pet_feature_cols = [col for col in pet_df.columns if col != "Image Data ID"]
    clinical_feature_cols = [
        col for col in clinical_df.columns
        if col not in {"Image Data ID", "subject", "visit"}
    ]
    return sample_df, pet_feature_cols, clinical_feature_cols


def load_adni_sample_table(data_dir):
    """Load ADNI data from a single package directory.

    Expects the same three CSV files as load_sample_table(), plus a
    mri_aseg_stats/ sub-directory. Relative File Path values in the mapping
    CSV are resolved against data_dir so ADNIMultimodalDataset can find them.

    Returns:
        sample_df, pet_feature_cols, clinical_feature_cols
    """
    data_dir = Path(data_dir)
    pet_df      = pd.read_csv(data_dir / "pet_features_clean.csv")
    clinical_df = pd.read_csv(data_dir / "clinical_features_clean.csv")
    mapping_df  = pd.read_csv(data_dir / "image_data_id_subject_visit_mapping_clean.csv")

    pet_df = pet_df.rename(columns={"pet_id": "Image Data ID"})
    sample_df = (
        pet_df
        .merge(clinical_df, on="Image Data ID", how="inner", suffixes=("_pet", "_clinical"))
        .merge(mapping_df,  on="Image Data ID", how="inner")
    )

    # Resolve relative MRI paths against data_dir
    if "File Path" in sample_df.columns:
        sample_df["File Path"] = sample_df["File Path"].apply(
            lambda p: str(data_dir / p) if not Path(str(p)).is_absolute() else p
        )

    pet_feature_cols = [col for col in pet_df.columns if col != "Image Data ID"]
    clinical_feature_cols = [
        col for col in clinical_df.columns
        if col not in {"Image Data ID", "subject", "visit"}
    ]
    return sample_df, pet_feature_cols, clinical_feature_cols


# OASIS join key shared by all four CSVs
_OASIS_JOIN_KEY = ["OASISID", "OASIS_session_label"]

# Clinical columns with a clear 1-to-1 ADNI equivalent (kept by name, OASIS naming preserved).
# Dropped: CBSTROKE/CBTIA/CBOTHR/PD/PDOTHR/SEIZURES/TRAUMx/NCOTHR (neurological – OASIS-only)
#          CVxxx (cardiovascular sub-items – ADNI aggregates all into one MH4CARD)
#          DIABETES (ADNI aggregates with other endocrine into MH9ENDO)
_OASIS_CLINICAL_KEEP = [
    "INSEX",     # ↔ PTGENDER
    "INRACE",    # ↔ PTRACCAT
    "INHISP",    # ↔ PTETHCAT
    "INDEPEND",  # ↔ PTHOME
    "MARISTAT",  # ↔ PTMARRY
    "PSYCDIS",   # ↔ MHPSYCH
    "ALCOHOL",   # ↔ MH14ALCH
    "ABUSOTHR",  # ↔ MH15DRUG
    "TOBAC100",  # ↔ MH16SMOK
    "VISION",    # ↔ NXVISUAL
    "HEARING",   # ↔ NXAUDITO
    "WEIGHT",    # ↔ VSWEIGHT
    "BPSYS",     # ↔ VSBPSYS
    "BPDIAS",    # ↔ VSBPDIA
    "HRATE",     # ↔ VSPULSE
    "MOMLIV",    # ↔ FHQMOM
    "MOMDEM",    # ↔ FHQMOMAD
    "DADLIV",    # ↔ FHQDAD
    "DADDEM",    # ↔ FHQDADAD
    "SIB1LIV",   # ↔ FHQSIB
    "SIB1DEM",   # ↔ FHQSIBD
]

# Default path for the OASIS age/diagnosis file (contains "age at visit" per session).
_OASIS_DIAGNOSIS_CSV = (P.THESIS_DATA / "data_aibl_oasis/data/oasis/diagnosis_with_labels.csv")


def load_oasis_sample_table(data_dir, diagnosis_csv=None):
    """Load and merge the four OASIS-3 CSV files from data_dir.

    Duplicates: each CSV has 633 rows but only 505 unique session pairs.
    Feature CSVs (clinical/mri/pet) may have different feature values for the
    same session (e.g. two PET acquisitions at the same visit), so numeric
    features are averaged across duplicate sessions.
    The mapping CSV has a small number of conflicting-label sessions; the first
    occurrence is kept after dropping exact duplicates.

    Clinical columns are filtered to _OASIS_CLINICAL_KEEP (those with a clear
    1-to-1 ADNI equivalent). Age is joined from diagnosis_csv when available.

    Returns:
        sample_df            - one row per unique session
        pet_feature_cols     - list of PET column names
        mri_feature_cols     - list of MRI column names
        clinical_feature_cols - list of clinical column names
    """
    data_dir = Path(data_dir)
    cli = pd.read_csv(data_dir / "clinical_features_clean.csv")
    mri = pd.read_csv(data_dir / "mri_features_clean.csv")
    pet = pd.read_csv(data_dir / "pet_features_clean.csv")
    mp  = pd.read_csv(data_dir / "image_data_id_subject_visit_mapping_clean.csv")

    def _agg_features(df):
        feat_cols = [c for c in df.columns if c not in _OASIS_JOIN_KEY]
        num_cols  = df[feat_cols].select_dtypes(include="number").columns.tolist()
        cat_cols  = [c for c in feat_cols if c not in num_cols]
        agg = {c: "mean" for c in num_cols}
        agg.update({c: "first" for c in cat_cols})
        return df.groupby(_OASIS_JOIN_KEY, sort=False).agg(agg).reset_index()

    cli = _agg_features(cli)
    mri = _agg_features(mri)
    pet = _agg_features(pet)
    mp  = mp.drop_duplicates().drop_duplicates(subset=_OASIS_JOIN_KEY, keep="first")

    # Join age at visit (↔ ADNI entry_age) from external diagnosis CSV, unless clinical_features_clean.csv
    # already carries it (it now does for the packaged OASIS data -- age_at_visit was merged in and
    # written back to disk directly, per clinical_feature_mapping.csv's own documented join rule, so
    # every session has a value without needing this runtime merge). Re-merging on top of an
    # already-present column would silently rename both to age_at_visit_x/_y and break the
    # "age_at_visit" in cli.columns check below.
    if "age_at_visit" not in cli.columns:
        diag_path = Path(diagnosis_csv) if diagnosis_csv is not None else _OASIS_DIAGNOSIS_CSV
        if diag_path.exists():
            diag = pd.read_csv(diag_path, usecols=["OASISID", "OASIS_session_label", "age at visit"])
            diag = diag.rename(columns={"age at visit": "age_at_visit"})
            diag_agg = diag.groupby(_OASIS_JOIN_KEY, sort=False)["age_at_visit"].mean().reset_index()
            cli = cli.merge(diag_agg, on=_OASIS_JOIN_KEY, how="left")

    # Keep only clinical columns with a clear ADNI equivalent.
    keep = [c for c in _OASIS_CLINICAL_KEEP if c in cli.columns]
    if "age_at_visit" in cli.columns:
        keep = ["age_at_visit"] + keep
    cli = cli[_OASIS_JOIN_KEY + keep]

    sample_df = (
        mp
        .merge(cli, on=_OASIS_JOIN_KEY, how="inner")
        .merge(mri, on=_OASIS_JOIN_KEY, how="inner")
        .merge(pet, on=_OASIS_JOIN_KEY, how="inner")
        .reset_index(drop=True)
    )

    clinical_feature_cols = [c for c in cli.columns if c not in _OASIS_JOIN_KEY]
    mri_feature_cols      = [c for c in mri.columns if c not in _OASIS_JOIN_KEY]
    pet_feature_cols      = [c for c in pet.columns if c not in _OASIS_JOIN_KEY]

    return sample_df, pet_feature_cols, mri_feature_cols, clinical_feature_cols


class ADNIMultimodalDataset(Dataset):
    """PyTorch Dataset with PET, clinical, MRI aseg.stats, and diagnosis label."""

    def __init__(
        self,
        sample_df,
        pet_feature_cols,
        clinical_feature_cols,
        label_map,
        preload_mri=True,
        missing_value=0.0,
    ):
        self.df = sample_df.reset_index(drop=True).copy()
        self.pet_feature_cols = list(pet_feature_cols)
        self.clinical_feature_cols = list(clinical_feature_cols)
        self.label_map = label_map
        self.preload_mri = preload_mri
        self.missing_value = missing_value

        unknown_labels = sorted(set(self.df["Diagnosis"].astype(str)) - set(self.label_map))
        if unknown_labels:
            raise ValueError(f"Unknown labels found: {unknown_labels}")

        missing_paths = [p for p in self.df["File Path"] if not Path(str(p)).exists()]
        if missing_paths:
            raise FileNotFoundError(f"Missing aseg.stats files, first one: {missing_paths[0]}")

        mri_dicts = [parse_aseg_stats(path) for path in self.df["File Path"]]
        self.mri_feature_cols = sorted({key for d in mri_dicts for key in d.keys()})

        if self.preload_mri:
            self.mri_matrix = np.array(
                [
                    [to_float(d.get(col), self.missing_value) for col in self.mri_feature_cols]
                    for d in mri_dicts
                ],
                dtype=np.float32,
            )
        else:
            self.mri_matrix = None

        pet_numeric = self.df[self.pet_feature_cols].apply(pd.to_numeric, errors="coerce")
        self.pet_matrix = pet_numeric.fillna(self.missing_value).to_numpy(dtype=np.float32)

        clinical_numeric = self.df[self.clinical_feature_cols].apply(pd.to_numeric, errors="coerce")
        self.clinical_missing_mask = clinical_numeric.isna().to_numpy(dtype=np.float32)
        self.clinical_matrix = clinical_numeric.fillna(self.missing_value).to_numpy(dtype=np.float32)
        self.clinical_missing_count = self.clinical_missing_mask.sum(axis=1).astype(np.int64)

        self.labels = self.df["Diagnosis"].map(self.label_map).to_numpy(dtype=np.int64)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        if self.mri_matrix is None:
            mri_dict = parse_aseg_stats(row["File Path"])
            mri_values = [
                to_float(mri_dict.get(col), self.missing_value)
                for col in self.mri_feature_cols
            ]
            mri_tensor = torch.tensor(mri_values, dtype=torch.float32)
        else:
            mri_tensor = torch.from_numpy(self.mri_matrix[index])

        return {
            "image_data_id": row["Image Data ID"],
            "subject": row["Subject"],
            "visit": row["VISCODE"],
            "diagnosis_label": row["Diagnosis"],
            "label_code": torch.tensor(self.labels[index], dtype=torch.long),
            "pet_features": torch.from_numpy(self.pet_matrix[index]),
            "clinical_features": torch.from_numpy(self.clinical_matrix[index]),
            "clinical_missing_mask": torch.from_numpy(self.clinical_missing_mask[index]),
            "clinical_missing_count": torch.tensor(
                self.clinical_missing_count[index], dtype=torch.long
            ),
            "mri_aseg_features": mri_tensor,
        }


class OASISMultimodalDataset(Dataset):
    """PyTorch Dataset for OASIS-3 PET, MRI (CSV), and clinical features.

    Returns the same batch-dict keys as ADNIMultimodalDataset so that
    train.py works with either dataset without modification.
    """

    def __init__(
        self,
        sample_df,
        pet_feature_cols,
        mri_feature_cols,
        clinical_feature_cols,
        label_map,
        missing_value=0.0,
    ):
        self.df = sample_df.reset_index(drop=True).copy()
        self.pet_feature_cols      = list(pet_feature_cols)
        self.mri_feature_cols      = list(mri_feature_cols)
        self.clinical_feature_cols = list(clinical_feature_cols)
        self.label_map             = label_map
        self.missing_value         = missing_value

        unknown = sorted(set(self.df["DIAGNOSIS"].astype(str)) - set(self.label_map))
        if unknown:
            raise ValueError(f"Unknown DIAGNOSIS values in data: {unknown}")

        pet_numeric = self.df[self.pet_feature_cols].apply(pd.to_numeric, errors="coerce")
        self.pet_matrix = pet_numeric.fillna(missing_value).to_numpy(dtype=np.float32)

        mri_numeric = self.df[self.mri_feature_cols].apply(pd.to_numeric, errors="coerce")
        self.mri_matrix = mri_numeric.fillna(missing_value).to_numpy(dtype=np.float32)

        clinical_numeric = self.df[self.clinical_feature_cols].apply(pd.to_numeric, errors="coerce")
        self.clinical_missing_mask  = clinical_numeric.isna().to_numpy(dtype=np.float32)
        self.clinical_matrix        = clinical_numeric.fillna(missing_value).to_numpy(dtype=np.float32)
        self.clinical_missing_count = self.clinical_missing_mask.sum(axis=1).astype(np.int64)

        self.labels = self.df["DIAGNOSIS"].map(label_map).to_numpy(dtype=np.int64)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        return {
            "subject":                row["OASISID"],
            "visit":                  row["OASIS_session_label"],
            "diagnosis_label":        str(row["DIAGNOSIS"]),
            "label_code":             torch.tensor(self.labels[index], dtype=torch.long),
            "pet_features":           torch.from_numpy(self.pet_matrix[index]),
            "mri_aseg_features":      torch.from_numpy(self.mri_matrix[index]),
            "clinical_features":      torch.from_numpy(self.clinical_matrix[index]),
            "clinical_missing_mask":  torch.from_numpy(self.clinical_missing_mask[index]),
            "clinical_missing_count": torch.tensor(
                int(self.clinical_missing_count[index]), dtype=torch.long
            ),
        }


class TableMultimodalDataset(OASISMultimodalDataset):
    """Dataset for packages written by data_processing/build_mrifree_packages.py (dataset="table").

    data_dir holds samples.csv (one row per sample) and feature_columns.json (which columns are
    clinical / MRI / PET). PET and MRI gaps are kept as NaN so that standardisation can fill them
    with the train-fold mean; clinical gaps use the usual missing mask.
    """

    def __init__(self, sample_df, pet_feature_cols, mri_feature_cols, clinical_feature_cols,
                 label_map, missing_value=0.0, subject_col="subject", visit_col="visit",
                 label_col="DIAGNOSIS"):
        df = sample_df.rename(columns={subject_col: "OASISID", visit_col: "OASIS_session_label",
                                       label_col: "DIAGNOSIS"})
        super().__init__(df, pet_feature_cols, mri_feature_cols, clinical_feature_cols,
                         label_map, missing_value=missing_value)
        self.pet_matrix = self.df[self.pet_feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        self.mri_matrix = self.df[self.mri_feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)

    def fill_remaining_nan(self, value=0.0):
        self.pet_matrix = np.nan_to_num(self.pet_matrix, nan=value)
        self.mri_matrix = np.nan_to_num(self.mri_matrix, nan=value)


def _build_table_sample_and_dataset(data_dir, label_map, missing_value=0.0):
    data_dir = Path(data_dir)
    spec = json.loads((data_dir / "feature_columns.json").read_text())
    sample_df = pd.read_csv(data_dir / "samples.csv", low_memory=False)
    sample_df = _filter_by_label_map(sample_df, label_map, spec.get("label_col", "DIAGNOSIS"))
    ds = TableMultimodalDataset(
        sample_df, spec["pet"], spec["mri"], spec["clinical"], label_map,
        missing_value=missing_value, subject_col=spec.get("subject_col", "subject"),
        visit_col=spec.get("visit_col", "visit"), label_col=spec.get("label_col", "DIAGNOSIS"),
    )
    return ds, ds.df


class AIBLMultimodalDataset(Dataset):
    """PyTorch Dataset for AIBL PET, clinical, and MRI (NetworkX graph pkl) features.

    Identical interface to ADNIMultimodalDataset; only MRI loading differs —
    uses parse_graph_mri() instead of parse_aseg_stats().
    """

    def __init__(
        self,
        sample_df,
        pet_feature_cols,
        clinical_feature_cols,
        label_map,
        preload_mri=True,
        missing_value=0.0,
    ):
        self.df = sample_df.reset_index(drop=True).copy()
        self.pet_feature_cols      = list(pet_feature_cols)
        self.clinical_feature_cols = list(clinical_feature_cols)
        self.label_map   = label_map
        self.preload_mri = preload_mri
        self.missing_value = missing_value

        unknown_labels = sorted(set(self.df["Diagnosis"].astype(str)) - set(self.label_map))
        if unknown_labels:
            raise ValueError(f"Unknown labels found: {unknown_labels}")

        missing_paths = [p for p in self.df["File Path"] if not Path(str(p)).exists()]
        if missing_paths:
            raise FileNotFoundError(f"Missing AIBL MRI files, first one: {missing_paths[0]}")

        mri_dicts = [_parse_aibl_mri(path) for path in self.df["File Path"]]
        self.mri_feature_cols = sorted({key for d in mri_dicts for key in d.keys()})

        if self.preload_mri:
            self.mri_matrix = np.array(
                [
                    [to_float(d.get(col), self.missing_value) for col in self.mri_feature_cols]
                    for d in mri_dicts
                ],
                dtype=np.float32,
            )
        else:
            self.mri_matrix = None

        pet_numeric = self.df[self.pet_feature_cols].apply(pd.to_numeric, errors="coerce")
        self.pet_matrix = pet_numeric.fillna(self.missing_value).to_numpy(dtype=np.float32)

        clinical_numeric = self.df[self.clinical_feature_cols].apply(pd.to_numeric, errors="coerce")
        self.clinical_missing_mask  = clinical_numeric.isna().to_numpy(dtype=np.float32)
        self.clinical_matrix        = clinical_numeric.fillna(self.missing_value).to_numpy(dtype=np.float32)
        self.clinical_missing_count = self.clinical_missing_mask.sum(axis=1).astype(np.int64)

        self.labels = self.df["Diagnosis"].map(self.label_map).to_numpy(dtype=np.int64)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        if self.mri_matrix is None:
            mri_dict = _parse_aibl_mri(row["File Path"])
            mri_values = [
                to_float(mri_dict.get(col), self.missing_value)
                for col in self.mri_feature_cols
            ]
            mri_tensor = torch.tensor(mri_values, dtype=torch.float32)
        else:
            mri_tensor = torch.from_numpy(self.mri_matrix[index])

        return {
            "image_data_id":          row["Image Data ID"],
            "subject":                str(row["Subject"]),
            "visit":                  row["VISCODE"],
            "diagnosis_label":        row["Diagnosis"],
            "label_code":             torch.tensor(self.labels[index], dtype=torch.long),
            "pet_features":           torch.from_numpy(self.pet_matrix[index]),
            "clinical_features":      torch.from_numpy(self.clinical_matrix[index]),
            "clinical_missing_mask":  torch.from_numpy(self.clinical_missing_mask[index]),
            "clinical_missing_count": torch.tensor(
                self.clinical_missing_count[index], dtype=torch.long
            ),
            "mri_aseg_features":      mri_tensor,
        }


def make_subject_stratified_split(
    df,
    subject_col="Subject",
    label_col="Diagnosis",
    train_ratio=0.70,
    val_ratio=0.20,
    test_ratio=0.10,
    seed=42,
):
    """Create a subject-level 70/20/10 split with approximate label balance."""
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-8:
        raise ValueError("Split ratios must sum to 1.0")

    rng = np.random.default_rng(seed)
    split_names = ["train", "val", "test"]
    labels = sorted(df[label_col].dropna().astype(str).unique().tolist())
    split_indices = {name: [] for name in split_names}

    subject_infos = []
    for subject, group in df.groupby(subject_col, sort=False):
        label_counts = group[label_col].astype(str).value_counts()
        primary_label = label_counts.sort_values(ascending=False).index[0]
        subject_infos.append(
            {
                "subject": subject,
                "primary_label": primary_label,
                "n_rows": len(group),
                "indices": group.index.to_list(),
            }
        )

    for label in labels:
        group = [info for info in subject_infos if info["primary_label"] == label]
        rng.shuffle(group)

        total_rows_for_label = sum(info["n_rows"] for info in group)
        train_target = train_ratio * total_rows_for_label
        val_target = val_ratio * total_rows_for_label

        train_rows = 0
        val_rows = 0
        for info in group:
            if train_rows < train_target:
                split_indices["train"].extend(info["indices"])
                train_rows += info["n_rows"]
            elif val_rows < val_target:
                split_indices["val"].extend(info["indices"])
                val_rows += info["n_rows"]
            else:
                split_indices["test"].extend(info["indices"])

    for name in split_names:
        idx = np.array(split_indices[name], dtype=int)
        rng.shuffle(idx)
        split_indices[name] = idx.tolist()

    subject_sets = {
        name: set(df.iloc[split_indices[name]][subject_col].astype(str))
        for name in split_names
    }
    assert subject_sets["train"].isdisjoint(subject_sets["val"])
    assert subject_sets["train"].isdisjoint(subject_sets["test"])
    assert subject_sets["val"].isdisjoint(subject_sets["test"])

    return split_indices, subject_sets, labels


def make_subject_kfold_splits(
    df,
    n_splits=5,
    subject_col="Subject",
    label_col="Diagnosis",
    val_ratio=0.2,
    seed=42,
):
    """Create subject-level stratified K-fold splits with train/val/test per fold.

    Uses StratifiedGroupKFold so that:
    - Same subject never appears in both train and test
    - Label proportions are preserved in each fold

    For each fold, the non-test portion is further split into train/val
    using the same subject-level stratification (val_ratio of non-test).

    Returns:
        list of dicts, one per fold. Each dict has:
            "train", "val", "test": lists of row indices
            "subject_sets": dict of sets of subject IDs per split
            "labels": sorted list of unique label strings
    """
    rng = np.random.default_rng(seed)
    labels = sorted(df[label_col].dropna().astype(str).unique().tolist())

    subject_info = {}
    for subject, group in df.groupby(subject_col, sort=False):
        label_counts = group[label_col].astype(str).value_counts()
        primary_label = label_counts.sort_values(ascending=False).index[0]
        subject_info[str(subject)] = {
            "primary_label": primary_label,
            "indices": group.index.to_list(),
        }

    subjects = df[subject_col].astype(str).values
    primary_labels = np.array([subject_info[s]["primary_label"] for s in subjects])

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    all_folds = []
    for fold_idx, (trainval_idx, test_idx) in enumerate(
        sgkf.split(X=df, y=primary_labels, groups=subjects)
    ):
        test_subjects = set(df.iloc[test_idx][subject_col].astype(str))
        trainval_subjects = set(df.iloc[trainval_idx][subject_col].astype(str))

        # Iterate subject_info (insertion-ordered from the groupby above) rather
        # than the trainval_subjects set directly — Python randomizes str hash
        # seeds per process, so set iteration order (and thus the shuffle below)
        # would otherwise differ across runs even with the same --seed.
        tv_infos = [
            (subj, info)
            for subj, info in subject_info.items()
            if subj in trainval_subjects
        ]
        rng_fold = np.random.default_rng(seed + fold_idx)

        val_subjects = set()
        train_subjects = set()
        for label in labels:
            group = [s for s, info in tv_infos if info["primary_label"] == label]
            rng_fold.shuffle(group)
            n_val = max(1, int(len(group) * val_ratio))
            val_subjects.update(group[:n_val])
            train_subjects.update(group[n_val:])

        train_indices = [
            i for i in trainval_idx
            if str(df.iloc[i][subject_col]) in train_subjects
        ]
        val_indices = [
            i for i in trainval_idx
            if str(df.iloc[i][subject_col]) in val_subjects
        ]
        test_indices = test_idx.tolist()

        rng_fold.shuffle(train_indices)
        rng_fold.shuffle(val_indices)

        subject_sets = {
            "train": train_subjects,
            "val": val_subjects,
            "test": test_subjects,
        }
        assert train_subjects.isdisjoint(val_subjects)
        assert train_subjects.isdisjoint(test_subjects)
        assert val_subjects.isdisjoint(test_subjects)

        all_folds.append({
            "train": train_indices,
            "val": val_indices,
            "test": test_indices,
            "subject_sets": subject_sets,
            "labels": labels,
        })

    return all_folds


def _filter_by_label_map(df, label_map, label_col):
    """Drop rows whose label is not a key in label_map.

    Used for binary tasks (e.g. CN-vs-AD) that exclude a third class rather
    than folding it into the positive class. Must run before train/val/test
    split indices are computed, since those indices are positional against
    this dataframe's row order.
    """
    return df[df[label_col].astype(str).isin(label_map)].reset_index(drop=True)


def _build_oasis_sample_and_dataset(data_dir, label_map, missing_value=0.0):
    """Internal helper: load OASIS data and construct OASISMultimodalDataset."""
    sample_df, pet_cols, mri_cols, clinical_cols = load_oasis_sample_table(data_dir)
    sample_df = _filter_by_label_map(sample_df, label_map, "DIAGNOSIS")
    dataset = OASISMultimodalDataset(
        sample_df=sample_df,
        pet_feature_cols=pet_cols,
        mri_feature_cols=mri_cols,
        clinical_feature_cols=clinical_cols,
        label_map=label_map,
        missing_value=missing_value,
    )
    return dataset, sample_df


def _oasis_predefined_split(sample_df, val_ratio=0.2, seed=42):
    """Carve val out of the predefined train split; keep test as-is."""
    rng    = np.random.default_rng(seed)
    labels = sorted(sample_df["DIAGNOSIS"].dropna().astype(str).unique().tolist())

    train_df = sample_df[sample_df["split"] == "train"]
    test_idx = sample_df[sample_df["split"] == "test"].index.tolist()

    subject_infos = []
    for subject, group in train_df.groupby("OASISID", sort=False):
        primary = group["DIAGNOSIS"].astype(str).value_counts().index[0]
        subject_infos.append({
            "subject": subject,
            "primary_label": primary,
            "n_rows": len(group),
            "indices": group.index.tolist(),
        })

    train_idx, val_idx = [], []
    for label in labels:
        group = [info for info in subject_infos if info["primary_label"] == label]
        rng.shuffle(group)
        total = sum(info["n_rows"] for info in group)
        val_target = val_ratio * total
        val_rows = 0
        for info in group:
            if val_rows < val_target:
                val_idx.extend(info["indices"])
                val_rows += info["n_rows"]
            else:
                train_idx.extend(info["indices"])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    split_indices = {"train": train_idx, "val": val_idx, "test": test_idx}
    subject_sets = {
        name: set(sample_df.iloc[split_indices[name]]["OASISID"].astype(str))
        for name in ("train", "val", "test")
    }
    assert subject_sets["train"].isdisjoint(subject_sets["val"])
    assert subject_sets["train"].isdisjoint(subject_sets["test"])
    assert subject_sets["val"].isdisjoint(subject_sets["test"])
    return split_indices, subject_sets, labels


def build_datasets_kfold(
    label_map,
    n_splits=5,
    fold=0,
    val_ratio=0.2,
    missing_value=0.0,
    seed=42,
    dataset="adni",
    # ADNI-specific
    pet_csv=None,
    clinical_csv=None,
    mapping_csv=None,
    preload_mri=True,
    # OASIS-specific
    data_dir=None,
    normalize=False,
    pca_variance=None,
    fit_stats_on=("train",),
    feature_budget=None,
    feature_select="f_classif",
):
    """Build the full dataset plus subject-level train/val/test subsets for one fold.

    Set dataset="oasis" and pass data_dir to use OASIS-3 instead of ADNI.

    fit_stats_on names the splits whose rows normalisation, PCA and feature selection are
    fitted on. It exists for the refit-on-train+val protocol: once validation has been spent
    choosing the epoch, the final model is trained on train+val, and its preprocessing must be
    fitted on the same rows it trains on. It must never include "test".

    feature_budget caps how many PET and MRI columns survive, chosen by feature_select on
    those same rows. It is for the per-feature tokenizer, whose cost grows with the square of
    the token count. None disables it entirely.
    """
    if "test" in fit_stats_on:
        raise ValueError("fit_stats_on must not include 'test' — that is test leakage.")
    if dataset == "oasis":
        ds, sample_df = _build_oasis_sample_and_dataset(data_dir, label_map, missing_value)
        all_folds = make_subject_kfold_splits(
            sample_df, n_splits=n_splits, val_ratio=val_ratio, seed=seed,
            subject_col="OASISID", label_col="DIAGNOSIS",
        )
    elif dataset == "table":
        ds, sample_df = _build_table_sample_and_dataset(data_dir, label_map, missing_value)
        all_folds = make_subject_kfold_splits(
            sample_df, n_splits=n_splits, val_ratio=val_ratio, seed=seed,
            subject_col="OASISID", label_col="DIAGNOSIS",
        )
    elif dataset == "aibl":
        sample_df, pet_cols, clinical_cols = load_aibl_sample_table(data_dir)
        sample_df = _filter_by_label_map(sample_df, label_map, "Diagnosis")
        ds = AIBLMultimodalDataset(
            sample_df=sample_df,
            pet_feature_cols=pet_cols,
            clinical_feature_cols=clinical_cols,
            label_map=label_map,
            preload_mri=preload_mri,
            missing_value=missing_value,
        )
        all_folds = make_subject_kfold_splits(
            sample_df, n_splits=n_splits, val_ratio=val_ratio, seed=seed,
        )
    else:
        if data_dir is not None:
            sample_df, pet_cols, clinical_cols = load_adni_sample_table(data_dir)
        else:
            sample_df, pet_cols, clinical_cols = load_sample_table(pet_csv, clinical_csv, mapping_csv)
        sample_df = _filter_by_label_map(sample_df, label_map, "Diagnosis")
        ds = ADNIMultimodalDataset(
            sample_df=sample_df,
            pet_feature_cols=pet_cols,
            clinical_feature_cols=clinical_cols,
            label_map=label_map,
            preload_mri=preload_mri,
            missing_value=missing_value,
        )
        all_folds = make_subject_kfold_splits(
            sample_df, n_splits=n_splits, val_ratio=val_ratio, seed=seed,
        )

    fold_split = all_folds[fold]
    subsets = {
        "train": Subset(ds, fold_split["train"]),
        "val":   Subset(ds, fold_split["val"]),
        "test":  Subset(ds, fold_split["test"]),
    }
    split_info = {
        "fold": fold,
        "n_splits": n_splits,
        "indices": {k: fold_split[k] for k in ("train", "val", "test")},
        "subject_sets": fold_split["subject_sets"],
        "labels": fold_split["labels"],
        "sample_df": sample_df,
    }
    stat_indices = [i for split in fit_stats_on for i in fold_split[split]]
    split_info["fit_stats_on"] = tuple(fit_stats_on)
    if feature_budget:
        # Before normalisation: the discarded columns should not influence anything, and the
        # F statistic is scale-invariant, so the order of these two steps does not change
        # which columns are kept — it only avoids computing statistics for columns that are
        # about to be thrown away.
        split_info["feature_select_stats"] = _select_features_inplace(
            ds, stat_indices, feature_budget, feature_select
        )
    if normalize:
        norm_stats = _normalize_dataset_inplace(ds, stat_indices)
        split_info["norm_stats"] = norm_stats
    if pca_variance:
        # After normalisation, so components are computed on standardised features and one
        # high-variance column cannot dominate the basis purely because of its units.
        split_info["pca_stats"] = _pca_reduce_inplace(ds, stat_indices, pca_variance)
    if hasattr(ds, "fill_remaining_nan"):
        ds.fill_remaining_nan(missing_value)
    return ds, subsets, split_info


def build_dataloaders_kfold(
    label_map,
    n_splits=5,
    fold=0,
    val_ratio=0.2,
    batch_size=8,
    num_workers=0,
    shuffle_train=True,
    seed=42,
    dataset="adni",
    # ADNI-specific
    pet_csv=None,
    clinical_csv=None,
    mapping_csv=None,
    preload_mri=True,
    # OASIS-specific
    data_dir=None,
    normalize=False,
    pca_variance=None,
    fit_stats_on=("train",),
    feature_budget=None,
    feature_select="f_classif",
    **dataset_kwargs,
):
    """Build train/val/test DataLoaders for one fold of K-fold CV.

    Set dataset="oasis" and pass data_dir to use OASIS-3 instead of ADNI.
    """
    ds, subsets, split_info = build_datasets_kfold(
        label_map=label_map,
        n_splits=n_splits,
        fold=fold,
        val_ratio=val_ratio,
        seed=seed,
        dataset=dataset,
        pet_csv=pet_csv,
        clinical_csv=clinical_csv,
        mapping_csv=mapping_csv,
        preload_mri=preload_mri,
        data_dir=data_dir,
        normalize=normalize,
        pca_variance=pca_variance,
        fit_stats_on=fit_stats_on,
        feature_budget=feature_budget,
        feature_select=feature_select,
        **dataset_kwargs,
    )
    loaders = {
        "train": DataLoader(subsets["train"], batch_size=batch_size,
                            shuffle=shuffle_train, num_workers=num_workers),
        "val":   DataLoader(subsets["val"],   batch_size=batch_size,
                            shuffle=False,        num_workers=num_workers),
        "test":  DataLoader(subsets["test"],  batch_size=batch_size,
                            shuffle=False,        num_workers=num_workers),
    }
    return ds, subsets, loaders, split_info


def _pca_reduce_inplace(ds, train_indices, variance):
    """Replace PET and MRI features with their principal components.

    Motivation: these two blocks are highly redundant. On ADNI, PET's 708 columns carry
    95% of their variance in ~100 components; on AIBL, MRI's 12320 columns need only ~209.
    AIBL in particular has 13102 features against 311 training rows (42x more features than
    samples), the regime where a linear projection learned from scratch has little chance.

    Like _normalize_dataset_inplace, the decomposition is fit on TRAIN ROWS ONLY and then
    applied to every row, so no validation or test information leaks into the basis.

    Clinical features are deliberately left alone: they are only 22-37 columns, they are
    individually interpretable (age, sex, education, comorbidities), and they travel with a
    binary missing-value mask that principal components would smear together.

    Args:
        variance: fraction of variance to retain, e.g. 0.95. Components are chosen per
            modality, so the two blocks can end up with different widths.

    Returns a dict describing what each modality was reduced to.
    """
    from sklearn.decomposition import PCA

    train_idx = np.asarray(train_indices)
    stats = {}

    for name in ("pet_matrix", "mri_matrix"):
        matrix = getattr(ds, name, None)
        if matrix is None:
            continue
        original_dim = matrix.shape[1]
        # n_components must not exceed either dimension of the training block.
        max_components = min(len(train_idx), original_dim)
        pca = PCA(n_components=min(variance, 0.999999), svd_solver="full")
        pca.fit(matrix[train_idx])
        kept = min(pca.n_components_, max_components)

        reduced = pca.transform(matrix)[:, :kept].astype(np.float32)
        setattr(ds, name, reduced)
        stats[name.replace("_matrix", "")] = {
            "original_dim": int(original_dim),
            "reduced_dim": int(kept),
            "explained_variance": float(pca.explained_variance_ratio_[:kept].sum()),
        }

    return stats


def _select_features_inplace(ds, train_indices, k, method="f_classif"):
    """Keep only the k most informative PET and MRI columns, scored on train rows only.

    Written for the FT-Transformer tokenizer, which spends one token per feature: attention
    cost grows with the square of the total token count, and AIBL's MRI block alone is 12320
    columns (112 FreeSurfer regions x 110 values, unioned across subjects). A budget is what
    makes per-feature tokenisation runnable at all.

    Discarding columns is defensible here rather than merely convenient: the PCA ablation
    reduced AIBL from 42.1 to 1.1 features per sample and moved accuracy in 0 of 36
    comparisons, so this data has far more columns than it has usable signal.

    Same contract as _pca_reduce_inplace and _normalize_dataset_inplace — fit on
    train_indices, apply to every row — and the same exemption for clinical, which is 22-37
    interpretable columns travelling with a missing-value mask that must stay aligned.

    A modality with k or fewer columns is left untouched, so this is exactly a no-op wherever
    the budget is not binding.

    Args:
        k: columns to keep per modality.
        method: "f_classif" (ANOVA F, vectorised and instant) or "mutual_info"
            (mutual_info_classif, catches non-linear dependence but takes tens of seconds on
            AIBL's 12320 columns, times 60 folds).

    Returns a dict describing what each modality was cut to.
    """
    from sklearn.feature_selection import f_classif, mutual_info_classif

    train_idx = np.asarray(train_indices)
    labels = np.asarray(ds.labels)[train_idx]
    stats = {}

    for name in ("pet_matrix", "mri_matrix"):
        matrix = getattr(ds, name, None)
        if matrix is None:
            continue
        original_dim = matrix.shape[1]
        if original_dim <= k:
            stats[name.replace("_matrix", "")] = {
                "original_dim": int(original_dim),
                "kept_dim": int(original_dim),
                "selected": None,
            }
            continue

        train_block = matrix[train_idx]
        if np.isnan(train_block).any():
            # dataset="table" still carries NaN here (it is filled during standardisation, which
            # runs after this step): score the columns with gaps filled by the train-fold mean.
            observed = ~np.isnan(train_block)
            col_mean = np.where(observed, train_block, 0.0).sum(axis=0) / observed.sum(axis=0).clip(min=1)
            train_block = np.where(observed, train_block, col_mean)
        if method == "mutual_info":
            scores = mutual_info_classif(train_block, labels, random_state=0)
        else:
            scores, _ = f_classif(train_block, labels)
        # Constant columns give NaN (AIBL has ~330 that are structurally zero for most
        # subjects, from regions not present in every scan). They carry no signal, so they
        # sort last rather than propagating NaN through argsort.
        scores = np.nan_to_num(scores, nan=-np.inf, posinf=-np.inf, neginf=-np.inf)

        # Sorted so the kept columns stay in their original order — for AIBL that keeps each
        # region's 110-value block contiguous, and it makes the selection reproducible.
        keep = np.sort(np.argsort(scores)[::-1][:k])
        setattr(ds, name, np.ascontiguousarray(matrix[:, keep]))
        stats[name.replace("_matrix", "")] = {
            "original_dim": int(original_dim),
            "kept_dim": int(len(keep)),
            "selected": keep.astype(np.int32),
        }

    return stats


def _normalize_dataset_inplace(ds, train_indices):
    """Z-score normalize PET, MRI, and clinical matrices using train-set statistics.

    Fitted on train_indices only; the same parameters are applied to the full
    dataset so val/test are transformed consistently. Clinical missing positions
    (clinical_missing_mask == 1) are reset to 0.0 after normalization to preserve
    the missing-value sentinel that the model relies on.

    Returns a norm_stats dict suitable for saving in checkpoints.
    """
    train_idx = np.asarray(train_indices)

    def fit_transform(matrix, train_rows):
        if np.isnan(matrix).any():
            # dataset="table" keeps PET/MRI gaps as NaN: fit on observed train values, then
            # fill the gaps with 0, which is the train-fold mean after standardisation.
            mean = np.nan_to_num(np.nanmean(train_rows, axis=0), nan=0.0)
            std = np.nan_to_num(np.nanstd(train_rows, axis=0), nan=1.0).clip(min=1e-8)
            out = np.nan_to_num((matrix - mean) / std, nan=0.0)
            return out.astype(np.float32), mean.astype(np.float32), std.astype(np.float32)
        mean = train_rows.mean(axis=0)
        std = train_rows.std(axis=0).clip(min=1e-8)
        return ((matrix - mean) / std).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)

    pet_norm, pet_mean, pet_std = fit_transform(ds.pet_matrix, ds.pet_matrix[train_idx])
    ds.pet_matrix = pet_norm

    if ds.mri_matrix is not None:
        mri_norm, mri_mean, mri_std = fit_transform(ds.mri_matrix, ds.mri_matrix[train_idx])
        ds.mri_matrix = mri_norm
    else:
        mri_mean = mri_std = None

    # Clinical: compute stats from non-missing train values per feature
    train_clin = ds.clinical_matrix[train_idx]
    train_mask = ds.clinical_missing_mask[train_idx]
    clin_mean = np.zeros(train_clin.shape[1], dtype=np.float32)
    clin_std  = np.ones(train_clin.shape[1],  dtype=np.float32)
    for j in range(train_clin.shape[1]):
        observed = train_clin[train_mask[:, j] == 0, j]
        if len(observed) > 0:
            clin_mean[j] = observed.mean()
        if len(observed) > 1:
            clin_std[j] = max(float(observed.std()), 1e-8)

    clin_norm = ((ds.clinical_matrix - clin_mean) / clin_std).astype(np.float32)
    clin_norm[ds.clinical_missing_mask == 1] = 0.0  # restore missing sentinel
    ds.clinical_matrix = clin_norm

    return {
        "pet":      {"mean": pet_mean,  "std": pet_std},
        "mri":      {"mean": mri_mean,  "std": mri_std},
        "clinical": {"mean": clin_mean, "std": clin_std},
    }


def build_datasets(
    label_map,
    missing_value=0.0,
    seed=42,
    dataset="adni",
    normalize=False,
    # ADNI-specific
    pet_csv=None,
    clinical_csv=None,
    mapping_csv=None,
    preload_mri=True,
    # OASIS-specific
    data_dir=None,
    oasis_use_predefined=True,
    val_ratio=0.2,
):
    """Build the full dataset plus subject-level train/val/test subsets.

    Set dataset="oasis" and pass data_dir to use OASIS-3 instead of ADNI.
    For OASIS, oasis_use_predefined=True (default) uses the split column in the
    mapping CSV; set to False for a fresh random 70/20/10 split.
    """
    if dataset == "oasis":
        ds, sample_df = _build_oasis_sample_and_dataset(data_dir, label_map, missing_value)
        if oasis_use_predefined:
            split_indices, subject_sets, labels = _oasis_predefined_split(
                sample_df, val_ratio=val_ratio, seed=seed,
            )
        else:
            split_indices, subject_sets, labels = make_subject_stratified_split(
                sample_df, subject_col="OASISID", label_col="DIAGNOSIS", seed=seed,
            )
    elif dataset == "aibl":
        sample_df, pet_cols, clinical_cols = load_aibl_sample_table(data_dir)
        sample_df = _filter_by_label_map(sample_df, label_map, "Diagnosis")
        ds = AIBLMultimodalDataset(
            sample_df=sample_df,
            pet_feature_cols=pet_cols,
            clinical_feature_cols=clinical_cols,
            label_map=label_map,
            preload_mri=preload_mri,
            missing_value=missing_value,
        )
        split_indices, subject_sets, labels = make_subject_stratified_split(
            sample_df, seed=seed,
        )
    else:
        if data_dir is not None:
            sample_df, pet_cols, clinical_cols = load_adni_sample_table(data_dir)
        else:
            sample_df, pet_cols, clinical_cols = load_sample_table(pet_csv, clinical_csv, mapping_csv)
        sample_df = _filter_by_label_map(sample_df, label_map, "Diagnosis")
        ds = ADNIMultimodalDataset(
            sample_df=sample_df,
            pet_feature_cols=pet_cols,
            clinical_feature_cols=clinical_cols,
            label_map=label_map,
            preload_mri=preload_mri,
            missing_value=missing_value,
        )
        split_indices, subject_sets, labels = make_subject_stratified_split(
            sample_df, seed=seed,
        )

    norm_stats = None
    if normalize:
        norm_stats = _normalize_dataset_inplace(ds, split_indices["train"])

    subsets = {
        "train": Subset(ds, split_indices["train"]),
        "val":   Subset(ds, split_indices["val"]),
        "test":  Subset(ds, split_indices["test"]),
    }
    split_info = {
        "indices":      split_indices,
        "subject_sets": subject_sets,
        "labels":       labels,
        "sample_df":    sample_df,
        "norm_stats":   norm_stats,
    }
    return ds, subsets, split_info


def build_dataloaders(
    label_map,
    batch_size=8,
    num_workers=0,
    shuffle_train=True,
    seed=42,
    dataset="adni",
    normalize=False,
    # ADNI-specific
    pet_csv=None,
    clinical_csv=None,
    mapping_csv=None,
    preload_mri=True,
    # OASIS-specific
    data_dir=None,
    oasis_use_predefined=True,
    val_ratio=0.2,
    **dataset_kwargs,
):
    """Build train/val/test DataLoaders.

    Set dataset="oasis" and pass data_dir to use OASIS-3 instead of ADNI.
    Pass normalize=True to z-score each modality using train-set statistics.
    """
    ds, subsets, split_info = build_datasets(
        label_map=label_map,
        seed=seed,
        dataset=dataset,
        normalize=normalize,
        pet_csv=pet_csv,
        clinical_csv=clinical_csv,
        mapping_csv=mapping_csv,
        preload_mri=preload_mri,
        data_dir=data_dir,
        oasis_use_predefined=oasis_use_predefined,
        val_ratio=val_ratio,
        **dataset_kwargs,
    )
    loaders = {
        "train": DataLoader(subsets["train"], batch_size=batch_size,
                            shuffle=shuffle_train, num_workers=num_workers),
        "val":   DataLoader(subsets["val"],   batch_size=batch_size,
                            shuffle=False,        num_workers=num_workers),
        "test":  DataLoader(subsets["test"],  batch_size=batch_size,
                            shuffle=False,        num_workers=num_workers),
    }
    return ds, subsets, loaders, split_info


if __name__ == "__main__":
    label_map = {"CN": 0, "MCI": 1, "AD": 2}

    # ------------------------------------------------------------------ ADNI
    adni_dir  = P.THESIS_ADNI_TABLES
    pet_csv     = adni_dir / "pet_features_clean.csv"
    clinical_csv = adni_dir / "clinical_features_clean.csv"
    mapping_csv  = adni_dir / "image_data_id_subject_visit_mapping_clean.csv"

    print("=" * 50)
    print("ADNI — single split")
    print("=" * 50)
    dataset, subsets, loaders, split_info = build_dataloaders(
        dataset="adni",
        pet_csv=pet_csv, clinical_csv=clinical_csv, mapping_csv=mapping_csv,
        label_map=label_map, batch_size=8, seed=42,
    )
    batch = next(iter(loaders["train"]))
    print("Dataset size:", len(dataset))
    print("Train/val/test:", len(subsets["train"]), len(subsets["val"]), len(subsets["test"]))
    print("PET:", batch["pet_features"].shape)
    print("Clinical:", batch["clinical_features"].shape)
    print("MRI aseg:", batch["mri_aseg_features"].shape)
    print("Label:", batch["label_code"].shape)

    print("\n" + "=" * 50)
    print("ADNI — 5-fold CV")
    print("=" * 50)
    sample_df, _, _ = load_sample_table(pet_csv, clinical_csv, mapping_csv)
    for fold_idx, fold in enumerate(make_subject_kfold_splits(sample_df, n_splits=5, seed=42)):
        lstr = ", ".join(
            f"{k}:{v}" for k, v in sample_df.iloc[fold["test"]]["Diagnosis"].value_counts().items()
        )
        print(
            f"  Fold {fold_idx}: "
            f"train={len(fold['train'])}({len(fold['subject_sets']['train'])}subj) "
            f"val={len(fold['val'])}({len(fold['subject_sets']['val'])}subj) "
            f"test={len(fold['test'])}({len(fold['subject_sets']['test'])}subj) "
            f"| {lstr}"
        )

    # ----------------------------------------------------------------- OASIS
    oasis_dir = (P.THESIS_DATA / "oasis_pet_clinical_aseg_package")

    print("\n" + "=" * 50)
    print("OASIS — single split (predefined)")
    print("=" * 50)
    dataset, subsets, loaders, split_info = build_dataloaders(
        dataset="oasis",
        data_dir=oasis_dir,
        label_map=label_map, batch_size=16, seed=42,
    )
    batch = next(iter(loaders["train"]))
    print("Dataset size:", len(dataset))
    print("Train/val/test:", len(subsets["train"]), len(subsets["val"]), len(subsets["test"]))
    print("PET:", batch["pet_features"].shape)
    print("Clinical:", batch["clinical_features"].shape)
    print("MRI aseg:", batch["mri_aseg_features"].shape)
    print("Label:", batch["label_code"].shape, batch["label_code"].unique().tolist())

    print("\n" + "=" * 50)
    print("OASIS — 5-fold CV")
    print("=" * 50)
    oasis_df, _, _, _ = load_oasis_sample_table(oasis_dir)
    for fold_idx, fold in enumerate(
        make_subject_kfold_splits(oasis_df, n_splits=5, seed=42,
                                  subject_col="OASISID", label_col="DIAGNOSIS")
    ):
        lstr = ", ".join(
            f"{k}:{v}" for k, v in oasis_df.iloc[fold["test"]]["DIAGNOSIS"].value_counts().items()
        )
        print(
            f"  Fold {fold_idx}: "
            f"train={len(fold['train'])}({len(fold['subject_sets']['train'])}subj) "
            f"val={len(fold['val'])}({len(fold['subject_sets']['val'])}subj) "
            f"test={len(fold['test'])}({len(fold['subject_sets']['test'])}subj) "
            f"| {lstr}"
        )

    # ------------------------------------------------------------------ AIBL
    aibl_dir = (P.THESIS_DATA / "aibl_pet_clinical_aseg_package")

    print("\n" + "=" * 50)
    print("AIBL — single split")
    print("=" * 50)
    dataset, subsets, loaders, split_info = build_dataloaders(
        dataset="aibl",
        data_dir=aibl_dir,
        label_map=label_map, batch_size=16, seed=42,
    )
    batch = next(iter(loaders["train"]))
    print("Dataset size:", len(dataset))
    print("Train/val/test:", len(subsets["train"]), len(subsets["val"]), len(subsets["test"]))
    print("PET:", batch["pet_features"].shape)
    print("Clinical:", batch["clinical_features"].shape)
    print("MRI graph:", batch["mri_aseg_features"].shape)
    print("Label:", batch["label_code"].shape, batch["label_code"].unique().tolist())

    print("\n" + "=" * 50)
    print("AIBL — 5-fold CV")
    print("=" * 50)
    aibl_df, _, _ = load_aibl_sample_table(aibl_dir)
    for fold_idx, fold in enumerate(make_subject_kfold_splits(aibl_df, n_splits=5, seed=42)):
        lstr = ", ".join(
            f"{k}:{v}" for k, v in aibl_df.iloc[fold["test"]]["Diagnosis"].value_counts().items()
        )
        print(
            f"  Fold {fold_idx}: "
            f"train={len(fold['train'])}({len(fold['subject_sets']['train'])}subj) "
            f"val={len(fold['val'])}({len(fold['subject_sets']['val'])}subj) "
            f"test={len(fold['test'])}({len(fold['subject_sets']['test'])}subj) "
            f"| {lstr}"
        )
