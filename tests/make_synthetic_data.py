"""Write synthetic model-ready packages for testing the code without the cohort data.

The packages have exactly the format of data/mrifree_pet_packages/<cohort>_notracer (same column names,
same numbers of clinical / MRI / PET features per cohort, same files), but every value is random noise
with a small class-dependent shift. They contain no information from any participant.

    python tests/make_synthetic_data.py                 # writes data/synthetic/<cohort>_notracer
    python tests/make_synthetic_data.py --out DIR --subjects 120

Use them by pointing GUIDE_PACKAGES at the folder, e.g.
    GUIDE_PACKAGES=data/synthetic python experiments/journal_mrifree/smoke_test_mrifree_pipeline.py --out /tmp/smoke
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").is_file())))
import paths as P  # noqa: E402

COHORTS = ["adni", "aibl", "nacc", "oasis"]
LABELS = ["CN", "MCI", "AD"]


def make(cohort, spec, out, n_subjects, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_subjects):
        dx = LABELS[s % 3]
        shift = {"CN": 0.0, "MCI": 0.5, "AD": 1.0}[dx]
        for v in range(1 + (s % 4 == 0)):                  # a quarter of the subjects have two visits
            r = {spec["subject_col"]: f"SYN_{cohort}_{s:04d}", spec["visit_col"]: f"V{v}",
                 "pet_id": f"P{s:04d}{v}", "mri_id": f"M{s:04d}{v}", "tracer": "SYN",
                 spec["label_col"]: dx}
            rows.append((r, shift))
    n = len(rows)
    frame = pd.DataFrame([r for r, _ in rows])
    shift = np.array([sh for _, sh in rows])[:, None]
    for key, scale in (("clinical", 1.0), ("mri", 1.0), ("pet", 0.1)):
        cols = spec[key]
        x = rng.normal(0, scale, (n, len(cols)))
        x[:, : max(1, len(cols) // 10)] += shift * scale  # a tenth of the features carry the label
        if key == "pet":
            x += 1.2                                       # SUVR-like range
        block = pd.DataFrame(x, columns=cols)
        if key == "clinical":
            block = block.mask(rng.random(block.shape) < 0.05)   # some missing clinical values
        frame = pd.concat([frame, block], axis=1)
    d = out / f"{cohort}_notracer"
    d.mkdir(parents=True, exist_ok=True)
    frame.to_csv(d / "samples.csv", index=False)
    (d / "feature_columns.json").write_text(json.dumps(spec, indent=1))
    (d / "dropped_columns.json").write_text("{}")
    counts = frame[spec["label_col"]].value_counts().to_dict()
    (d / "stats.json").write_text(json.dumps({
        "cohort": f"synthetic {cohort}", "samples": n, "subjects": n_subjects, "diagnosis": counts,
        "tracer": {"SYN": n}, "n_clinical": len(spec["clinical"]), "n_mri": len(spec["mri"]),
        "n_pet_suvr": len(spec["pet"]), "n_tracer_onehot": 0}, indent=1))
    print(f"{d}: {n} samples, {n_subjects} subjects, {counts}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=P.SYNTHETIC)
    ap.add_argument("--subjects", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    for i, c in enumerate(COHORTS):
        # column names and feature counts are taken from the real package if it is present
        real = P.DATA / "mrifree_pet_packages" / f"{c}_notracer" / "feature_columns.json"
        if real.is_file():
            spec = json.loads(real.read_text())
        else:
            spec = {"subject_col": "subject", "visit_col": "visit", "label_col": "DIAGNOSIS",
                    "clinical": [f"cli_{i}" for i in range(20)],
                    "mri": [f"roi{i}_Volume_mm3" for i in range(849)],
                    "pet": [f"ROI{i}_SUVR" for i in range(161)]}
        make(c, spec, a.out, a.subjects, a.seed + i)


if __name__ == "__main__":
    main()
