"""Auditable global Centiloid replication and research amyloid classification.

Published coefficients are never selected automatically for a different pipeline.
Passing the numerical replication checks is NOT clinical validation/certification.
ADNI table outcomes, when requested, remain explicitly external reference fields.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import linregress

from .images import PipelineError, sha256
from .compact import artifact

KLUNK = "https://pmc.ncbi.nlm.nih.gov/articles/PMC4300247/"


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise PipelineError(f"Missing or duplicate column names: {path}")
        rows = list(reader)
    if not rows or any(None in r or None in r.values() for r in rows):
        raise PipelineError(f"Empty or malformed CSV: {path}")
    return reader.fieldnames, rows


def number(value):
    try:
        x = float(value)
    except (TypeError, ValueError) as exc:
        raise PipelineError(f"Expected finite numeric value, got {value!r}") from exc
    if not np.isfinite(x):
        raise PipelineError(f"Nonfinite numeric value: {value}")
    return x


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def new_output(path, protected=()):
    path = Path(path).resolve()
    for item in protected:
        item = Path(item).resolve()
        if path == item or item in path.parents:
            raise PipelineError("Output must be separate from source data")
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise PipelineError("Output must be a new or empty directory")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_csv(path, fields, rows):
    if len(fields) != len(set(fields)):
        raise PipelineError("Duplicate output column names")
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def load_run(path):
    """Bind calibration to processing recipe, hashes, versions and actual generation."""
    path = Path(path).resolve()
    _, rows = read_csv(artifact(path, "measurements.csv"))
    cfg = json.loads((path / "config_resolved.json").read_text())
    pre = json.loads((path / "preflight.json").read_text())
    required = {"subject_id", "image_id", "scan_date", "tracer", "suvr", "status",
                "resolution_mm", "registration_backend", "method_id"}
    if not required.issubset(rows[0]):
        raise PipelineError("Expected original global measurements.csv, not regional/long CSV")
    ids = [r["image_id"] for r in rows]
    if any(not i for i in ids) or len(ids) != len(set(ids)):
        raise PipelineError("Missing or duplicate image IDs in run")
    for r in rows:
        if r["tracer"] != cfg["tracer"] or r["method_id"] != cfg["method_id"]:
            raise PipelineError("Run row tracer/method disagrees with saved config")
    generations = {(r["tracer"], ("unknown" if r["resolution_mm"] == "unknown" else number(r["resolution_mm"])), r["registration_backend"]) for r in rows}
    if len(generations) != 1:
        raise PipelineError("Mixed tracer/resolution/registration generations")
    # Saved hashes bind historical runs; verify local assets when still available.
    assets = {k: pre["assets"][k]["sha256"] for k in ("template", "target", "reference")}
    for label, key in [("template", "template"), ("target", "target_mask"), ("reference", "reference_mask")]:
        if Path(cfg[key]).exists() and sha256(Path(cfg[key])) != assets[label]:
            raise PipelineError(f"Changed pipeline asset: {key}")
    signature = {"method_id": cfg["method_id"], "assets": assets,
                 "registration": cfg["registration"], "mask_affine_policy": cfg["mask_affine_policy"],
                 "min_coverage": cfg["min_coverage"],
                 "max_mask_volume_change": cfg["max_mask_volume_change"],
                 "generation": list(next(iter(generations))), "software": pre["software"],
                 "quantification": "mean_GAAIN_CTX_over_mean_whole_cerebellum;unmodulated_linear_resampling"}
    signature["pipeline_version"] = json.loads((artifact(path, "run_report.json")).read_text())["pipeline_version"]
    fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    review = {}
    if (artifact(path, "visual_review.csv")).exists():
        _, reviews = read_csv(artifact(path, "visual_review.csv"))
        for r in reviews:
            if r["image_id"] in review:
                raise PipelineError("Duplicate visual review image ID")
            review[r["image_id"]] = r
    return rows, signature, fingerprint, review


def eligibility(row, reviews):
    reasons = []
    if row.get("resolution_mm") == "unknown":
        reasons.append("native_resolution_not_harmonized")
    if row["status"] == "failed" or not row.get("suvr"):
        reasons.append("source_processing_failed")
    else:
        if number(row["suvr"]) <= 0:
            reasons.append("nonpositive_global_suvr")
    review = reviews.get(row["image_id"], {})
    if review.get("decision_pending_pass_fail") != "pass" or not review.get("reviewer", "").strip():
        reasons.append("visual_QC_not_signed_pass")
    if row.get("timing_verification") != "verified":
        reasons.append("post_injection_timing_not_verified")
    if (not row.get("window_start_min") or not row.get("window_end_min") or
            (number(row["window_start_min"]), number(row["window_end_min"])) != (50., 70.)):
        reasons.append("acquisition_window_not_50_70_minutes")
    if row["registration_backend"] == "external_normalization":
        reasons.append("external_normalization_not_supported_for_calibration")
    for key in ("target_coverage", "reference_coverage"):
        if not row.get(key) or number(row[key]) < .995:
            reasons.append(key + "_below_0.995")
    return reasons


def agreement(reference, local):
    reference, local = np.asarray(reference, float), np.asarray(local, float)
    if len(reference) < 3 or np.ptp(reference) == 0 or np.ptp(local) == 0:
        raise PipelineError("Agreement needs at least three nonconstant pairs")
    fit = linregress(reference, local)  # x = published CL; y = local CL
    error = local - reference
    sd = float(np.std(error, ddof=1))
    return {"slope": float(fit.slope), "intercept_cl": float(fit.intercept),
            "r_squared": float(fit.rvalue ** 2), "bias_cl": float(error.mean()),
            "mae_cl": float(np.abs(error).mean()), "rmse_cl": float(np.sqrt(np.mean(error ** 2))),
            "limits_of_agreement_cl": [float(error.mean() - 1.96*sd), float(error.mean() + 1.96*sd)],
            "maximum_absolute_error_cl": float(np.abs(error).max())}


def fit_candidate(run_dir, reference, citation, output):
    """Level-2-style inverse regression for a candidate new-method equation.

    This is calibration-set estimation, not an independent validation result.
    Reference CL must originate from an independently validated standard method.
    group=YC requires a cognitively normal participant aged <=45; group=AD denotes
    a likely amyloid-positive participant, not a diagnosis inferred by this code.
    """
    rows, signature, fingerprint, reviews = load_run(run_dir)
    _, refs = read_csv(reference)
    required = {"image_id", "subject_id", "reference_centiloid", "group", "age"}
    if not required.issubset(refs[0]) or not citation.strip():
        raise PipelineError("Calibration reference requires image_id,subject_id,reference_centiloid,group,age and citation")
    lookup = {r["image_id"]: r for r in rows}
    if len(refs) != len(lookup) or set(lookup) != {r["image_id"] for r in refs}:
        raise PipelineError("Calibration requires exact image ID coverage without duplicates")
    if len({r["subject_id"] for r in refs}) != len(refs):
        raise PipelineError("Calibration requires independent subjects")
    young, positive, x, y = [], [], [], []
    for r in refs:
        row = lookup[r["image_id"]]
        if r["subject_id"] != row["subject_id"] or eligibility(row, reviews):
            raise PipelineError("Calibration subject ownership/QC/timing checks failed")
        cl = number(r["reference_centiloid"])
        if r["group"] == "YC" and number(r["age"]) <= 45 and cl < 10:
            young.append(len(x))
        elif r["group"] == "AD" and cl > 50:
            positive.append(len(x))
        else:
            raise PipelineError("Calibration group/age/amyloid range outside documented project policy")
        x.append(cl); y.append(number(row["suvr"]))
    if len(young) < 10 or len(positive) < 15:
        raise PipelineError("Need >=10 young controls and >=15 likely amyloid-positive subjects")
    fit = linregress(x, y)  # local units = m * standard CL + b; invert, not reverse OLS
    if fit.slope <= 0 or fit.rvalue ** 2 <= .7:
        raise PipelineError("New-method reliability failed: require positive association and R2 >0.7")
    slope, intercept = 1. / fit.slope, -fit.intercept / fit.slope
    estimated = slope * np.asarray(y) + intercept
    ref_sd = float(np.std(np.asarray(x)[young], ddof=1))
    if ref_sd == 0:
        raise PipelineError("Young-control reference CL variance is zero")
    report = {"schema": "centiloid_candidate_v1", "status": "candidate_not_independently_validated",
              "clinical_validation": False, "equation": {"slope": float(slope), "intercept": float(intercept), "source": citation},
              "regression_direction": "local_SUVR = m * independently_validated_reference_CL + b; invert equation",
              "calibration_r_squared": float(fit.rvalue**2),
              "young_control_local_CL_sd": float(np.std(estimated[young], ddof=1)),
              "young_control_reference_CL_sd": ref_sd,
              "young_control_SD_ratio": float(np.std(estimated[young], ddof=1)/ref_sd),
              "pipeline_signature": signature, "pipeline_fingerprint": fingerprint,
              "calibration_subject_ids": [r["subject_id"] for r in refs],
              "reference_sha256": sha256(Path(reference)), "reference_csv": str(Path(reference).resolve()),
              "source_run": str(Path(run_dir).resolve()), "measurements_sha256": sha256(artifact(run_dir, "measurements.csv")), "criteria_source": KLUNK,
              "next_step": "Independent benchmark evaluation and scientific review of reference-method validation, acquisition compatibility and threshold transport; this candidate cannot be used as a replication report."}
    out = new_output(output, [run_dir])
    dump(out / "centiloid_candidate.json", report)
    return report


def evaluate(run_dir, reference, slope, intercept, citation, output=None, candidate=None):
    """Evaluate a PRE-SPECIFIED equation; never fit it on evaluation subjects.

    Reference CSV: image_id,subject_id,reference_centiloid. Must be independently
    produced standard/published measurements, not the local output copied back.
    Minimum 25 independent subjects and broad range are project safeguards; the
    original paper's Level-3 numerical criteria are applied without refitting.
    """
    slope, intercept = number(slope), number(intercept)
    if slope <= 0 or not citation.strip():
        raise PipelineError("Positive slope and calibration-method citation required")
    run_dir, reference = Path(run_dir).resolve(), Path(reference).resolve()
    rows, signature, fingerprint, reviews = load_run(run_dir)
    candidate_record = None
    if candidate:
        candidate_record = json.loads(Path(candidate).read_text())
        if candidate_record.get("schema") != "centiloid_candidate_v1" or candidate_record["pipeline_fingerprint"] != fingerprint:
            raise PipelineError("Candidate method fingerprint/schema mismatch")
        if (not np.isclose(slope, candidate_record["equation"]["slope"], rtol=0, atol=1e-10) or
                not np.isclose(intercept, candidate_record["equation"]["intercept"], rtol=0, atol=1e-10)):
            raise PipelineError("Evaluation coefficients differ from fitted candidate")
        if {r["subject_id"] for r in rows} & set(candidate_record["calibration_subject_ids"]):
            raise PipelineError("Calibration and evaluation subjects overlap; independent holdout required")
        if sha256(Path(candidate_record["reference_csv"])) != candidate_record["reference_sha256"]:
            raise PipelineError("Candidate calibration reference evidence changed")
        if sha256(artifact(candidate_record["source_run"], "measurements.csv")) != candidate_record["measurements_sha256"]:
            raise PipelineError("Candidate calibration measurements changed")
        if load_run(candidate_record["source_run"])[2] != fingerprint:
            raise PipelineError("Candidate calibration processing recipe changed")
    if signature["generation"][0] != "FBP":
        raise PipelineError("This implementation supports the current FBP 50–70 min pipeline only")
    _, refs = read_csv(reference)
    if not {"image_id", "subject_id", "reference_centiloid"}.issubset(refs[0]):
        raise PipelineError("Reference requires image_id,subject_id,reference_centiloid")
    lookup = {r["image_id"]: r for r in rows}
    if set(lookup) != {r["image_id"] for r in refs} or len(refs) != len(lookup):
        raise PipelineError("Reference and benchmark run must contain exactly the same unique image IDs; no selective subset")
    pairs, failures = [], []
    for r in refs:
        local = lookup[r["image_id"]]
        if not r["subject_id"] or r["subject_id"] != local["subject_id"]:
            raise PipelineError("Reference subject/image ownership mismatch")
        if local["status"] == "failed" or not local["suvr"]:
            failures.append(local["image_id"] + ":source_processing_failed")
            continue
        y = number(r["reference_centiloid"])
        x = number(local["suvr"])
        pairs.append({"image_id": r["image_id"], "subject_id": r["subject_id"], "suvr": x,
                      "reference_centiloid": y, "candidate_centiloid": slope*x + intercept})
        failures += [r["image_id"] + ":" + reason for reason in eligibility(local, reviews)]
    # One scan per person prevents longitudinal pseudoreplication in the benchmark.
    subjects = [r["subject_id"] for r in refs]
    if len(subjects) != len(set(subjects)):
        failures.append("benchmark_requires_one_scan_per_independent_subject")
    if len(set(subjects)) < 25:
        failures.append("fewer_than_25_independent_subjects_project_policy")
    metrics = agreement([r["reference_centiloid"] for r in pairs], [r["candidate_centiloid"] for r in pairs]) if len(pairs) >= 3 else None
    if metrics is None:
        failures.append("insufficient_numeric_pairs")
    else:
        if not .98 <= metrics["slope"] <= 1.02:
            failures.append("replication_slope_outside_0.98_1.02")
        if not -2 <= metrics["intercept_cl"] <= 2:
            failures.append("replication_intercept_outside_minus2_plus2_CL")
        if metrics["r_squared"] <= .98:
            failures.append("replication_R2_not_above_0.98")
    ref_values = [r["reference_centiloid"] for r in pairs]
    if sum(v < 10 for v in ref_values) < 5 or sum(v > 50 for v in ref_values) < 5:
        failures.append("insufficient_low_and_high_amyloid_range_project_policy")
    report = {"schema": "centiloid_replication_v1", "status": "research_replication_passed" if not failures else "replication_not_passed",
              "clinical_validation": False, "scope": "Numerical replication only; not Level-2 new-method calibration or clinical certification",
              "equation": {"slope": slope, "intercept": intercept, "source": citation},
              "pipeline_fingerprint": fingerprint, "pipeline_signature": signature,
              "benchmark_run": str(run_dir), "reference_csv": str(reference),
              "reference_sha256": sha256(reference), "measurements_sha256": sha256(artifact(run_dir, "measurements.csv")),
              "n_independent_subjects": len(set(subjects)), "metrics": metrics, "failures": failures,
              "criteria_source": KLUNK, "application_suvr_range": [min(r["suvr"] for r in pairs), max(r["suvr"] for r in pairs)] if pairs else [],
              "benchmark_image_ids": [r["image_id"] for r in refs], "benchmark_subject_ids": sorted(set(subjects))}
    report["candidate_path"] = str(Path(candidate).resolve()) if candidate else None
    report["candidate_sha256"] = sha256(Path(candidate)) if candidate else None
    report["calibration_subject_ids"] = candidate_record["calibration_subject_ids"] if candidate_record else []
    if output is not None:
        out = new_output(output, [run_dir])
        dump(out / "centiloid_validation_report.json", report)
        write_csv(out / "centiloid_replication_pairs.csv", ["image_id", "subject_id", "suvr", "reference_centiloid", "candidate_centiloid"], pairs)
    return report


def adni_key(value):
    value = str(value).strip()
    if value.startswith("I"):
        value = value[1:]
    if not value.isdigit():
        raise PipelineError(f"Invalid ADNI image ID: {value}")
    return str(int(value))


def adni_reference(rows, path):
    """Import documented outcomes, not a substitute calibration for our PET."""
    _, refs = read_csv(path)
    required = {"LONIUID", "PTID", "SCANDATE", "TRACER", "IMAGE_RESOLUTION", "CENTILOIDS", "AMYLOID_STATUS", "SUMMARY_SUVR", "qc_flag"}
    if not required.issubset(refs[0]):
        raise PipelineError("ADNI table lacks required provenance/outcome columns")
    wanted = {adni_key(r["image_id"]) for r in rows}
    lookup = {}
    for r in refs:
        key = adni_key(r["LONIUID"])
        if key in wanted:
            if key in lookup:
                raise PipelineError("Ambiguous duplicate ADNI reference image ID")
            lookup[key] = r
    result = {}
    for row in rows:
        r = lookup.get(adni_key(row["image_id"]))
        values = {"adni_reference_match": "image_id_not_found", "adni_reference_centiloid": "",
                  "adni_reference_amyloid_status": "", "adni_reference_summary_suvr": "",
                  "adni_reference_qc_flag": "", "adni_reference_source_image_id": ""}
        if r:
            if (r["PTID"] != row["subject_id"] or r["SCANDATE"] != row["scan_date"] or
                    r["TRACER"] != row["tracer"] or number(r["IMAGE_RESOLUTION"].removesuffix("mm")) != number(row["resolution_mm"])):
                raise PipelineError(f"ADNI reference subject/date/tracer/resolution mismatch: {row['image_id']}")
            values.update(adni_reference_match="exact_image_subject_date_tracer_resolution", adni_reference_centiloid=r["CENTILOIDS"],
                          adni_reference_summary_suvr=r["SUMMARY_SUVR"], adni_reference_qc_flag=r["qc_flag"],
                          adni_reference_source_image_id=r["LONIUID"])
            # Preserve published CL (including negative values); do not recompute from rounded SUVR.
            if r["CENTILOIDS"]:
                number(r["CENTILOIDS"])
            if r["qc_flag"] == "2":
                values["adni_reference_amyloid_status"] = {"1": "Aβ+", "0": "Aβ−"}.get(r["AMYLOID_STATUS"], "")
        result[row["image_id"]] = values
    return result


def quantify(run_dir, output, calibration_report=None, threshold_cl=None,
             threshold_citation=None, threshold_rationale=None, adni_csv=None):
    run_dir = Path(run_dir).resolve()
    rows, signature, fingerprint, reviews = load_run(run_dir)
    if threshold_cl is not None:
        threshold_cl = number(threshold_cl)
        if not threshold_citation or not threshold_rationale:
            raise PipelineError("Threshold requires citation and rationale for this processing method/population")
    elif threshold_citation or threshold_rationale:
        raise PipelineError("Threshold citation/rationale require --threshold-cl")
    validation = None
    if calibration_report:
        supplied = json.loads(Path(calibration_report).read_text())
        if supplied.get("schema") != "centiloid_replication_v1":
            raise PipelineError("Unsupported calibration report")
        if supplied["pipeline_fingerprint"] != fingerprint:
            raise PipelineError("Calibration pipeline/assets/resolution/software fingerprint mismatch")
        if sha256(Path(supplied["reference_csv"])) != supplied["reference_sha256"] or sha256(artifact(supplied["benchmark_run"], "measurements.csv")) != supplied["measurements_sha256"]:
            raise PipelineError("Calibration evidence changed since evaluation")
        eq = supplied["equation"]
        candidate = supplied.get("candidate_path")
        if candidate and sha256(Path(candidate)) != supplied["candidate_sha256"]:
            raise PipelineError("Candidate evidence changed")
        validation = evaluate(supplied["benchmark_run"], supplied["reference_csv"], eq["slope"], eq["intercept"], eq["source"], candidate=candidate)
        if validation["pipeline_fingerprint"] != fingerprint:
            raise PipelineError("Benchmark processing recipe changed since evaluation")
        if validation["status"] != "research_replication_passed":
            raise PipelineError("Calibration replication checks did not pass; inspect report")
    references = adni_reference(rows, adni_csv) if adni_csv else {}
    output_rows = []
    for row in rows:
        record = {k: row.get(k, "") for k in ["subject_id", "session_id", "image_id", "tracer", "scan_date", "resolution_mm"]}
        reasons = eligibility(row, reviews)
        record.update(global_suvr=row["suvr"], centiloid="", centiloid_status="not_calibrated",
                      amyloid_status="", amyloid_status_basis="", amyloid_status_state="not_assessed",
                      threshold_cl=threshold_cl if threshold_cl is not None else "",
                      threshold_operator=">=" if threshold_cl is not None else "", pipeline_fingerprint=fingerprint)
        if validation:
            if row["subject_id"] in validation["benchmark_subject_ids"] + validation["calibration_subject_ids"]:
                reasons.append("subject_used_in_calibration_evaluation")
            low, high = validation["application_suvr_range"]
            if row["suvr"] and not low <= number(row["suvr"]) <= high:
                reasons.append("outside_benchmark_suvr_range")
            if reasons:
                record["centiloid_status"] = "withheld_QC_timing_or_scope"
            else:
                eq = validation["equation"]
                cl = eq["slope"] * number(row["suvr"]) + eq["intercept"]
                record.update(centiloid=cl, centiloid_status="research_replication_passed")
                if threshold_cl is not None:
                    record.update(amyloid_status="Aβ+" if cl >= threshold_cl else "Aβ−",
                                  amyloid_status_basis="global_centiloid_prespecified_research_threshold",
                                  amyloid_status_state="research_classification_not_clinical_read")
                else:
                    record["amyloid_status_state"] = "threshold_not_configured"
        else:
            reasons.insert(0, "no_pipeline_specific_replication_evidence")
        record["withheld_reasons"] = ";".join(reasons)
        record.update(references.get(row["image_id"], {}))
        output_rows.append(record)
    out = new_output(output, [run_dir])
    write_csv(out / "amyloid_biomarkers.csv", list(output_rows[0]), output_rows)
    report = {"schema": "amyloid_biomarkers_v1", "processed": len(rows), "failed": 0,
              "local_centiloids_available": sum(r["centiloid"] != "" for r in output_rows),
              "local_amyloid_status_available": sum(bool(r["amyloid_status"]) for r in output_rows),
              "adni_reference_matches": sum(r.get("adni_reference_match", "").startswith("exact_") for r in output_rows),
              "clinical_validation": False, "pipeline_signature": signature, "pipeline_fingerprint": fingerprint,
              "source_run": str(run_dir), "source_measurements_sha256": sha256(artifact(run_dir, "measurements.csv")),
              "visual_review_sha256": sha256(artifact(run_dir, "visual_review.csv")) if (artifact(run_dir, "visual_review.csv")).exists() else None,
              "calibration_report_sha256": sha256(Path(calibration_report)) if calibration_report else None,
              "calibration_evaluation": validation, "threshold_cl": threshold_cl, "threshold_citation": threshold_citation,
              "threshold_rationale": threshold_rationale,
              "adni_reference_csv": str(Path(adni_csv).resolve()) if adni_csv else None,
              "adni_reference_sha256": sha256(Path(adni_csv)) if adni_csv else None,
              "interpretation": "Local computed results and externally imported ADNI outcomes are separate. Global calibration is not applied to regional atlas SUVRs. Negative CL values are retained."}
    dump(out / "amyloid_biomarker_report.json", report)
    return report
