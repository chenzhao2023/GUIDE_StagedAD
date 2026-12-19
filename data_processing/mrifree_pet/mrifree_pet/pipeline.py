"""Batch input validation, provenance, quantification and reports."""
from __future__ import annotations

import csv
import importlib.metadata
import json
import re
import traceback
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np

from . import __version__
from .tracers import canonical_tracer, nominal_window
from .images import PipelineError, binary_mask, load_volume, measure, sha256, volume
from .qc import make_qc


REQUIRED = ("subject_id", "session_id", "image_id", "pet_path", "tracer", "processing_level",
            "resolution_mm", "window_start_min", "window_end_min")
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,60}\Z")


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_config(path: Path) -> dict:
    path = path.resolve()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for key in ("method_id", "template", "template_source", "target_mask", "reference_mask", "mask_source", "mask_affine_policy", "registration"):
        if key not in cfg:
            raise PipelineError(f"Missing config key: {key}")
    cfg["tracer"] = canonical_tracer(cfg.get("tracer", ""))
    if cfg.get("calibration") is not None:
        raise PipelineError("Centiloid calibration is not implemented/validated; calibration must be null")
    if not isinstance(cfg.get("allow_unverified_timing", False), bool):
        raise PipelineError("allow_unverified_timing must be an explicit boolean")
    if not isinstance(cfg.get("allow_native_resolution", False), bool):
        raise PipelineError("allow_native_resolution must be boolean")
    if cfg["registration"].get("backend") != "antspy":
        raise PipelineError("Supported registration backend is antspy")
    for key, default in (("min_coverage", .995), ("max_mask_volume_change", .01)):
        value = cfg.setdefault(key, default)
        if not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 1:
            raise PipelineError(f"Invalid {key}: {value}")
    if cfg["min_coverage"] < .95:
        raise PipelineError("min_coverage must be at least .95; incomplete cerebellum must not pass silently")
    for key in ("template", "target_mask", "reference_mask"):
        asset = Path(cfg[key])
        cfg[key] = str((asset if asset.is_absolute() else path.parent / asset).resolve())
    if cfg.get("template_source_record"):
        asset = Path(cfg["template_source_record"])
        cfg["template_source_record"] = str((asset if asset.is_absolute() else path.parent / asset).resolve())
    if cfg.get("template_candidate_provenance"):
        asset = Path(cfg["template_candidate_provenance"])
        cfg["template_candidate_provenance"] = str((asset if asset.is_absolute() else path.parent / asset).resolve())
    if "regional" in cfg:
        if not isinstance(cfg["regional"], dict):
            raise PipelineError("regional config must be an object")
        for key in ("atlas", "definitions"):
            if key not in cfg["regional"]:
                raise PipelineError(f"Missing regional config key: {key}")
        for key in ("atlas", "definitions", "source_record"):
            if cfg["regional"].get(key):
                asset = Path(cfg["regional"][key])
                cfg["regional"][key] = str((asset if asset.is_absolute() else path.parent / asset).resolve())
    cfg["config_path"] = str(path)
    cfg["config_sha256"] = sha256(path)
    return cfg


def read_manifest(path: Path, allow_unverified_timing=False, allow_native_resolution=False) -> list[dict]:
    path = path.resolve()
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not set(REQUIRED).issubset(reader.fieldnames):
            raise PipelineError("Manifest requires columns: " + ",".join(REQUIRED))
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise PipelineError("Duplicate manifest column names")
        rows = list(reader)
    if not rows:
        raise PipelineError("Manifest is empty")
    seen_ids, seen_paths, resolutions = set(), set(), set()
    for index, row in enumerate(rows, 2):
        nonempty = [k for k in REQUIRED if k not in ("window_start_min", "window_end_min")]
        if None in row or any(row.get(k) is None or not str(row[k]).strip() for k in nonempty):
            raise PipelineError(f"Manifest line {index}: incomplete or malformed row")
        row.update({key: value.strip() if value else "" for key, value in row.items()})
        for key in ("subject_id", "session_id", "image_id"):
            if not SAFE_ID.fullmatch(row[key]):
                raise PipelineError(f"Manifest line {index}: unsafe {key}")
        if row["image_id"] in seen_ids:
            raise PipelineError(f"Duplicate image_id: {row['image_id']}")
        seen_ids.add(row["image_id"])
        row["tracer"] = canonical_tracer(row["tracer"])
        expected_window = nominal_window(row["tracer"])
        native = row["processing_level"] == "motion_corrected_average_native_resolution"
        if native and not allow_native_resolution:
            raise PipelineError("Raw/native-resolution inputs require explicit native-resolution config")
        if not native and row["processing_level"] != "uniform_resolution":
            raise PipelineError(f"Manifest line {index}: select averaged, uniform-resolution ADNI PET (Step 4)")
        unchecked_frames = native and row.get('frame_policy') in ('four-frame-no-timing','available-frames-no-timing')
        required_count=4 if row.get('frame_policy')=='four-frame-no-timing' else None
        unchecked_label='not_evaluated_available_frames' if row.get('frame_policy')=='available-frames-no-timing' else 'not_evaluated_four_frame'
        try:
            res = "unknown" if native and row["resolution_mm"] == "unknown" else float(row["resolution_mm"])
            if unchecked_frames:
                if row.get('timing_verification')!=unchecked_label or row['window_start_min'] or row['window_end_min'] or row.get('nominal_window_start_min') or row.get('nominal_window_end_min'):
                    raise PipelineError('Unchecked-frame mode must explicitly retain unchecked/blank acquisition timing')
                window=None
            elif not row["window_start_min"] and not row["window_end_min"]:
                if not allow_unverified_timing or row.get("timing_verification") != "protocol_assumed":
                    raise PipelineError("Actual acquisition timing is missing; explicit config opt-in and protocol_assumed label required")
                nominal = (float(row.get("nominal_window_start_min", "")), float(row.get("nominal_window_end_min", "")))
                if nominal != expected_window or not row.get("timing_source"):
                    raise PipelineError("Unverified timing requires a documented tracer-specific nominal protocol")
                window = nominal
            else:
                window = (float(row["window_start_min"]), float(row["window_end_min"]))
                row.setdefault("timing_verification", "declared_only")
        except PipelineError:
            raise
        except ValueError as exc:
            raise PipelineError(f"Manifest line {index}: invalid resolution/acquisition window") from exc
        if native:
            if res != "unknown" or row.get("resolution_status") != "native_unharmonized":
                raise PipelineError("Raw inputs must retain unknown native resolution; no unverified 6/8 mm label")
            if row.get("timing_verification") not in ("protocol_assumed", "dicom_reported_unvalidated", "not_evaluated_four_frame", "not_evaluated_available_frames"):
                raise PipelineError("Raw adapter timing must retain its unverified source label")
            if not unchecked_frames and (not 0 <= window[0] < window[1] <= 1440 or abs(window[1]-window[0]-20) > (10/60)):
                raise PipelineError("Expected approximately 20-minute raw amyloid acquisition")
            for key in ("native_support_path", "input_preparation_provenance"):
                if not row.get(key):
                    raise PipelineError(f"Missing prepared raw input record: {key}")
                asset = Path(row[key])
                asset = (asset if asset.is_absolute() else path.parent / asset).resolve()
                if not asset.is_file():
                    raise PipelineError(f"Missing prepared raw input record: {key}")
                row[key] = str(asset)
            prepared = json.loads(Path(row["input_preparation_provenance"]).read_text())
            if prepared.get('frame_count') != 4 or 'frames' in prepared:
                from .raw_audit import acquisition_check
                frames = prepared.get('frames', [])
                if len(frames) != prepared.get('frame_count') or int(row.get('frame_count', 0)) != len(frames):
                    raise PipelineError('Raw variable-frame provenance/count mismatch')
                if unchecked_frames:
                    if (required_count is not None and len(frames)!=required_count) or prepared.get('frame_policy')!=row.get('frame_policy'):
                        raise PipelineError('Unchecked frame policy/provenance mismatch')
                else:acquisition_check(frames)
            if unchecked_frames and (prepared.get('frame_count',0)<1 or (required_count is not None and prepared.get('frame_count')!=required_count) or prepared.get('frame_policy')!=row.get('frame_policy') or len(prepared.get('frames',[]))!=prepared.get('frame_count')):
                raise PipelineError('Unchecked frame policy/provenance mismatch')
            if not unchecked_frames and row.get('timing_verification') in ('not_evaluated_four_frame','not_evaluated_available_frames'):
                raise PipelineError('Unchecked timing requires explicit frame policy')
            pet_asset = Path(row["pet_path"])
            pet_asset = (pet_asset if pet_asset.is_absolute() else path.parent / pet_asset).resolve()
            if (any(prepared.get(k) != row.get(k) for k in ("image_id", "subject_id", "session_id", "scan_date")) or
                    (not isinstance(prepared.get("frame_count"), int) or prepared.get("frame_count", 0) < 1) or prepared.get("resolution_status") != "native_unharmonized" or
                    prepared.get("average_sha256") != sha256(pet_asset) or
                    prepared.get("native_support_sha256") != sha256(Path(row["native_support_path"]))):
                raise PipelineError("Raw input preparation provenance/image hashes do not match manifest")
        elif res not in (6., 8.) or window != expected_window:
            raise PipelineError(f"Manifest line {index}: {row['tracer']} requires declared 6/8 mm harmonization and {expected_window[0]:g}–{expected_window[1]:g} min window")
        resolutions.add(res)
        pet = Path(row["pet_path"])
        pet = (pet if pet.is_absolute() else path.parent / pet).resolve()
        if pet in seen_paths:
            raise PipelineError(f"Duplicate PET path: {pet}")
        seen_paths.add(pet)
        row["pet_path"] = str(pet)
    if len(resolutions) != 1:
        raise PipelineError("Mixed 6/8 mm processing generations: use separate manifests and validation")
    return rows


def prepare(cfg: dict):
    fixed, template_meta = load_volume(Path(cfg["template"]))
    if cfg.get("template_sha256") and template_meta["sha256"] != cfg["template_sha256"]:
        raise PipelineError("PET template SHA-256 differs from its pinned author-source config")
    if not np.any(fixed.get_fdata() > 0):
        raise PipelineError("PET template contains no positive signal")
    target, t_meta = binary_mask(Path(cfg["target_mask"]), fixed, cfg["mask_affine_policy"], cfg["max_mask_volume_change"])
    reference, r_meta = binary_mask(Path(cfg["reference_mask"]), fixed, cfg["mask_affine_policy"], cfg["max_mask_volume_change"])
    if np.any(target & reference):
        raise PipelineError("Cortical and whole-cerebellum masks overlap")
    return fixed, target, reference, {"template": template_meta, "target": t_meta, "reference": r_meta}


def check(config: Path, manifest: Path | None = None, already_normalized=False) -> dict:
    cfg = read_config(config)
    fixed, target, reference, assets = prepare(cfg)
    rows = read_manifest(manifest, cfg.get("allow_unverified_timing", False), cfg.get("allow_native_resolution", False)) if manifest else []
    for row in rows:
        if row["tracer"] != cfg["tracer"]:
            raise PipelineError("Manifest tracer does not match configured PET template tracer")
        pet, _ = load_volume(Path(row["pet_path"]))
        if row.get("native_support_path"):
            support, _ = load_volume(Path(row["native_support_path"]))
            if support.shape != pet.shape or not np.allclose(support.affine, pet.affine, atol=1e-4) or np.any((support.get_fdata() < 0) | (support.get_fdata() > 1.00001)):
                raise PipelineError("Native motion-correction support must match PET grid and lie in [0,1]")
        if already_normalized and (pet.shape != fixed.shape or not np.allclose(pet.affine, fixed.affine, atol=1e-4)):
            raise PipelineError("--already-normalized requires PET exactly on the configured template grid")
    versions = {}
    for name in ("antspyx", "numpy", "scipy", "nibabel", "matplotlib"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "MISSING"
    if not already_normalized and versions["antspyx"] == "MISSING":
        raise PipelineError("Install antspyx==0.6.3 before running registration")
    result = {"method_id": cfg["method_id"], "assets": assets,
            "scans_checked": len(rows), "software": versions,
            "unverified_timing_scans": sum(r.get("timing_verification") != "verified" for r in rows),
            "centiloid_status": "not_calibrated", "validation_status": "research_prototype"}
    if "regional" in cfg:
        from .regional import prepare_regions
        result["regional"] = prepare_regions(cfg, fixed, target, reference)["metadata"]
    return result


FIELDS = ["subject_id", "session_id", "image_id", "tracer", "resolution_mm", "method_id",
          "registration_backend", "status", "suvr", "centiloid", "centiloid_status",
          "scan_date", "timing_verification", "window_start_min", "window_end_min",
          "nominal_window_start_min", "nominal_window_end_min",
          "target_mean", "reference_mean", "target_voxels", "reference_voxels",
          "target_coverage", "reference_coverage", "target_nonpositive_fraction",
          "reference_nonpositive_fraction", "warnings", "qc_path", "error",
          "processing_level", "resolution_status", "frame_count", "source_units", "input_format", "prepared_units", "native_input_status", "orientation_status", "intensity_status", "dropped_frame_count", "frame_policy", "suvr_interpretation", "metadata_group", "sex", "age", "source_description", "metadata_status", "metadata_warnings"]


def run(config: Path, manifest: Path, output: Path, already_normalized=False, *, compact=False, prepared_inputs=False) -> dict:
    if compact and "regional" not in read_config(config):
        raise PipelineError("Compact output requires a regional-enabled config")
    preflight = check(config, manifest, already_normalized)
    cfg = read_config(config)
    rows = read_manifest(manifest, cfg.get("allow_unverified_timing", False), cfg.get("allow_native_resolution", False))
    fixed, target, reference, assets = prepare(cfg)
    output = output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        preparation = output / ".internal" / "input_preparation"
        allowed = (prepared_inputs and output.is_dir() and
                   {p.name for p in output.iterdir()} == {".internal"} and
                   {p.name for p in (output / ".internal").iterdir()} == {"input_preparation"} and
                   manifest.resolve().is_relative_to(preparation.resolve()))
        if not allowed:
            raise PipelineError(f"Output must be a new or empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config_resolved.json", cfg)
    write_json(output / "preflight.json", preflight)
    nib.save(volume(target, fixed.affine), output / "target_used.nii.gz")
    nib.save(volume(reference, fixed.affine), output / "reference_used.nii.gz")
    report = {"started_utc": datetime.now(timezone.utc).isoformat(), "pipeline_version": __version__,
              "manifest_sha256": sha256(manifest), "input_scans": len(rows), "processed": 0, "failed": 0,
              "validation_status": "research_prototype; real-data validation outstanding",
              "centiloid_status": "not_calibrated", "visual_review_required": True}
    with (output / "measurements.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for index, row in enumerate(rows, 1):
            # Length-prefixed identifiers avoid collisions caused by separators in IDs.
            case_name = "_".join(f"{len(row[k])}-{row[k]}" for k in ("subject_id", "session_id", "image_id"))
            case = output / case_name
            case.mkdir()
            record = {k: row[k] for k in ("subject_id", "session_id", "image_id", "tracer", "resolution_mm")}
            for key in ("scan_date", "timing_verification", "window_start_min", "window_end_min",
                        "nominal_window_start_min", "nominal_window_end_min", "processing_level", "resolution_status",
                        "frame_count", "source_units", "input_format", "prepared_units", "native_input_status", "orientation_status", "intensity_status", "dropped_frame_count", "frame_policy", "suvr_interpretation", "metadata_group", "sex", "age", "source_description", "metadata_status", "metadata_warnings"):
                record[key] = row.get(key, "")
            record.update({"method_id": cfg["method_id"], "centiloid": "", "centiloid_status": "not_calibrated",
                           "registration_backend": "external_normalization" if already_normalized else "antspy"})
            print(f"[{index}/{len(rows)}] {row['subject_id']} {row['session_id']} {row['image_id']}", flush=True)
            try:
                pet, pet_meta = load_volume(Path(row["pet_path"]))
                if already_normalized:
                    warped, coverage = pet.get_fdata(), np.ones(fixed.shape, dtype=np.float32)
                    if row.get("native_support_path"):
                        support, _ = load_volume(Path(row["native_support_path"]))
                        coverage = support.get_fdata()
                    registration = {"backend": "external_normalization",
                                    "coverage_limitation": "native field-of-view unavailable; full-grid support assumed"}
                    nib.save(pet, case / "pet_mni.nii.gz")
                    nib.save(volume(coverage, fixed.affine), case / "coverage_mni.nii.gz")
                else:
                    from .registration import register
                    if row.get("native_support_path"):
                        support, _ = load_volume(Path(row["native_support_path"]))
                        warped, coverage, registration = register(pet, fixed, case, cfg["registration"], native_support=support)
                    else:
                        warped, coverage, registration = register(pet, fixed, case, cfg["registration"])
                stats = measure(warped, coverage, target, reference, cfg["min_coverage"])
                if already_normalized:
                    stats["warnings"].append("native_FOV_not_checked")
                if cfg.get("experimental_template"):
                    stats["warnings"].append("experimental_group_average_template_not_validated")
                if row.get('metadata_status')=='conflict_unverified_research':
                    stats['warnings'].append('source_metadata_conflict_unverified_research')
                    stats['warnings'].append(row.get('metadata_warnings',''))
                if 'unverified' in row.get('native_input_status',''):
                    stats['warnings'].append('native_format_orientation_or_intensity_unverified')
                if int(row.get('dropped_frame_count') or 0)>0:
                    stats['warnings'].append('incomplete_spatial_frames_excluded_see_provenance')
                if row.get('frame_policy') in ('four-frame-no-timing','available-frames-no-timing'):
                    stats['warnings'].append('timing_and_phase_not_evaluated_research_ratio')
                if row.get("timing_verification") != "verified":
                    stats["warnings"].append("post_injection_window_unverified")
                if row.get("resolution_status") == "native_unharmonized":
                    stats["warnings"].append("native_resolution_not_harmonized")
                    if row.get("window_start_min") and (abs(float(row["window_start_min"])-nominal_window(row["tracer"])[0])>1 or abs(float(row["window_end_min"])-nominal_window(row["tracer"])[1])>1):
                        stats["warnings"].append("dicom_reported_window_outside_nominal_%d_%d" % nominal_window(row["tracer"]))
                qc_path = case / "qc.png"
                make_qc(warped, fixed.get_fdata(), target, reference, fixed.affine, qc_path,
                        f"{row['subject_id']} / {row['session_id']} / {row['image_id']} | SUVR {stats['suvr']:.4f}")
                nib.save(volume(warped / stats["reference_mean"], fixed.affine), case / "suvr_mni.nii.gz")
                write_json(case / "provenance.json", {"input": row, "input_image": pet_meta, "assets": assets,
                    "registration": registration, "measurements": stats, "config": cfg,
                    "software": preflight["software"], "pipeline_version": __version__,
                    "visual_review": "pending", "centiloid_status": "not_calibrated"})
                record.update(stats)
                record["warnings"] = ";".join(stats["warnings"])
                record.update({"status": "needs_visual_review", "qc_path": str(qc_path)})
                report["processed"] += 1
            except Exception as exc:
                record.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
                (case / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                report["failed"] += 1
            writer.writerow(record)
            f.flush()
            write_json(output / "run_report.json", report)
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output / "run_report.json", report)
    # A review worksheet is deliberately separate from automatically generated data.
    with (output / "visual_review.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["subject_id", "session_id", "image_id", "decision_pending_pass_fail", "reviewer", "notes"])
        writer.writerows([r["subject_id"], r["session_id"], r["image_id"], "pending", "", ""] for r in rows)
    if "regional" in cfg:
        from .regional import quantify_run
        regional = quantify_run(config, output, output, internal=True, full_output=not compact)
        report["regional_quantification"] = {"processed": regional["processed"], "failed": regional["failed"],
            "available_regions": regional["regional_assets"]["available_regions"]}
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "run_report.json", report)
    if compact:
        from .compact import compact_run, artifact
        report["compact_output"] = compact_run(output)
        write_json(artifact(output, "run_report.json"), report)
    return report

