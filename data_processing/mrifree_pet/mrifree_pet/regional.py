"""Atlas-based regional PET sampling; no participant anatomy or CL calibration inferred."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

from .images import PipelineError, binary_mask, load_volume, measure, sha256

IDENTIFIERS = ["subject_id", "session_id", "image_id", "tracer", "scan_date",
               "resolution_mm", "timing_verification", "source_status", "source_warnings"]
LONG_FIELDS = IDENTIFIERS + ["atlas_id", "roi", "suvr", "suvr_median", "suvr_std", "uptake_mean", "uptake_median",
    "uptake_std", "reference_mean", "voxel_count", "atlas_volume_mm3", "coverage",
    "nonpositive_fraction", "status", "warnings"]


def prepare_regions(cfg, fixed, target, reference):
    """Resample integer labels in world coordinates; preserve missing labels explicitly."""
    settings = cfg["regional"]
    minimum = settings.get("min_coverage", cfg["min_coverage"])
    small = settings.get("small_roi_voxels", 20)
    change_limit = settings.get("max_total_atlas_volume_change", .05)
    if not isinstance(minimum, (int, float)) or not .95 <= minimum <= 1:
        raise PipelineError("regional.min_coverage must be between .95 and 1")
    if not isinstance(small, int) or small < 1:
        raise PipelineError("regional.small_roi_voxels must be a positive integer")
    if not isinstance(change_limit, (int, float)) or not 0 <= change_limit <= .2:
        raise PipelineError("Invalid regional atlas volume-change limit")
    if not settings.get("atlas_id") or not settings.get("space_compatibility"):
        raise PipelineError("Regional atlas ID and explicit space-compatibility statement are required")
    atlas, atlas_meta = load_volume(Path(settings["atlas"]))
    data = atlas.get_fdata()
    if np.any(data < 0) or not np.allclose(data, np.rint(data), atol=1e-6, rtol=0):
        raise PipelineError("Regional atlas must contain nonnegative integer labels")
    mapped = resample_from_to(atlas, (fixed.shape, fixed.affine), order=0)
    labels = np.rint(mapped.get_fdata()).astype(np.int32)
    voxel_volume = abs(float(np.linalg.det(fixed.affine[:3, :3])))
    source_voxel_volume = abs(float(np.linalg.det(atlas.affine[:3, :3])))
    before = float((data > 0).sum()) * source_voxel_volume
    after = float((labels > 0).sum()) * voxel_volume
    if before <= 0 or abs(after - before) / before > change_limit:
        raise PipelineError("Regional atlas loses excessive volume on the PET template grid; inspect spaces/FOV")
    definition_path = Path(settings["definitions"])
    definitions = json.loads(definition_path.read_text(encoding="utf-8"))
    if definitions.get("schema_version") != 1 or not definitions.get("regions"):
        raise PipelineError("Regional definitions require schema_version=1 and nonempty regions")
    regions, names, mask_assets = [], set(), {}
    for entry in definitions["regions"]:
        name = entry.get("name", "")
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", name) or name in names:
            raise PipelineError(f"Invalid/duplicate regional name: {name}")
        names.add(name)
        choices = [k for k in ("labels", "mask", "mask_path", "unavailable_reason") if k in entry]
        if len(choices) != 1:
            raise PipelineError(f"Region {name} must specify exactly one label set, mask, or unavailable reason")
        mask = None
        reason = entry.get("unavailable_reason", "")
        warnings = []
        if "labels" in entry:
            ids = entry["labels"]
            if not ids or any(type(i) is not int or i <= 0 for i in ids) or len(ids) != len(set(ids)):
                raise PipelineError(f"Invalid label IDs for {name}")
            absent = [i for i in ids if not np.any(labels == i)]
            if absent:
                reason = "missing_atlas_labels:" + ",".join(map(str, absent))
            else:
                mask = np.isin(labels, ids)
                original_volume = float(np.isin(data, ids).sum()) * source_voxel_volume
                region_volume = float(mask.sum()) * voxel_volume
                if original_volume and abs(region_volume - original_volume) / original_volume > .20:
                    warnings.append("atlas_resampling_volume_change_gt20pct")
        elif "mask" in entry:
            if entry["mask"] not in ("target", "reference"):
                raise PipelineError(f"Unknown sampling mask for {name}")
            mask = target if entry["mask"] == "target" else reference
        elif "mask_path" in entry:
            path = Path(entry["mask_path"])
            path = path if path.is_absolute() else definition_path.parent / path
            mask, metadata = binary_mask(path.resolve(), fixed, entry.get("affine_policy", "strict"), .05)
            mask_assets[name] = metadata
        regions.append({"name": name, "mask": mask, "reason": reason, "warnings": warnings,
                        "source_reference_column": entry.get("source_reference_column", "")})
    metadata = {"atlas_id": settings["atlas_id"], "atlas": atlas_meta,
        "definitions": {"path": str(definition_path), "sha256": sha256(definition_path)},
        "space_compatibility": settings["space_compatibility"],
        "source_atlas_volume_mm3": before, "template_atlas_volume_mm3": after,
        "volume_semantics": "fixed template ROI support, NOT participant anatomical/MRI volume",
        "reference": "same whole-cerebellum reference used by the global run",
        "min_coverage": minimum, "small_roi_voxels": small, "additional_mask_assets": mask_assets,
        "requested_regions": len(regions), "available_regions": sum(r["mask"] is not None for r in regions),
        "unavailable_regions": {r["name"]: r["reason"] for r in regions if r["mask"] is None}}
    if settings.get("source_record"):
        source = Path(settings["source_record"])
        metadata["source_record"] = {"path": str(source), "sha256": sha256(source),
                                     "content": json.loads(source.read_text())}
    return {"regions": regions, "metadata": metadata, "voxel_volume": voxel_volume,
            "labels_on_template": labels}


def sample_regions(pet, support, reference_mean, prepared):
    """Keep every ROI voxel. Low coverage yields blank SUVR, never an inflated partial mean."""
    if not np.isfinite(reference_mean) or reference_mean <= 0:
        raise PipelineError("Regional reference mean must be finite and positive")
    if pet.shape != prepared["labels_on_template"].shape or support.shape != pet.shape:
        raise PipelineError("Regional PET/coverage/atlas grids do not match")
    if not np.isfinite(pet).all() or not np.isfinite(support).all():
        raise PipelineError("Non-finite regional PET/coverage")
    meta = prepared["metadata"]
    wide, details = {}, []
    for region in prepared["regions"]:
        name, mask = region["name"], region["mask"]
        wide[name + "_SUVR"] = ""
        wide[name + "_ATLAS_VOLUME_MM3"] = ""
        row = {"atlas_id": meta["atlas_id"], "roi": name, "reference_mean": reference_mean,
               "status": region["reason"], "warnings": ";".join(region["warnings"])}
        if mask is not None:
            count = int(mask.sum())
            coverage = float((support[mask] >= .999).mean()) if count else 0.
            size = count * prepared["voxel_volume"]
            wide[name + "_ATLAS_VOLUME_MM3"] = size
            row.update(voxel_count=count, atlas_volume_mm3=size, coverage=coverage)
            warnings = list(region["warnings"])
            if count < meta["small_roi_voxels"]:
                warnings.append("small_ROI_unreliable_at_PET_resolution")
            if not count:
                row["status"] = "empty_on_template_grid"
            elif coverage < meta["min_coverage"]:
                row["status"] = "insufficient_coverage"
            else:
                values = pet[mask]
                mean = float(values.mean(dtype=np.float64))
                ratio = mean / reference_mean
                nonpositive = float((values <= 0).mean())
                if nonpositive > .01:
                    warnings.append("nonpositive_voxels_gt1pct")
                wide[name + "_SUVR"] = ratio
                row.update(suvr=ratio, uptake_mean=mean, uptake_median=float(np.median(values)),
                           uptake_std=float(values.std(dtype=np.float64)),
                           suvr_median=float(np.median(values)) / reference_mean,
                           suvr_std=float(values.std(dtype=np.float64)) / reference_mean,
                           nonpositive_fraction=nonpositive, status="measured_needs_visual_review")
            row["warnings"] = ";".join(warnings)
        details.append(row)
    return wide, details


def quantify_run(config, source_run, output, *, internal=False, full_output=True):
    """Sample an existing registered run without re-registration or importing reference CSV values."""
    from .compact import artifact
    from .pipeline import read_config, prepare, write_json
    cfg = read_config(Path(config))
    if "regional" not in cfg:
        raise PipelineError("Choose a config with a regional atlas")
    source_run, output = Path(source_run).resolve(), Path(output).resolve()
    if not internal and (output == source_run or source_run in output.parents):
        raise PipelineError("Regional output must be separate from the original run")
    if not internal and output.exists() and any(output.iterdir()):
        raise PipelineError("Regional output must be a new or empty directory")
    prior = json.loads((source_run / "preflight.json").read_text())
    old_config = json.loads((source_run / "config_resolved.json").read_text())
    fixed, target, reference, assets = prepare(cfg)
    for name, key in [("template", "template"), ("target", "target_mask"), ("reference", "reference_mask")]:
        if assets[name]["sha256"] != prior["assets"][name]["sha256"]:
            raise PipelineError(f"Regional config {key} differs from registered run")
    for key in ("registration", "tracer", "mask_affine_policy"):
        if cfg[key] != old_config[key]:
            raise PipelineError(f"Regional config {key} differs from registered run")
    prepared = prepare_regions(cfg, fixed, target, reference)
    with (artifact(source_run, "measurements.csv")).open(newline="", encoding="utf-8-sig") as f:
        inputs = list(csv.DictReader(f))
    if not inputs:
        raise PipelineError("Source measurements are empty")
    image_ids = [r.get("image_id") for r in inputs]
    if None in image_ids or "" in image_ids or len(image_ids) != len(set(image_ids)):
        raise PipelineError("Source run contains missing or duplicate image IDs")
    output.mkdir(parents=True, exist_ok=True)
    for filename in ("regional_measurements.csv", "regional_long.csv", "regional_report.json"):
        if (output / filename).exists():
            raise PipelineError(f"Refusing to overwrite regional output: {filename}")
    wide_fields = IDENTIFIERS + ["atlas_id", "status", "global_suvr", "centiloid", "centiloid_status"]
    for r in prepared["regions"]:
        wide_fields += [r["name"] + "_SUVR", r["name"] + "_ATLAS_VOLUME_MM3"]
    if len(wide_fields) != len(set(wide_fields)):
        raise PipelineError("Duplicate regional output column names")
    results, failures = [], []
    with (output / "regional_measurements.csv").open("w", newline="") as fw, \
         (output / "regional_long.csv").open("w", newline="") as fl:
        wide_writer = csv.DictWriter(fw, fieldnames=wide_fields)
        long_writer = csv.DictWriter(fl, fieldnames=LONG_FIELDS)
        wide_writer.writeheader(); long_writer.writeheader()
        for row in inputs:
            ids = {k: row.get(k, "") for k in IDENTIFIERS}
            ids.update(source_status=row.get("status", ""), source_warnings=row.get("warnings", ""))
            record = dict(ids, atlas_id=prepared["metadata"]["atlas_id"],
                          centiloid="", centiloid_status="not_calibrated")
            try:
                if row["status"] == "failed":
                    raise PipelineError("Source PET processing failed")
                for key in ("subject_id", "session_id", "image_id"):
                    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,60}", row[key]):
                        raise PipelineError("Unsafe source run identifier")
                case_name = "_".join(f"{len(row[k])}-{row[k]}" for k in ("subject_id", "session_id", "image_id"))
                case = source_run / case_name
                image, image_meta = load_volume(case / "pet_mni.nii.gz")
                support_image, _ = load_volume(case / "coverage_mni.nii.gz")
                for im in (image, support_image):
                    if im.shape != fixed.shape or not np.allclose(im.affine, fixed.affine, atol=1e-4):
                        raise PipelineError("Registered PET/coverage grid differs from atlas template grid")
                pet, support = image.get_fdata(), support_image.get_fdata()
                stats = measure(pet, support, target, reference, cfg["min_coverage"])
                if not np.isclose(stats["suvr"], float(row["suvr"]), rtol=1e-5, atol=1e-6):
                    raise PipelineError("Source global SUVR disagrees with stored registered image")
                values, details = sample_regions(pet, support, stats["reference_mean"], prepared)
                from .qc import make_regional_qc
                qc_name = f"regional_qc_{row['image_id']}.png"
                make_regional_qc(pet, prepared["labels_on_template"], fixed.affine,
                                output / qc_name, f"{row['image_id']} | {prepared['metadata']['atlas_id']}")
                record.update(values, global_suvr=stats["suvr"], status="needs_visual_review")
                long_writer.writerows(dict(ids, **r) for r in details)
                results.append({"image_id": row["image_id"], "registered_PET_sha256": image_meta["sha256"],
                    "qc_image": qc_name,
                    "measured_regions": sum(r["status"] == "measured_needs_visual_review" for r in details),
                    "insufficient_coverage_regions": [r["roi"] for r in details if r["status"] == "insufficient_coverage"]})
            except (PipelineError, OSError, ValueError, KeyError) as exc:
                record["status"] = "failed"
                failures.append({"image_id": row.get("image_id"), "error": f"{type(exc).__name__}: {exc}"})
            wide_writer.writerow(record); fw.flush(); fl.flush()
    report = {"processed": len(results), "failed": len(failures), "failures": failures,
        "source_run": str(source_run), "source_measurements_sha256": sha256(artifact(source_run, "measurements.csv")),
        "regional_assets": prepared["metadata"], "scans": results,
        "centiloid_status": "not_calibrated", "visual_review_required": True,
        "participant_anatomical_volumes_available": False,
        "combined_features_csv": str(output / ("pet_all_features.csv" if full_output else "regional_measurements.csv"))}
    write_json(output / "regional_report.json", report)
    atlas_used = nib.Nifti1Image(prepared["labels_on_template"].astype(np.int16), fixed.affine)
    atlas_used.header.set_xyzt_units("mm")
    atlas_used.set_qform(fixed.affine, code=2); atlas_used.set_sform(fixed.affine, code=2)
    nib.save(atlas_used, output / "regional_atlas_used.nii.gz")
    write_json(output / "regional_definitions_used.json", json.loads(Path(cfg["regional"]["definitions"]).read_text()))
    with (output / "regional_feature_catalog.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["roi", "reference_column", "available", "unavailable_reason", "volume_semantics"])
        writer.writeheader()
        writer.writerows({"roi": r["name"], "reference_column": r["source_reference_column"],
            "available": r["mask"] is not None, "unavailable_reason": r["reason"],
            "volume_semantics": "ATLAS_VOLUME_MM3 is fixed atlas support; subject _VOLUME is not measured"}
            for r in prepared["regions"])
    with (output / "regional_visual_review.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "decision_pending_pass_fail", "reviewer", "notes"])
        writer.writerows([r["image_id"], "pending", "", ""] for r in results)
    if full_output:
        from .features import export_features
        export_features(source_run, output, output)
    return report
