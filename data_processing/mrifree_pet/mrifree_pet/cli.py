from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Research MRI-free AV45 PET quantification with evidence-gated Centiloid tools")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "run"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, default=Path("configs/av45_regional_cvs35_preliminary.json"))
        p.add_argument("--manifest", type=Path, required=name == "run")
        p.add_argument("--already-normalized", action="store_true",
                       help="Explicitly skip registration for externally normalized template-grid PET; native FOV cannot be checked")
        if name == "run":
            p.add_argument("--output", type=Path, required=True)
            p.add_argument("--full-output", action="store_true", help="Retain all intermediate CSVs")
    p = sub.add_parser("convert", help="Convert ONE already-averaged DICOM series to NIfTI")
    p.add_argument("--dicom-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dcm2niix", type=Path, default=Path("tools/dcm2niix/dcm2niix"))
    p = sub.add_parser("regional-from-run", help="Extract regional SUVRs from saved registered PET, without repeating registration")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("centiloid-evaluate", help="Evaluate a pre-specified equation against independent published CL benchmarks; no fitting")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--candidate", type=Path, help="Fitted candidate provenance; enforces subject-disjoint evaluation")
    p.add_argument("--slope", type=float, required=True)
    p.add_argument("--intercept", type=float, required=True)
    p.add_argument("--citation", required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("centiloid-fit-candidate", help="Estimate a new-method candidate equation; does NOT validate it")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--citation", required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("biomarkers-from-run", help="Export evidence-gated CL/status and optional separate ADNI reference outcomes")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--calibration-report", type=Path)
    p.add_argument("--threshold-cl", type=float)
    p.add_argument("--threshold-citation")
    p.add_argument("--threshold-rationale")
    p.add_argument("--adni-reference", type=Path)
    p = sub.add_parser("export-features", help="Combine saved global, regional and optional biomarker results into one CSV; no registration")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--regional-dir", type=Path, required=True)
    p.add_argument("--biomarker-csv", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("compact-output", help="Merge global+regional into regional_measurements.csv and simplify an existing run")
    p.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command in ("check", "run"):
            from .pipeline import check, run
        if args.command == "check":
            result = check(args.config, args.manifest, args.already_normalized)
        elif args.command == "run":
            result = run(args.config, args.manifest, args.output, args.already_normalized, compact=not args.full_output)
        elif args.command == "regional-from-run":
            from .regional import quantify_run
            result = quantify_run(args.config, args.run_dir, args.output)
        elif args.command == "compact-output":
            from .compact import compact_run
            result = compact_run(args.run_dir)
        elif args.command == "export-features":
            from .features import export_features
            result = export_features(args.run_dir, args.regional_dir, args.output, args.biomarker_csv)
        elif args.command == "centiloid-evaluate":
            from .biomarkers import evaluate
            result = evaluate(args.run_dir, args.reference, args.slope, args.intercept, args.citation, args.output, args.candidate)
        elif args.command == "centiloid-fit-candidate":
            from .biomarkers import fit_candidate
            result = fit_candidate(args.run_dir, args.reference, args.citation, args.output)
        elif args.command == "biomarkers-from-run":
            from .biomarkers import quantify
            result = quantify(args.run_dir, args.output, args.calibration_report, args.threshold_cl,
                              args.threshold_citation, args.threshold_rationale, args.adni_reference)
        else:
            from .dicom import convert
            result = convert(args.dicom_dir, args.output, args.dcm2niix)
        print(json.dumps(result, indent=2))
        if result.get("status") == "replication_not_passed":
            return 1
        return 1 if result.get("failed", 0) or result.get("regional_quantification", {}).get("failed", 0) else 0
    except (ValueError, OSError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
