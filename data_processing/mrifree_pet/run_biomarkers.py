"""Export global CL/status with method checks and separate ADNI table outcomes."""
from datetime import datetime
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run', type=Path, default=ROOT/'outputs/av45_run_20261022_192728_209133')
    p.add_argument('--output', type=Path)
    p.add_argument('--adni-reference', type=Path, default=ROOT/'ADNI2_AMY_DIAGNOSIS.csv')
    p.add_argument('--calibration-report', type=Path)
    p.add_argument('--threshold-cl', type=float)
    p.add_argument('--threshold-citation')
    p.add_argument('--threshold-rationale')
    p.add_argument('--regional-csv', type=Path, default=ROOT/'outputs/av45_regional_20261027_144817_744317/regional_measurements.csv')
    args = p.parse_args()
    from mrifree_pet.biomarkers import quantify, read_csv, write_csv, number
    from mrifree_pet.compact import artifact
    try:
        output=args.output or ROOT/'outputs'/f'av45_biomarkers_{datetime.now():%Y%m%d_%H%M%S_%f}'
        # Check the optional regional join BEFORE writing anything.
        regional_fields, regional_rows = read_csv(artifact(args.regional_csv.parent,'regional_measurements.csv'))
        _, global_rows = read_csv(artifact(args.source_run,'measurements.csv'))
        lookup = {r['image_id']:r for r in global_rows}
        if len({r['image_id'] for r in regional_rows}) != len(regional_rows) or set(lookup) != {r['image_id'] for r in regional_rows}:
            raise ValueError('Regional/global CSVs must have exactly the same unique image IDs')
        for r in regional_rows:
            source=lookup[r['image_id']]
            if any(r[k]!=source[k] for k in ['subject_id','scan_date','tracer']):
                raise ValueError('Regional/global scan identity mismatch')
            if abs(number(r['global_suvr'])-number(source['suvr']))>1e-8:
                raise ValueError('Regional/global SUVR mismatch')
        report=quantify(args.source_run,output,args.calibration_report,args.threshold_cl,
                        args.threshold_citation,args.threshold_rationale,args.adni_reference)
        _, biomarkers=read_csv(output/'amyloid_biomarkers.csv')
        bio={r['image_id']:r for r in biomarkers}
        info={'subject_id','session_id','image_id','tracer','scan_date','resolution_mm','global_suvr'}
        extra=[k for k in biomarkers[0] if k not in info]
        # Replace placeholder centiloid fields in a NEW copy, never edit original outputs.
        fields=[k for k in regional_fields if k not in extra]+extra
        for r in regional_rows:
            r.update({k:bio[r['image_id']][k] for k in extra})
        write_csv(output/'regional_measurements_with_biomarkers.csv',fields,regional_rows)
        from mrifree_pet.features import export_features
        export_features(args.source_run,args.regional_csv.parent,output,output/'amyloid_biomarkers.csv')
        print(f'All features: {output.resolve() / "pet_all_features.csv"}')
        print(f'Output: {output.resolve()}')
        print(f"Scans: {report['processed']}; local CL: {report['local_centiloids_available']}; local amyloid status: {report['local_amyloid_status_available']}")
        print(f"Exact ADNI reference matches: {report['adni_reference_matches']}")
        if not report['local_centiloids_available']:
            print('Local CL/status withheld: method-specific replication and scan eligibility have not been established. ADNI reference outcomes are separate imported values.')
        return 0
    except (ValueError,OSError,ImportError) as exc:
        print(f'ERROR: {exc}')
        return 2


if __name__=='__main__':
    raise SystemExit(main())
