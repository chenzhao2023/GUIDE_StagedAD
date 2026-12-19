"""Process raw FBP/FBB/PIB/NAV4694 PET sequentially, publishing one complete scan at a time."""
from __future__ import annotations
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DEFAULT_OUTPUT=ROOT/'outputs/av45_run_20261029_170957_056434'


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data',help='ADNI CSV and image-ID DICOM folders')
    parser.add_argument('--scans-dir',type=Path,help='External directory containing Image ID DICOM folders; no copy into data/ needed')
    parser.add_argument('--metadata-csv',type=Path,help='External ADNI metadata export or PET-MRI pair-list CSV')
    parser.add_argument('--tracer',choices=['FBP','FBB','PIB','NAV4694'],help='Explicit dataset tracer; permits uninformative descriptions but rejects conflicting tracer names')
    parser.add_argument('--config',type=Path,help='Optional single-tracer config; otherwise selected by Description')
    parser.add_argument('--manifest',type=Path,help='Prepared 3D manifest; legacy batch mode with a new output directory')
    parser.add_argument('--output',type=Path,help=f'Raw streaming output directory; default: {DEFAULT_OUTPUT}')
    parser.add_argument('--pib-template',type=Path,help='Override the bundled Turku/MAGIA PIB PET template with another compatible MNI template')
    parser.add_argument('--nav-template',type=Path,help='NAV4694 PET template in compatible MNI space; no default asset installed')
    parser.add_argument('--allow-experimental-templates',action='store_true',help='Explicitly use the bundled unvalidated NAV4694 group-average template candidate')
    parser.add_argument('--allow-unverified-native-inputs',action='store_true',help='Research-only HRRT implicit-format reader and unknown-ECAT LPI fallback; records orientation/calibration uncertainty')
    parser.add_argument('--allow-unverified-metadata',action='store_true',help='Research-only: retain declared tracer despite description conflicts and accept inconsistent DICOM decay-reference metadata; requires --tracer and a timing-unchecked policy')
    parser.add_argument('--frame-policy',choices=['protocol','four-frame-no-timing','available-frames-no-timing'],default='protocol',help='four-frame-no-timing requires four complete frames; available-frames-no-timing uses all complete frames; both ignore phase/window eligibility and produce unvalidated research ratios')
    parser.add_argument('--retry-failed-from',type=Path,help='Retry only unique image_id values from a failed-scans CSV; successful existing output rows remain skipped')
    parser.add_argument('--audit-report',type=Path,help='Write per-scan eligibility CSV with --check-only')
    parser.add_argument('--check-only',action='store_true',help='Audit headers/resources without conversion or registration')
    parser.add_argument('--full-output',action='store_true',help='Detailed exports for prepared-manifest batch mode only')
    args=parser.parse_args(argv)
    os.environ.setdefault('MPLCONFIGDIR','/tmp/mrifree-mpl')
    os.environ['ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS']='1'
    try:
        if args.audit_report and not args.check_only:
            raise ValueError('--audit-report requires --check-only')
        if args.manifest is not None and (args.retry_failed_from or args.audit_report or args.frame_policy != 'protocol' or args.allow_unverified_native_inputs or args.allow_unverified_metadata):
            raise ValueError('--retry-failed-from/--audit-report require raw streaming mode')
        if args.manifest is None:
            if args.full_output:
                raise ValueError('--full-output requires --manifest; streaming stores per-scan compact records')
            from mrifree_pet.streaming import process_stream
            result=process_stream(ROOT,args.data_dir,args.output or DEFAULT_OUTPUT,
                                  scans_dir=args.scans_dir,metadata_csv=args.metadata_csv,tracer=args.tracer,config=args.config,pib_template=args.pib_template,nav_template=args.nav_template,allow_experimental_templates=args.allow_experimental_templates,check_only=args.check_only,retry_failed_from=args.retry_failed_from,audit_report=args.audit_report,frame_policy=args.frame_policy,allow_unverified_native_inputs=args.allow_unverified_native_inputs,allow_unverified_metadata=args.allow_unverified_metadata)
            print(json.dumps(result,indent=2))
            return 1 if result['failed'] else 0
        if args.scans_dir or args.metadata_csv or args.tracer:
            raise ValueError('--scans-dir/--metadata-csv/--tracer cannot be combined with --manifest')
        if args.pib_template or args.nav_template or args.allow_experimental_templates:
            raise ValueError('With --manifest, set the template in --config instead of --pib-template/--nav-template')
        from mrifree_pet.pipeline import check,run
        config=args.config or ROOT/'configs/av45_regional_cvs35_preliminary.json'
        if args.check_only:
            print(json.dumps(check(config,args.manifest),indent=2));return 0
        output=(args.output or ROOT/'outputs'/f'av45_run_{datetime.now():%Y%m%d_%H%M%S_%f}').resolve()
        result=run(config,args.manifest,output,compact=not args.full_output)
        print(json.dumps(result,indent=2))
        return 1 if result['failed'] or result.get('regional_quantification',{}).get('failed') else 0
    except (ValueError,OSError,ImportError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);return 2


if __name__=='__main__':
    raise SystemExit(main())
