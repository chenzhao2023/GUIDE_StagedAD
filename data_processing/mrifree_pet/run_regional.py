"""Extract regional SUVRs from an existing registered run; never rerun registration."""
from __future__ import annotations
import argparse
import json
import os
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path,
                        default=ROOT / 'outputs/av45_run_20261022_192728_209133')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/av45_regional_cvs35_preliminary.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--full-output', action='store_true')
    args = parser.parse_args(argv)
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/mrifree-mpl')
    try:
        if args.check_only:
            from mrifree_pet.pipeline import check
            result = check(args.config)
            print(json.dumps(result['regional'], indent=2))
            print('Atlas preflight only; no participant PET processed.')
        else:
            from mrifree_pet.regional import quantify_run
            output = args.output or ROOT / 'outputs' / f'av45_regional_{datetime.now():%Y%m%d_%H%M%S_%f}'
            result = quantify_run(args.config, args.source_run, output, full_output=args.full_output)
            if not args.full_output:
                from mrifree_pet.compact import compact_run
                compact_run(output, args.source_run)
            print(f"Output: {output.resolve()}")
            print(f"All features: {output.resolve() / 'regional_measurements.csv'}")
            print(f"Processed: {result['processed']}; failed: {result['failed']}")
            print(f"Available atlas SUVRs per scan: {result['regional_assets']['available_regions']}")
            if result['failures']:
                print(json.dumps(result['failures'], indent=2))
            return 1 if result['failed'] else 0
        return 0
    except (ValueError, OSError, ImportError) as exc:
        print(f'ERROR: {exc}')
        return 2

if __name__ == '__main__':
    raise SystemExit(main())
