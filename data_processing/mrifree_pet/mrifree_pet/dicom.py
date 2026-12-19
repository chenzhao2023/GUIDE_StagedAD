"""Convert one already-averaged ADNI series; never choose/average frames implicitly."""
from __future__ import annotations

import subprocess
from pathlib import Path

from .images import PipelineError, load_volume, sha256
from .pipeline import write_json


def convert(source: Path, output: Path, executable: Path):
    source, output, executable = source.resolve(), output.resolve(), executable.resolve()
    if not source.is_dir() or not any(p.is_file() for p in source.rglob('*')):
        raise PipelineError(f"DICOM source directory is missing or empty: {source}")
    if not executable.is_file():
        raise PipelineError(f"Missing dcm2niix executable: {executable}")
    if output == source or source in output.parents:
        raise PipelineError("DICOM output must be outside the source directory")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise PipelineError("DICOM output must be a new or empty directory")
    output.mkdir(parents=True, exist_ok=True)
    command = [str(executable), '-g', 'i', '-q', 'n', '-b', 'y', '-ba', 'y',
               '-c', '', '-z', 'i', '-x', 'i', '-i', 'n', '-w', '0',
               '-f', 'pet_series_%s', '-o', str(output), str(source)]
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    (output / 'dcm2niix.log').write_text(result.stdout, encoding='utf-8')
    images = sorted(output.glob('*.nii*'))
    report = {'command': command, 'executable_sha256': sha256(executable),
              'returncode': result.returncode, 'images': [str(p) for p in images],
              'averaging_performed': False}
    write_json(output / 'conversion.json', report)
    if result.returncode != 0 or not images:
        raise PipelineError(f"DICOM conversion failed; inspect {output / 'dcm2niix.log'}")
    if len(images) != 1:
        raise PipelineError(f"Converted {len(images)} images; select one averaged Step-4 series, rather than guessing which to use")
    im, metadata = load_volume(images[0])
    report['image_metadata'] = metadata
    report['shape'] = list(im.shape)
    write_json(output / 'conversion.json', report)
    return report

