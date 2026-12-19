# DICOM conversion tool

`dcm2niix/dcm2niix` is the official Linux executable downloaded from the
rordenlab/dcm2niix GitHub release v1.0.20260724. Its exact URL/archive hash is
recorded in `dcm2niix/source.json`, and `dcm2niix/license.txt` preserves the
upstream licence. This executable is platform-specific.

Publisher: https://github.com/rordenlab/dcm2niix

The project wrapper calls it only on an explicitly supplied directory, writes
to a separate new/empty output directory, retains derived PET images, and checks
that exactly one averaged 3D NIfTI resulted. It does not perform motion correction
or average dynamic PET frames.
