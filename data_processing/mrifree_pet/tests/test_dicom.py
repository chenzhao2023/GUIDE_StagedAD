from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from mrifree_pet.dicom import convert


def test_actual_dicom_conversion_preserves_pet_scaling_and_slice_order(tmp_path):
    pydicom = pytest.importorskip('pydicom')
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, PositronEmissionTomographyImageStorage, generate_uid

    executable = Path(__file__).resolve().parents[1] / 'tools/dcm2niix/dcm2niix'
    if not executable.is_file():
        pytest.skip('Local dcm2niix executable not installed')
    source = tmp_path / 'dicom'
    source.mkdir()
    study_uid, series_uid, frame_uid = generate_uid(), generate_uid(), generate_uid()
    expected = []
    for z in range(8):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = PositronEmissionTomographyImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.ImplementationClassUID = generate_uid()
        ds = FileDataset(str(source / f'slice_{7-z}.dcm'), {}, file_meta=meta, preamble=b'\0' * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
        ds.PatientName, ds.PatientID = 'SYNTHETIC', 'SYNTHETIC'
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study_uid, series_uid, frame_uid
        ds.Modality, ds.Manufacturer = 'PT', 'SYNTHETIC'
        ds.SeriesDescription = 'Synthetic averaged PET'
        ds.SeriesNumber, ds.InstanceNumber = 1, z + 1
        ds.StudyDate, ds.StudyTime, ds.AcquisitionTime = '20000101', '120000', '120000'
        ds.ImageType = ['DERIVED', 'PRIMARY', 'STATIC']
        ds.Rows, ds.Columns = 16, 20
        ds.PixelSpacing, ds.SliceThickness = [2, 2], 2
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [0, 0, 2 * z]
        ds.PatientPosition = 'HFS'
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, 'MONOCHROME2'
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit, ds.PixelRepresentation = 15, 0
        ds.RescaleSlope, ds.RescaleIntercept = 2, 3
        ds.Units, ds.DecayCorrection = 'BQML', 'ADMIN'
        ds.CorrectedImage = ['ATTN', 'DECY']
        ds.NumberOfSlices, ds.NumberOfTimeSlices = 8, 1
        raw = np.full((16, 20), (z + 1) * 10, dtype='<u2')
        ds.PixelData = raw.tobytes()
        ds.save_as(ds.filename, enforce_file_format=True)
        expected.append((z + 1) * 20 + 3)
    out = tmp_path / 'converted'
    report = convert(source, out, executable)
    image = nib.load(report['images'][0])
    data = image.get_fdata()
    assert data.shape == (20, 16, 8)
    assert np.allclose(data.mean(axis=(0, 1)), expected)
    assert np.allclose(np.linalg.norm(image.affine[:3, :3], axis=0), [2, 2, 2])
    assert report['averaging_performed'] is False
    assert (out / 'conversion.json').is_file()
