import pydicom
import pytest

from mrifree_pet.images import PipelineError
from mrifree_pet.inputs import discover, audit_scan
from mrifree_pet.streaming import process_stream
from tests.test_inputs import raw_fixture
from tests.test_external_input_paths import pair, write_pair


def test_decay_metadata_override_retains_source_bytes_and_warning(tmp_path):
    folder, _ = raw_fixture(tmp_path/'raw')
    for p in folder.iterdir():
        d = pydicom.dcmread(p)
        d.DecayCorrection = 'NONE'
        d.save_as(p, enforce_file_format=True)
    before = {p: p.read_bytes() for p in folder.iterdir()}
    item = discover(tmp_path/'raw', tracer='FBP')[1][0]
    item['frame_policy'] = 'available-frames-no-timing'
    with pytest.raises(PipelineError, match='decay-reference'):
        audit_scan(item)
    item['allow_unverified_metadata'] = True
    scan = audit_scan(item)
    assert scan['frame_count'] == 4
    assert scan['metadata_status'] == 'conflict_unverified_research'
    assert "DecayCorrection='NONE'" in scan['metadata_warnings']
    assert 'no extra decay correction' in scan['metadata_warnings']
    assert all(p.read_bytes() == b for p, b in before.items())
    # Geometry and ownership errors still fail with the override enabled.
    p = next(folder.iterdir())
    d = pydicom.dcmread(p); d.PatientID = 'WRONG'; d.save_as(p, enforce_file_format=True)
    with pytest.raises(PipelineError, match='subject or modality mismatch'):
        audit_scan(item)


def test_conflicting_declared_tracer_is_explicit_and_retained_in_provenance(tmp_path):
    folder, _ = raw_fixture(tmp_path/'raw')
    metadata = tmp_path/'pairs.csv'
    write_pair(metadata, [dict(pair(), pet_description='Raw FDG AV45')])
    item = discover(scans_dir=folder.parent, metadata_csv=metadata, tracer='FBP', defer_tracer_errors=True)[1][0]
    item['frame_policy'] = 'available-frames-no-timing'
    with pytest.raises(PipelineError, match='conflicts'):
        audit_scan(item)
    item['allow_unverified_metadata'] = True
    scan = audit_scan(item)
    assert scan['tracer'] == 'FBP'
    assert scan['tracer_selection'] == 'user_declared_conflict_unverified'
    assert scan['metadata']['Description'] == 'Raw FDG AV45'
    assert 'FDG AV45' in scan['metadata_warnings']
    assert scan['metadata_status'] == 'conflict_unverified_research'
    item['frame_policy'] = 'protocol'
    with pytest.raises(PipelineError, match='timing-unchecked'):
        audit_scan(item)


def test_series_total_slice_count_requires_all_declared_frames_and_slices(tmp_path):
    folder, _ = raw_fixture(tmp_path/'raw')
    files = list(folder.iterdir())
    for p in files:
        d = pydicom.dcmread(p)
        d.NumberOfSlices = len(files)
        d.NumberOfTimeSlices = 4
        d.save_as(p, enforce_file_format=True)
    item = discover(tmp_path/'raw', tracer='FBP')[1][0]
    item['frame_policy'] = 'available-frames-no-timing'
    with pytest.raises(PipelineError, match='No complete spatial frame'):
        audit_scan(item)
    item['allow_unverified_metadata'] = True
    scan = audit_scan(item)
    assert scan['frame_count'] == 4
    assert 'NumberOfSlices interpreted as series total' in scan['metadata_warnings']
    files[0].unlink()
    with pytest.raises(PipelineError, match='No complete spatial frame'):
        audit_scan(item)


@pytest.mark.parametrize('tracer,policy', [(None, 'available-frames-no-timing'), ('FBP', 'protocol')])
def test_stream_rejects_unscoped_metadata_override(tmp_path, tracer, policy):
    with pytest.raises(PipelineError, match='explicit tracer and timing-unchecked'):
        process_stream(tmp_path, tmp_path, tmp_path/'out', tracer=tracer, frame_policy=policy, allow_unverified_metadata=True)


def test_metadata_conflict_survives_final_measurement_csv(tmp_path):
    import csv
    from tests.test_regional import external_phantom, add_phantom_atlas
    from mrifree_pet.pipeline import run
    cfg, manifest = external_phantom(tmp_path)
    cfg = add_phantom_atlas(cfg)
    with manifest.open() as f:
        reader = csv.DictReader(f); fields = reader.fieldnames; rows = list(reader)
    fields += ['metadata_status', 'metadata_warnings']
    for row in rows:
        row.update(metadata_status='conflict_unverified_research', metadata_warnings='Source tracer declaration conflicts with FDG/AV45 description')
    with manifest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    output = tmp_path/'result'
    result = run(cfg, manifest, output, already_normalized=True, compact=True)
    assert result['failed'] == 0
    with (output/'regional_measurements.csv').open() as f:
        row = next(csv.DictReader(f))
    assert row['metadata_status'] == 'conflict_unverified_research'
    assert 'FDG/AV45' in row['metadata_warnings']
    assert 'source_metadata_conflict_unverified_research' in row['global_warnings']
