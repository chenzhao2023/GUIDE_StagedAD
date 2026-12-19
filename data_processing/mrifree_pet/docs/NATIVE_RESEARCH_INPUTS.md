# Native PET recovery in explicitly unverified research mode

Use `--allow-unverified-native-inputs` together with a timing-unchecked frame policy. This opt-in enables two narrowly scoped research readers. It does not repair or verify missing acquisition metadata.

## HRRT Interfile

Supported local profile: `originating system=HRRT`, `reconstruction method=inki-2006-may-OSEM3D-OP`, three-dimensional nonnegative IEEE float32, matching `.i`/`.i.hdr` pairs, recorded dimensions and millimetre spacing, consistent subject/date/image identity, and reconstruction input records for normalization/attenuation/scatter. Other profiles are rejected.

The actual binary is paired with its own appended `.hdr`; stale pre-export `name of data file` values are reconciled only through the specific ADNI `_S..._I...` filename suffix. The adapter never follows a header path outside the image folder.

When byte order is absent, distributed samples are interpreted in both byte orders. The identified nonnegative OSEM profile must have exactly one finite/nonnegative decoding. Ambiguous candidates are rejected. Full conversion also rejects any nonfinite/negative payload and verifies exact voxel-value and affine round-trip preservation.

Coordinates use the published HRRT LPI storage convention: x points right to left, y anterior to posterior, z superior to inferior. A centered native affine is used; translation to the template is estimated during PET registration. This is an explicit format convention, not an independently verified patient pose.

Original floats are preserved. Blank absolute-calibration/applied-correction fields remain unverified; factors are not guessed or multiplied. Reconstruction input filenames provide chain metadata, not proof that all corrections/calibration were correctly applied. Source units are copied when declared, otherwise labelled HRRT_NATIVE_RELATIVE.

## ECAT code-8 orientation fallback

With explicit opt-in and a timing-unchecked policy, a code-8 file may be decoded using the published ECAT LPI storage convention. NiBabel's neurological orientation override flips the stored axes into the affine used by its per-frame reader. Main calibration and frame scale factors are retained. The source header remains code 8 and source bytes are never edited.

Output `orientation_status=ECAT_LPI_fallback_orientation_unverified` and `native_input_status=unverified_orientation_research` retain the missing-pose uncertainty. This does NOT establish scan-specific laterality or clinically valid region assignment. Visual registration review is still required.

## Spatial recovery

Full slice grids may differ by up to 0.01 mm per coordinate to accommodate source rounding; real affines remain distinct and rigid motion registration aligns the volumes. Substantive orientation/spacing discrepancies remain rejected.

Under `available-frames-no-timing` only, spatially incomplete or ambiguously merged frame groups may be excluded if other complete, regular volumes remain. Candidate groupings are compared by retained source-file count to prefer the grouping recovering the most complete data. No missing slice is synthesized. All source files, including excluded files, remain fingerprinted in provenance. `excluded_frames` records filenames/reasons; `dropped_frame_count` is also exported in the measurements row. Strict four-frame/protocol modes continue to reject incomplete frames.

## Output and scope

New metadata includes native_input_status, orientation_status, intensity_status and dropped_frame_count. Timing-unchecked interpretation remains explicit. Native input uncertainty and excluded frames are included in warnings. Existing ROI coverage checks remain active; their failure can still prevent measurement publication.

These changes make data processable for exploratory research. They do not validate late-phase equivalence, native-format calibration, subject laterality, Centiloid conversion or amyloid classification. Cached completions are reused only for matching frame policy AND native-input opt-in; already published successful results are not replaced.

Sources:

- Neu et al. (2012), format coordinate conventions, DOI 10.3389/fninf.2012.00008: https://www.frontiersin.org/journals/neuroinformatics/articles/10.3389/fninf.2012.00008/full
- NiBabel ECAT reader: https://nipy.org/nibabel/reference/nibabel.ecat.html
- HRRT image-format limitations: https://vinci.sf.mpg.de/doc/image-formats.html
