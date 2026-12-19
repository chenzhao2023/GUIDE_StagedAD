# PIB author-provided template and NAV4694 candidate

## PIB: published author-provided asset

The default PIB config now uses:

`assets/rpop/Template_PIB_all.nii`

This is the **unmodified binary** distributed as `[11c]pib.nii` by Turku PET Centre / University of Turku via AIVO and the MAGIA repository. The local filename has changed; the file was not averaged, smoothed, normalized, resampled or otherwise modified.

It is stored under `assets/rpop` at the user's request. **It is not an rPOP PIB template.** FBP/FBB remain rPOP assets; the source of PIB is independently identified in `PIB_source.json` and the directory's `source.json` registry.

- Authors' template page: https://aivo.utu.fi/templates/
- Pinned paper-linked source: https://github.com/tkkarjal/magia/blob/8e94d0cd6b272f027deb57bd21c01d76a50eaf83/templates/%5B11c%5Dpib.nii
- Paper: Karjalainen et al. (2020), *Magia: Robust Automated Image Processing and Kinetic Modeling Toolbox for PET Neuroinformatics*, DOI https://doi.org/10.3389/fninf.2020.00003
- SHA-256: `98ea3f9420a97327988602fb4e3a20b6365da6ca4f392d565157734ca523890e`
- Original NIfTI: 157 × 189 × 156, 1 mm voxels, MNI coordinates, matching qform/sform.
- Official AIVO archive and pinned MAGIA repository binary were independently downloaded and found byte-identical.
- Repository license is preserved as `assets/rpop/PIB_MAGIA_LICENSE.txt` (MIT, copyright 2018 tkkarjal).

PIB processing selects this template automatically; **PIB no longer requires `--allow-experimental-templates`**:

```bash
python run_mrifree.py --scans-dir "/path/to/PIB/image_folders" --metadata-csv "/path/to/PIB_metadata.csv" --tracer PIB --check-only
```

Remove `--check-only` for processing. `--pib-template /path/to/another_template.nii.gz` remains an explicit override. The default author asset is protected by a pinned checksum. Overrides do not inherit the original author's checksum or provenance.

The previous locally averaged experimental PIB candidate, its candidate-specific records and input examples, and the old combined candidate montage have been removed from active assets. A replacement backup preserves historical provenance. The experimental builder now constructs NAV4694 only.

### Validation boundary

GAAIN masks and CVS35 atlas compatibility were checked on this template (161 available ROI definitions). This is a geometric/resource check, not validation of registration accuracy. A public, paper-linked template does not validate our ANTs + CVS35 + GAAIN implementation. MAGIA's authors state that most of their testing was MRI-based. Our nominal 50–70 minute raw PIB window, whole-cerebellum normalization and registration implementation need their own evaluation. Template voxel spacing is not effective PET resolution. Centiloid remains uncalibrated and no validated amyloid classification has been added.

## NAV4694: experimental candidate remains

NAV4694 still uses the optional locally derived candidate:

`assets/experimental_amyloid/Template_NAV4694_AD_YC_balanced_research.nii.gz`

It is an equal group-weighted average of public MNI AD/YC NAV conversion-example maps, not a published registration template. It remains gated by `--allow-experimental-templates`, with the warning `experimental_group_average_template_not_validated`. Alternatively use `--nav-template` to explicitly supply another appropriate NAV4694 MNI PET template.

Source repository: https://github.com/Erica-Silvestri/AmyloidPET-Regional-Centiloid-Conversion  
Pinned commit: `ce61b512405c9ee70643abcb75a29f0933f41c1a`  
Source license: CC BY-NC-ND 4.0; local non-commercial adaptation only, not redistribution of derived assets.

The two NAV source maps, original README/license, `NAV4694_source.json` and geometry record are retained. Source participants, sample sizes and processing history were not independently established. No upstream conversion coefficients have been applied to this pipeline.
