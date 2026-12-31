# Changelog

## 0.5.0 (2026-12-29)
Changes after comparing the website's run of the CLN3 study with the hand analysis (github.com/N3haRao/cln3-maldi-msi).
- **Front/back check for coronal brain sections (MS07):** with no bregma range given, the sections' best coarse fits
  are summed per atlas level and the best level is the study's level. Sections fitted more than
  `regions.ap_consensus_mm` (1.0) away from it are fitted again near it. If a level at least `ap_ambiguity_mm` (2.0)
  away fits almost as well (within `ap_ambiguity_margin`, 5%), the run warns that front and back could not be told
  apart and asks for the bregma range. On CLN3, most sections had been placed near bregma +2.1 to +2.7 mm (true level
  -1.6 to -2.2) with good outline fits. The result is in MS07_regions/summary.json (`ap_choice`), and registration.csv
  gains `level_check`.
- **Bregma range** (`regions.ap_search_bregma_mm: [from, to]`, already supported) is now offered by the website's
  setup; when it is given, only that range is searched.
- **Registration guide** (`regions.guide`): `auto` (as before: a sulfatide or HexCer white-matter image), `neutral`
  (a white-matter lipid that differs least between sections, chosen without the group labels; for conditions that
  change sulfatides, such as CLN3), or a lipid name or m/z.
- **Pairs across slides:** a `pair` column in the sample sheet (one section of each group per pair) is used before
  slide pairing when every pair is complete, e.g. sections on two slides that each hold one group, paired by position.
- **Tests within each sex:** with a `sex` column (two or more values), MS08 repeats every test within each sex
  (`differential.stratify_by`, default sex) and writes results_peaks_by_sex.csv and results_classes_by_sex.csv
  (exploratory; the main results do not change).
- **Names in lipid modes:** small curated metabolites (glycerophosphoinositol, glycerophosphoglycerol, ...) are now
  also matched in lipid modes (`annotation.curated_metabolites_in_lipid_modes`, on): in CLN3, m/z 333.06 is GPI.
  Sulfatide and HexCer species that LIPID MAPS does not list (hydroxylated, extra double bonds) are no longer
  dropped by the LIPID MAPS filter (`keep_without_lmsd` in reference/lipid_classes.yaml): SHexCer 40:2;O3, 42:3;O3,
  42:3;O2 and 44:3;O3 were unnamed in CLN3.

## 0.4.2 (2026-12-24)
- **Releases go through the website's check, like the RNA-seq code bank:** `scripts/release.sh 0.4.3` checks that
  the version agrees in msicb/__init__.py, manifest/tools.yaml and this CHANGELOG, runs the tests, tags the release
  (with who released it) and starts the website's release check. The site keeps the version it uses
  ($COPILOT_HOME/msi-codebank-live) until the person who released it runs
  `$COPILOT_HOME/copilot/ops/release approve v0.4.3 --bank msi`. No change to any analysis.

## 0.4.1 (2026-12-23)
- Atlas plane decided once per study: with `regions.atlas_plane: auto`, the plane whose best fits summed over all
  sections are highest is used for every section (sections whose own best fit was the other plane are fitted again).
  On real sagittal sections, deciding section by section let some posterior-looking outlines pass as coronal.
  The choice and the per-plane fit sums are in MS07_regions/summary.json (plane_choice) and the log.
- Lipid names for mammalian samples: the database second pass (MS04) keeps only lipid classes mammals make
  (`annotation.mammalian_only: auto`, on when the species is mouse, rat, human, ...). LIPID MAPS also holds plant,
  fungal and bacterial natural products (isoflavonoids, polyketides, terpenoids, galactolipids, ...), which had
  named some mouse brain peaks (e.g. "Dehydropachyrrhizone"). With the cached databases: 13,976 of 27,358
  second-pass entries kept; cholesterol, eicosanoids, bile acids, gangliosides and BMP stay.


## 0.4.0 (2026-12-16)
- **Sagittal sections:** the Allen atlas registration now handles sagittal as well as coronal sections. The plane
  is found from the data (`regions.atlas_plane: auto`, the new default; coronal and sagittal slices compete in one
  search); sagittal slices are searched over one hemisphere, plain and mirrored. registration.csv gives plane,
  position (bregma for coronal, mm lateral for sagittal) and whether the section was mirrored. New default regions
  `hindbrain` (HB) and `pallidum` (PAL).
- **Large raw files:** checked on Orbitrap-size processed profile files (8-9 GB, ~20,000 pixels, ~38,000 points
  per pixel): the whole run takes ~15 minutes for four files, at most 2.7 GB of memory.
  - MS06: NMF on the spatially structured peaks only (at most `spatial.nmf_max_features`, 500), and the number of
    components chosen on a 10,000-pixel sample: 4 minutes -> 70 s on these files.
  - MS08: the normalisation checks no longer copy the whole matrix (4.5 -> 2.3 GB; results identical).
  - Profile spectra are added to the mean-spectrum grid without a grid-sized temporary per spectrum.
- `make_synthetic.py --plane sagittal` (with `--brain`) and `--full_size` (Orbitrap-size files for testing memory
  and run time).


## 0.3.0 (2026-12-15)
- **A matrix per ion mode:** `modes.<mode>.matrix` (a name such as norharmane, DHB, DAN, CHCA, 9-AA, or a formula)
  overrides `acquisition.matrix_formula`, for acquisitions like negative mode with norharmane and positive mode
  (MALDI-2) with DHB. Names are accepted everywhere a matrix formula was.
- **Sprayed internal standards:** `internal_standards: splash_msi` (Avanti MSI SPLASH, 13 lipid classes;
  reference/internal_standards.yaml, m/z checked against the published table) or a list of your own. Their peaks
  and isotopes are set aside in MS03 (never reported as tissue lipids or changes), left out of the tissue signal
  in MS02, and listed in `MS03_peaks/<mode>/internal_standards_found.csv`; the methods text says so.
- `make_synthetic.py --splash` sprays the standards over the synthetic slides (with their own random draws, so the
  tissue data are the same with or without them); new tests.

### For the copilot
- Setup can name a matrix per ion mode and the internal-standard mixture (params `modes.<mode>.matrix`,
  `internal_standards`).

## 0.2.0 (2026-12-15)
**Mouse brain is automatic.** When the sample sheet (columns `species`, `tissue`) or the parameters say
mouse + brain, MS07 registers every section to the Allen mouse brain atlas with no other setting:
- the front-to-back level is searched over the whole brain (coarse every 0.5 mm with four starting
  rotations, then every 0.1 mm); tested on real atlas slices: within 0.03 mm, Dice 0.99, ~50 s a section;
- each section is registered once and the fit is reused by every mode on the same pixel grid;
- the atlas is downloaded on first use if it is not cached; more regions by default (hypothalamus,
  midbrain, olfactory); new figure atlas_regions.png. Sagittal sections fall back to territories.
**Reference data on the server.** `setup_references.py --all` (run by the installer) caches LIPID MAPS,
SwissLipids, HMDB and the Allen atlas; each is tried on its own and failures are explained (HMDB
blocks automated downloads: download it in a browser and use --hmdb_file). Fixed: the SwissLipids
download is gzip-compressed and was not read. Metabolite modes use HMDB automatically when cached.
The methods text lists the reference data used.
**Publication figures.** Every figure as PNG (300 dpi) and PDF (vector, editable text), journal
column widths, 7 pt Arial/Helvetica-type text, no titles inside figures; figures/legends.md with a
legend for every figure; figures/source_data/<figure>.csv with the plotted numbers; figures/index.json
listing each figure's kind and data (for the website's interactive versions); ion images on black
with a colour bar per lipid; volcano labels that do not overlap; new sections_pca.png;
tables/supplementary_tables.xlsx with a README sheet describing every column.
**Normalisation check in every region.** RMS and median normalisation are now compared in every region
(they were in the whole section only), and significant results that shrink by more than half or
reverse under median normalisation are flagged (normalisation_check = differs; open circles in
volcano plots). This catches the TIC side effect where a lipid that dominates a region falls and
every other lipid there seems to rise.
**Other:** numpy pinned to 2.4.6 (brainglobe needs < 2.5); synthetic data generator --brain makes
mouse brain sections from the Allen atlas; new tests (species/tissue, figure outputs, mouse brain
end to end when MSI_TEST_CACHE points at a cached atlas).

### For the copilot
- The setup assistant should ask for (or fill in) species and tissue: mouse + brain turns on the atlas.
- Interactive charts: read MS09_figures/<mode>/figures/index.json and each figure's source_data CSV;
  ion images from MS09_figures/<mode>/ion_images.npz (now with log2fc and q per peak).

## 0.1.1 (2026-12-15)
- install/install_msi.sh: the tested packages need Python 3.13. When the machine has none
  (e.g. Ubuntu 22.04 ships 3.10), the script downloads uv from GitHub and installs Python 3.13
  inside the envs folder; no root needed, the system Python is untouched.
- MS10: a nested f-string that needed Python 3.12 rewritten (the code now compiles on 3.11+).

## 0.1.0 (2026-12-14)
First release, generalised from the CLN3 MALDI-MSI pipeline.
- Steps MS01-MS10: validation, tissue and sections (any number per file), mass accuracy and
  recalibration, peaks, annotation, normalisation, spatial structure and territories, regions
  (territories or Allen mouse brain atlas), group comparison (paired by slide or unpaired,
  moderated t, BH), figures and website tables, methods text.
- Synthetic data generator with planted effects; unit and end-to-end tests.
- Install script (Python venv), reference database and atlas setup, manifest.

### For the copilot
- New data type `spatial_lipidomics`; entry point `scripts/run_msi.py`, env `$COPILOT_HOME/envs/msi`.
- Results the website can read without h5py: `MS09_figures/<mode>/tables/*.csv`,
  `MS09_figures/<mode>/ion_images.npz` (numpy), `run_summary.json`, `run_status.json` (progress).
