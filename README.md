# Spatial lipidomics code bank (MALDI-MSI)

Tested, fixed analysis steps for MALDI mass spectrometry imaging of tissue sections, from imzML
files to group comparisons, figures and a methods paragraph. It is the spatial lipidomics module
of [Omics Copilot](https://github.com/N3haRao/omics-copilot): the copilot sets **parameters**,
the methods stay as written and tested here.

It works on any tissue and any number of sections per slide. **Mouse brain is recognised
automatically** (sample sheet columns `species` and `tissue`, or the parameters): every section is then
registered to the Allen mouse brain atlas, coronal or sagittal, with no plane or position to give, and
groups are compared in white matter, cortex, hippocampus, thalamus and the other atlas regions as well.

Raw (profile) Orbitrap exports of several GB per file are read without loading them: tested on four
8-9 GB files (about 20,000 pixels and 38,000 points per pixel each), the whole analysis took about
15 minutes with at most 2.7 GB of memory.

## What it does

| Step | What happens |
|---|---|
| MS01 validate inputs | Checks the sample sheet, every imzML file (spectra, profile or centroid, m/z range, pixel size, polarity) and the design: groups, pairing by slide, replicates |
| MS02 tissue & QC | Finds tissue, splits each file into its sections (numbered along the slide), mean spectra, mass error on known lipids, per-file m/z offset |
| MS03 peaks | Picks peaks per section, recalibrates, aligns across sections, integrates every peak in every tissue pixel; matrix ions set aside |
| MS04 annotate | Lipid sum compositions and adducts within the measured mass tolerance; isotopes, ambiguous names and isobaric overlaps flagged |
| MS05 normalise | Per-pixel TIC (without matrix ions); RMS and median kept as checks |
| MS06 spatial | Moran's I (spatial structure) per peak, NMF tissue components, territories learned on control tissue |
| MS07 regions | Where groups are compared: whole section, each territory, or Allen mouse brain regions after registration |
| MS08 differential | Per region: one value per section (or animal), log2, moderated paired (by slide) or unpaired t-test, Benjamini-Hochberg FDR; lipid classes and ratios |
| MS09 figures | Volcano plots, ion images, class plots, region heatmap; tables and ion images for the website |
| MS10 report | `methods.md`, `run_summary.json`, `provenance.json` |

**Sections, not pixels, are the replicates.** Pixels from one section are not independent, so
every test uses one value per section (or per animal) and region.

## Install

```bash
bash install/install_msi.sh       # Python 3.13 env in $COPILOT_HOME/envs/msi (fetched with uv if the machine's
                                  # Python is older), then the reference data into $COPILOT_HOME/cache/msi:
                                  # LIPID MAPS, SwissLipids, HMDB and the Allen mouse brain atlas
python scripts/setup_references.py --status          # what is cached
python scripts/setup_references.py --hmdb_file structures.zip   # HMDB, downloaded in a browser (its site blocks scripts)
```

## Run

```bash
python scripts/make_synthetic.py --out synthetic_msi          # a small test dataset
python scripts/run_msi.py --config synthetic_msi/params.yaml  # about a minute
```

A config file names the sample sheet and anything that differs from
[`config/default_params.yaml`](config/default_params.yaml):

```yaml
run_name: ko_brain
sample_sheet: sample_sheet.csv
modes:
  negative: {polarity: negative, analyte: lipid}
  positive: {polarity: positive, analyte: lipid}
design: {control: WT, case: KO}
acquisition: {matrix_formula: C10H10N2}   # DAN
tissue_type: brain
```

The sample sheet has one row per tissue section; see [docs/SAMPLE_SHEET.md](docs/SAMPLE_SHEET.md).
Rerun from a step with other settings: `python scripts/run_msi.py --resume runs/<run> --from MS06_spatial --set spatial.merge_log2=0.3`.

## Figures and tables

Every figure is publication-ready: PNG (300 dpi) and PDF (vector, editable text), sized for journal
columns, with its legend in `figures/legends.md` and the plotted numbers in
`figures/source_data/<figure>.csv`. `tables/supplementary_tables.xlsx` holds every results table with
a sheet describing each column. On the Omics Copilot site the same data are drawn as interactive
charts (hover for names, sortable tables, an ion image viewer); `figures/index.json` tells the site
which data belong to which figure.

## Output

Each run is a folder `runs/<date-time>_<name>/` with `params.yaml` (everything used), one folder
per step, `logs/`, `provenance/` and `run_summary.json`. The main results are in
`MS09_figures/<mode>/tables/` (`peaks_whole.csv`, `peaks_all_regions.csv`, `classes.csv`) and the
methods text in `MS10_report/methods.md`. See [docs/METHODS.md](docs/METHODS.md) for the details
and the reasoning behind each choice.

## Tests

```bash
python -m pytest -q tests        # ~2 minutes: unit tests + full runs on synthetic data with planted effects
MSI_TEST_CACHE=$COPILOT_HOME/cache/msi python -m pytest -q tests   # + mouse brain on the real atlas (~5 more minutes)
```

The synthetic data plant known changes (ceramide x2, BMP/PG x1.8, HexCer x1.6, a sulfatide down
only in the "white matter" band) plus file offsets, slide scale and biological noise. The tests
check that exactly the planted lipids come out significant, in the right regions and directions.

## Origin

Generalised from the CLN3 mouse brain MALDI-MSI pipeline (github.com/N3haRao/cln3-maldi-msi).
That pipeline's study-specific parts (two sections per slide named Top/Bottom, its hypotheses
and sensitivity analyses) were replaced with general ones. No study data is included.
