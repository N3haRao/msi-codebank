# Changelog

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
