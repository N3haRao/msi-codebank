"""msicb: the lab's code bank for MALDI mass spectrometry imaging (spatial lipidomics and metabolomics).

Each analysis step is a script in scripts/ (MS01 ... MS10) that reads a run folder made by scripts/run_msi.py and
writes its own step folder in it. This package holds what the steps share: the run context, the sample sheet and
design, reading imzML, tissue and sections, spectra and peaks, annotation, statistics and spatial analysis.
Generalised from the CLN3 MALDI-MSI pipeline (github.com/N3haRao/cln3-maldi-msi).
"""
from pathlib import Path

__version__ = "0.1.0"
CODE_BANK_VERSION = __version__
REPO_ROOT = Path(__file__).resolve().parents[1]
