# Methods and the reasons behind them

## Tissue and sections (MS02)
Tissue is found on the per-pixel ion current **without the matrix ions** (`acquisition.matrix_formula`),
because bare glass covered in matrix can be as bright as tissue in a plain TIC. Log, light
smoothing, Otsu threshold; when Otsu leaves holes inside the tissue (a bright and a dim tissue
compartment, e.g. white vs grey matter), the lower level of a three-class Otsu is used instead.
A file listed for n sections is split into n: separate pieces are grouped along the slide (cut at
the widest gaps), touching sections are cut at the emptiest line near each expected boundary.
Sections are numbered along the axis that separates them, as the image is stored in the file.

## Mass accuracy and peaks (MS02, MS03)
Known abundant lipids (`reference/calibrants.yaml`) are located on each section's mean spectrum;
each file's median error is its m/z offset, removed before alignment (recalibration). The spread
after recalibration sets the alignment window (3 x robust SD, at least 2 ppm) and the annotation
tolerance. Peaks are picked on section mean spectra (rolling-median baseline, MAD noise, SNR >= 5),
centred with a log-parabola through the apex, aligned across sections, and kept when found in at
least 30% of sections. Every kept peak is integrated in every tissue pixel over its window (± FWHM/2
for profile data). Peaks above background (3 x their off-tissue mean) in < 1% of tissue pixels
are dropped; matrix ions and their isotopes are set aside.

Each ion mode can have its own matrix (`modes.<mode>.matrix`, e.g. norharmane in negative mode and DHB for MALDI-2
in positive mode). When an internal-standard mixture was sprayed over the sections (`internal_standards`, e.g. the
Avanti MSI SPLASH mix), its ions and their isotopes are set aside like matrix ions: they are sprayed on glass and
tissue alike, so they are neither tissue signal (MS02) nor lipids to compare (MS03); they are listed in
`internal_standards_found.csv`. (Quantitative normalisation to the standards is not done.)

## Annotation (MS04)
Sum compositions are generated from class rules with exact formulas (anchor species plus CH2 and
H2 steps), so no mass is typed by hand. Adducts follow ion-mode rules (e.g. no [M-H]- for choline
lipids, [M+Cl]- and [M-CH3]- instead). With LIPID MAPS cached, compositions whose formula LIPID MAPS
does not contain are dropped. Every candidate within tolerance is listed; a peak with more than
one is marked `*` (ambiguous). Isotopes (13C) and type II overlaps (the M+2 of the species one
double bond up, ~9 mDa away) are flagged; isotopes never enter the statistics.
Peaks the class rules leave unnamed get a second pass against all of LIPID MAPS and SwissLipids. For
mammalian samples (species mouse, rat, human, ...; `annotation.mammalian_only`) that pass is limited
to lipid classes mammals make: LIPID MAPS also lists plant, fungal and bacterial natural products
(flavonoids, polyketides, terpenoids, galactolipids, ...), which would otherwise name mammalian peaks.

## Normalisation (MS05)
Per-pixel TIC without matrix ions, scaled to its median. TIC is the common choice but is
compositional: if abundant lipids rise, everything else appears to fall, and the effect is strongest
in a region dominated by a few lipids (white matter and its sulfatides). MS08 therefore repeats every
test under RMS and median normalisation in every region (`log2fc_rms`, `log2fc_median`) and flags
significant results whose change under median normalisation is less than half as large or reversed
(`normalisation_check = differs`, open circles in the volcano plots). Median normalisation is robust
with the hundreds of peaks of real data; with very few peaks it moves too, so the flag means "check",
not "false".

## Spatial structure (MS06)
Moran's I on an 8-nearest-pixel graph within each section measures whether a lipid forms a
pattern. NMF (seeded from correlation clusters; k by the elbow of the reconstruction error, chosen on
a 10,000-pixel sample) on the spatially structured non-isotope peaks (Moran's I >= 0.1; at most 500,
highest Moran's I first: unstructured peaks are mostly chemical noise) gives tissue components. Territories are Leiden clusters of the NMF activities after each pixel is
averaged with its nearest neighbours, learned on **control pixels only** so that a territory is
never defined by the change being tested, then transferred to all pixels by nearest neighbours.
Clusters whose mean profiles differ by < 0.4 log2 in 95% of peaks are merged (they are one
compartment split by noise). A territory whose share of tissue differs more than twofold between
groups is flagged: comparing groups inside it partly compares different tissue.

## Regions (MS07)
Whole section (edge pixels removed) and each territory. For **mouse brain** (from the sheet's species
and tissue columns or the parameters) also Allen CCF regions, automatically:
* Guide image: the strongest sulfatide (white matter), else HexCer, else the NMF component with the
  most spatial structure; mutual information is the metric, so contrast direction does not matter.
* Plane: coronal or sagittal, found from the data (`regions.atlas_plane: auto`; coronal and sagittal
  atlas slices compete in one search) and decided once for the study: the plane whose best fits, summed
  over all sections, are highest is used for every section (a single section's outline can pass for the
  other plane). Sagittal slices are taken over one hemisphere (the brain is
  near-symmetric) and also mirrored, since a section can be mounted facing either way.
* Where in the brain: the whole brain is searched, coarse (every 0.5 mm, starting rotations 0, 90,
  180, 270 degrees, affine only) then fine (every 0.1 mm around the best slice), then a B-spline step
  for local differences (atrophy, ventricles). On real atlas slices, rotated and rescaled, the level
  was found within 0.03 mm with Dice 0.99, and a mirrored sagittal slice 1.3 mm lateral was found
  exactly with the plane detected (about 1 minute per section).
* Each section is registered once; modes on the same pixel grid reuse the fit of the mode with the
  best guide lipid.
* Sections whose warped atlas overlaps the tissue with Dice < 0.8 keep only whole-section and
  territory regions; registration.csv and the overlay figures show every fit (plane, position,
  mirrored or not).

## Group comparison (MS08)
Per region, each section's pixels are averaged to **one value per section and peak** (sections of
one animal averaged when `design.replicate_column` is set), then log2 transformed (a pseudocount
of half the smallest positive value only for peaks with zeros).
* **Paired** when every slide carries one section of each group: differences within slides cancel
  slide-level effects (coating, instrument drift, staining). Test: empirical-Bayes moderated paired
  t (limma's variance shrinkage, which steadies tests with few pairs), with the plain paired t,
  Wilcoxon signed-rank and sign test reported beside it.
* **Unpaired** otherwise: moderated two-group t, Welch t and Mann-Whitney reported.
* The moderated test needs a variance prior estimated from many features; with fewer than 20
  non-isotope peaks the plain t-test is used.
* Benjamini-Hochberg within each mode and region over annotated or spatially structured peaks
  (`differential.peak_family`); q < 0.05 is significant. |log2FC| >= 0.2 is flagged, not filtered.
* Lipid classes: the named species of each class (ambiguous across classes left out) are summed
  per section and region and tested the same way; ratios between classes likewise.

## Figures
PNG (300 dpi) and PDF (vector; text stays editable, fonttype 42), journal column widths (89, 120 and
183 mm), 7 pt sans-serif text, colour-blind safe colours (Okabe-Ito for groups, viridis for ion images,
red-blue for fold changes). No titles inside figures: the legends are in figures/legends.md, the
plotted numbers in figures/source_data/. Ion images share one colour scale per lipid across sections
(0 to its 99th percentile), so sections can be compared by eye.

## What the code bank does not do
No pixel-level tests between groups (pixels are not replicates), no batch correction of
intensities (pair by slide instead), no other MSI toolkits. See `manifest/tools.yaml`.
