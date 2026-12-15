# The sample sheet

CSV (or tab-separated), **one row per tissue section**.

| Column | Needed | Meaning |
|---|---|---|
| `sample_id` | yes | Unique name for the section (letters, digits, `_ - .`) |
| `group` | yes | The condition (another column can be used with `design.group_column`) |
| `imzml_<mode>` | yes, one per mode | The imzML file holding this section, e.g. `imzml_negative`. Several sections may share a file. Relative paths are read from `data_dir` (default: the sheet's folder) |
| `section` | when a file holds several sections | 1..n: position of the section in the file, counted **top to bottom** (sections stacked) or **left to right** (side by side), as the image is stored in the file |
| `slide` | no | The glass slide. When every slide carries one section of each group, groups are compared within slides (paired) |
| `animal` (any name) | no | Set `design.replicate_column: animal` when an animal has several sections; they are averaged before testing |
| `species`, `tissue` | no, but recommended | e.g. `mouse` and `brain` (synonyms such as `Mus musculus` or `hippocampus` are understood). **Mouse + brain switches on the Allen atlas regions automatically.** Every row must agree; can also be set in the parameters (`species`, `tissue_type`) |
| anything else | no | Kept and shown (sex, batch, age, ...), not used in the model |

Example, four slides with one control and one knockout section each (paired):

```csv
sample_id,group,slide,section,imzml_negative,imzml_positive
WT_1,WT,S1,1,neg/slide1.imzML,pos/slide1.imzML
KO_1,KO,S1,2,neg/slide1.imzML,pos/slide1.imzML
KO_2,KO,S2,1,neg/slide2.imzML,pos/slide2.imzML
WT_2,WT,S2,2,neg/slide2.imzML,pos/slide2.imzML
...
```

After MS02, check `MS02_tissue_qc/<mode>/figures/sections_<file>.png`: every section is labelled
with the number, sample and group the sheet gives it. If a split is wrong, set
`tissue.manual_cuts: {slide1.imzML: [52]}` (cut positions along the split axis) or
`tissue.split_axis: cols`.
