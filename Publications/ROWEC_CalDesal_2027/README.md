# CalDesal 2027 abstract project

This folder is an Overleaf-ready LaTeX project for the CalDesal 2027 abstract.
Upload the folder contents to a new Overleaf project, or upload the ZIP created
alongside this folder.

## Files

- `main.tex` — abstract and submission metadata.
- `references.bib` — BibTeX references for Oneka's pilot release, HydroChrono,
  and WaterTAP.
- `figures/rowec_coupling.png` — ROWEC 1.0 coupling schematic from the pitch
  deck.
- `figures/rowec_pto_sweep.png` — ROWEC 1.0 simulation figure from the supplied
  pitch deck, included with the user's permission.

The abstract narrative is under the conference's 300-word maximum, and the
preferred format is set to PRESENTATION. Oneka's reported Fort Bragg pilot
production, wave-height range, and product-water salinity are cited in the text
and in `references.bib`. The allocation and grid-emissions figures are
scenario calculations; the emissions comparison is gross and excludes
lifecycle effects. ROWEC 1.0 findings are simulations, with proposed future
work identified separately. Figure captions describe the co-simulation
feedback loop and the simulated parameter sweep.

Compile `main.tex` with pdfLaTeX and BibTeX, or upload the files to Overleaf
and select `main.tex` as the main document.
