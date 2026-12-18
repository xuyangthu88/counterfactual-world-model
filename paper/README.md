# ICML 2027 Manuscript Package (`WhatIf-v9.2 w/o L_inv` — Stage 65c Final)

This directory contains the final compiled ICML 2027 manuscript PDF, complete LaTeX source, TikZ figure sources, generated vector figures, generated LaTeX tables, and reproducible figure/table generation scripts corresponding to the **Stage 65c main model `WhatIf-v9.2 (w/o L_inv)` (`ab_v92_no_inv`, 2.59M active params)**.

- **Compiled PDF**: [`main.pdf`](main.pdf) (22 pages: 8-page main body, AI Use / Impact / References pp. 9–11, Appendix pp. 12–22; verified by read-only Codex Pass 7 audit with 0 errors, 0 overfull hbox/vbox, 0 undefined citations/references).
- **Chinese Method Companion**: [`METHOD_V92_ZH.md`](METHOD_V92_ZH.md) (source-faithful Chinese walkthrough of `WhatIf-v9.2 w/o L_inv` and `Block-CF-CAPPO`).
- **Curated Results Master Index & CSVs**: [`../results/stage65_no_inv_package/README.md`](../results/stage65_no_inv_package/README.md).

## Directory Layout

| Path | Description |
|---|---|
| `main.pdf`, `main.tex`, `references.bib` | Final compiled PDF, LaTeX entry point, bibliography, and ICML 2027 style files |
| `content/*.tex` | Main body sections (`abstract`, `introduction`, `method`, `results`, `conclusion`, `impact`) |
| `appendix/*.tex` | Appendix sections (`app_all`, `related`, `details`, `protocol`, `add_results`) |
| `tables/*.tex` | All 13 programmatically generated LaTeX tables (verified 100% parity with `../results/stage65/*.json`) |
| `figures/*.pdf`, `figures/src/*.tex` | Final vector figures (`causal_model`, `framework`, `mechanisms`, `results_overview`, `physical_laws`) and TikZ sources |
| `scripts/generate_v92_tables_and_figs.py` | Regenerates all 13 LaTeX tables + `results_overview.pdf` + `physical_laws.pdf` directly from `../results/stage65/*.json` |
| `scripts/fig_mechanisms_v3_noinv.py` | Regenerates `figures/mechanisms.pdf` and `figures/mechanisms.png` (combining explicitly labeled pre-v9.2 OOD physics-suite panels with fresh Stage 65 `ab_v92_no_inv` active-actuation panels) |
| `data/` | Historical pre-v9.2 OOD physics-suite arrays strictly for Fig. 3 left panels (`a,d` & `b,e`); see [`data/README.md`](data/README.md) |

## Regenerating Tables, Figures, and PDF

From the repository root (CPU-only, requires Python with `numpy` and `matplotlib`):

```bash
# Regenerate all 13 LaTeX tables + results_overview.pdf + physical_laws.pdf + mechanisms.pdf
python paper/scripts/generate_v92_tables_and_figs.py

# Or regenerate Figure 3 (mechanisms.pdf / mechanisms.png) standalone
python paper/scripts/fig_mechanisms_v3_noinv.py

# Compile main.pdf from source (pdflatex + bibtex)
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

> Both Python scripts resolve repository paths relatively by default (`../results/stage65`). Optional overrides `WHATIF_RES_S65`, `WHATIF_PAPER_DIR`, and `WHATIF_PAPER_DATA_DIR` are supported for dry-run verification into a separate output directory.
