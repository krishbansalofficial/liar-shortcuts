# Final report (LaTeX)

- `final_report.tex`: the final report, about 10–12 pages once every red `\todo{}` is filled.
- `references.bib`: BibTeX references (the proposal's plus five more).

Every number comes from the team's reports on `main` (`docs/report/*.md`, `docs/MODEL_CARD.md`, `docs/DATA_DICTIONARY.md`). Each section starts with a `% OWNER:` comment. Edit only your own sections, and do not submit with any `\todo{}` left.

## Who writes what
Each owner finalises and polishes their sections. Everyone reads the whole report once before submission. Proposed in `docs/TEAM_HANDOFF.md` (2026-12-01).

| Owner | Sections | About |
|---|---|---|
| Anushka | 2 Related Work, 3 Data, 4.2 Classical baselines, 5.1 Model comparison, 6.1 Metadata and credit leakage, Appendices A–B | 4.0 pages |
| Ishaan | 4.1 Protocol, 4.4 Metrics, 5.2 Errors and seed variance, 6.3 Speaker-disjoint, 6.4 Entity masking | 3.8 pages |
| Omarfahdi | Abstract, 1 Introduction, 7 System, 8 Deviations, 9 Discussion, 10 Limitations and ethics, 11 Conclusion, Contributions and availability | 3.5 pages |
| Krish | 4.3 RoBERTa, 6.2 Lexical probes, plus integration: maintains this file, merges edits, keeps Overleaf and `report/` in sync, runs the GPU jobs | 2.8 pages + integration |

## Compile
Overleaf (recommended): upload both files and set the compiler to pdfLaTeX.

Locally:
```bash
pdflatex final_report && bibtex final_report && pdflatex final_report && pdflatex final_report
```
